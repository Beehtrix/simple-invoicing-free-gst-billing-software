"""
InvoiceProcessor service — encapsulates invoice payload application, inventory
delta calculation, and ledger/item validation that used to live in the route
handler.  Separating this logic makes it independently testable and reusable
outside of the HTTP layer.

Inventory operations are now fully delegated to
:class:`src.services.inventory_service.InventoryManager`.  The two module-level
helpers below are kept as thin backward-compatible shims so that any existing
call-sites (including tests) continue to work without changes.
"""

from collections import Counter
from datetime import datetime
from decimal import Decimal

from fastapi import HTTPException
from sqlalchemy.orm import Session

from src.models.buyer import Buyer as Ledger
from src.models.company import CompanyProfile
from src.models.invoice import Invoice, InvoiceItem
from src.models.ledger_address import LedgerAddress
from src.models.product import Product
from src.schemas.invoice import InvoiceCreate
from src.services.document_totals import (
    apply_discount_and_round_off,
    require_money_fits,
    resolve_discount_mode,
    share_bill_discount,
    snapshot_company_fields,
)
from src.services.gst_tax_service import (
    assign_invoice_tax_totals,
    assign_item_tax_split,
    default_place_of_supply,
    india_today,
    invoice_is_interstate,
    money as _money,
)
from src.services.invoice_payments import payment_allocated_total
from src.services.tcs import buyer_pan, resolve_tcs
from src.services.inventory_service import InventoryManager
from src.services.serial_service import SerialManager
from src.core.config import settings
from src.core.currency import format_currency
from src.core.validation import gst_rate_warning, stored_gst_rate
from src.core.document_limits import QUANTITY_LIMIT
from src.services.series import generate_next_number
from src.services.company_access import company_scope, legacy_default_company


# ---------------------------------------------------------------------------
# Module-level helpers — backward-compatible shims (delegate to InventoryManager)
# ---------------------------------------------------------------------------

def invoice_has_credit_notes(db: Session, invoice_id: int) -> bool:
    """Whether an active credit note credits the invoice.

    Cancelled notes do not count: their stock effect was unwound when they
    were cancelled.
    """
    from src.models.credit_note import CreditNote, CreditNoteItem  # noqa: PLC0415

    query = (
        db.query(CreditNoteItem.id)
        .join(CreditNote, CreditNote.id == CreditNoteItem.credit_note_id)
        .filter(CreditNoteItem.invoice_id == invoice_id)
        .filter(CreditNote.status == "active")
    )
    return query.first() is not None


def detach_cancelled_credit_notes(db: Session, invoice_id: int) -> None:
    """Let go of the invoice's lines held by its cancelled credit notes.

    A cancelled note keeps its row and items, so its number stays issued
    (#800). Its items still point at the invoice lines, which an edit deletes
    and recreates, and the ``credit_note_items.invoice_item_id`` foreign key
    would refuse that. The note no longer counts anywhere, so it only loses
    the line link; it keeps the invoice, product, quantity and amounts.
    """
    from src.models.credit_note import CreditNote, CreditNoteItem  # noqa: PLC0415

    cancelled_notes = db.query(CreditNote.id).filter(CreditNote.status == "cancelled")
    (
        db.query(CreditNoteItem)
        .filter(
            CreditNoteItem.invoice_id == invoice_id,
            CreditNoteItem.invoice_item_id.isnot(None),
            CreditNoteItem.credit_note_id.in_(cancelled_notes.scalar_subquery()),
        )
        .update({CreditNoteItem.invoice_item_id: None}, synchronize_session=False)
    )


def inventory_effect_for_voucher_type(quantity: float, voucher_type: str) -> Decimal:
    """Return the signed inventory delta for *quantity* depending on voucher type.

    Sales reduce stock (negative), purchases increase it (positive).

    .. deprecated::
        Use :meth:`InventoryManager.effect_for_voucher_type` directly.
    """
    return InventoryManager.effect_for_voucher_type(quantity, voucher_type)


def change_inventory_quantity(
    db: Session,
    product_id: int,
    quantity_delta: Decimal,
    *,
    company_id: int | None,
    context: str,
) -> None:
    """Apply *quantity_delta* to the inventory row for *product_id*.

    Creates the inventory row if it does not exist yet.  Raises 400 if the
    resulting quantity would drop below zero.

    .. deprecated::
        Use :meth:`InventoryManager.update_quantity` directly.
    """
    InventoryManager(db).update_quantity(
        product_id,
        quantity_delta,
        company_id=company_id,
        context=context,
    )


# ---------------------------------------------------------------------------
# InvoiceProcessor class
# ---------------------------------------------------------------------------

class InvoiceProcessor:
    """Encapsulates invoice payload application and inventory management.

    Inventory operations are fully delegated to the :class:`InventoryManager`
    instance available as ``self.inventory``; the per-unit serial / IMEI side of
    the same operations lives on ``self.serials``.
    """

    def __init__(self, db: Session) -> None:
        self.db = db
        self.inventory = InventoryManager(db)
        self.serials = SerialManager(db)

    # ------------------------------------------------------------------
    # Ledger helpers
    # ------------------------------------------------------------------

    def require_ledger(self, ledger_id: int, company_id: int | None) -> Ledger:
        """Fetch the ledger by *ledger_id*, scoped to *company_id*.

        Raises 404 if not found.
        """
        # A deleted ledger (#1050) takes no new documents.
        query = self.db.query(Ledger).filter(Ledger.id == ledger_id, Ledger.deleted_at.is_(None))
        if company_id is not None:
            query = query.filter(
                company_scope(Ledger.company_id, company_id)
            )
        ledger = query.first()
        if not ledger:
            raise HTTPException(
                status_code=404, detail=f"Ledger {ledger_id} not found"
            )
        return ledger

    # ------------------------------------------------------------------
    # Inventory helpers — delegate to InventoryManager
    # ------------------------------------------------------------------

    def reverse_inventory(
        self, invoice: Invoice, *, serial_units: dict[int, int] | None = None
    ) -> None:
        """Undo the inventory effect of an existing invoice's line items.

        Used when cancelling an invoice.  Delegates to
        :meth:`InventoryManager.reverse_invoice_inventory`.  *serial_units* is
        what :meth:`reverse_serials` returned.
        """
        self.inventory.reverse_invoice_inventory(invoice, serial_units=serial_units)

    def restore_inventory(
        self,
        invoice: Invoice,
        *,
        company_id: int,
        serial_units: dict[int, int] | None = None,
    ) -> None:
        """Re-apply the inventory effect of a previously-cancelled invoice.

        Used when restoring an invoice.  Delegates to
        :meth:`InventoryManager.restore_invoice_inventory`.  *serial_units* is
        what :meth:`restore_serials` returned.
        """
        self.inventory.restore_invoice_inventory(
            invoice, company_id=company_id, serial_units=serial_units
        )

    def apply_inventory_delta_for_update(
        self,
        invoice: Invoice,
        payload: InvoiceCreate,
        *,
        company_id: int | None,
    ) -> dict[int, bool]:
        """Compute and apply the *net* inventory delta when editing an invoice.

        Delegates to :meth:`InventoryManager.apply_invoice_changes`, and returns
        its product_id -> moves-stock map for the new lines to record.
        """
        return self.inventory.apply_invoice_changes(invoice, payload, company_id=company_id)

    # ------------------------------------------------------------------
    # Serial helpers — delegate to SerialManager
    # ------------------------------------------------------------------

    def reverse_serials(self, invoice: Invoice) -> dict[int, int]:
        """Undo the serial effect of an existing invoice's line items.

        Used when cancelling an invoice.  Delegates to
        :meth:`SerialManager.reverse_invoice_serials`.
        """
        return self.serials.reverse_invoice_serials(invoice)

    def restore_serials(self, invoice: Invoice, *, company_id: int) -> dict[int, int]:
        """Re-apply the serial effect of a previously-cancelled invoice.

        Used when restoring an invoice.  Delegates to
        :meth:`SerialManager.restore_invoice_serials`.
        """
        return self.serials.restore_invoice_serials(invoice, company_id=company_id)

    def apply_serial_delta_for_update(
        self,
        invoice: Invoice,
        payload: InvoiceCreate,
        *,
        company_id: int | None,
    ) -> None:
        """Apply the per-product serial set-diff when editing an invoice.

        Delegates to :meth:`SerialManager.apply_invoice_changes`.
        """
        self.serials.apply_invoice_changes(invoice, payload, company_id=company_id)

    # ------------------------------------------------------------------
    # Item validation
    # ------------------------------------------------------------------

    def resolve_items(
        self,
        items: list,
        company_id: int | None,
        document_label: str = "Invoice",
    ) -> list[tuple]:
        """Check each line's quantity and product, with no serial or stock checks.

        Returns a list of (item_schema, product, quantity_decimal) tuples, raising
        400/404 errors for invalid data. A quotation stops here.
        """
        if not items:
            raise HTTPException(
                status_code=400,
                detail=f"{document_label} must have at least one line item",
            )

        validated: list[tuple] = []
        for item in items:
            quantity_value = Decimal(str(item.quantity))
            if quantity_value <= 0:
                raise HTTPException(
                    status_code=400,
                    detail="Item quantity must be greater than zero",
                )

            product_query = self.db.query(Product).filter(
                Product.id == item.product_id
            )
            if company_id is not None:
                product_query = product_query.filter(
                    company_scope(Product.company_id, company_id)
                )
            product = product_query.first()
            if not product:
                raise HTTPException(
                    status_code=404,
                    detail=f"Product {item.product_id} not found",
                )

            if not product.allow_decimal and quantity_value != quantity_value.to_integral_value():
                raise HTTPException(
                    status_code=400,
                    detail=f"Quantity for {product.name} must be a whole number",
                )

            validated.append((item, product, quantity_value))
        return validated

    def validate_items(
        self,
        items: list,
        company_id: int | None,
        voucher_type: str,
        apply_inventory_changes: bool = True,
        invoice_id: int | None = None,
        unserialed: set[int] | frozenset[int] = frozenset(),
    ) -> list[tuple]:
        """Validate each line item and return a list of (item_schema, product, quantity_decimal)
        tuples, raising 400/404 errors for invalid data.

        *unserialed* names the products the invoice being edited billed before
        serial tracking was switched on (:meth:`SerialManager.unserialed_products`).
        """
        validated = self.resolve_items(items, company_id)

        # NUMERIC(12, 3) rounds before checking the bound.
        for _, product, quantity in validated:
            if quantity >= Decimal(QUANTITY_LIMIT) - Decimal("0.0005"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Quantity for {product.name} must stay below {QUANTITY_LIMIT:,} after rounding.",
                )

        # Runs once the products are resolved but before any stock is touched, so a
        # mistyped IMEI produces a clean error rather than a rolled-back half-write.
        # It also precedes the availability check below so that a serial-tracked
        # line reports what is actually wrong with it — a missing or already-sold
        # IMEI — rather than the stock shortfall that follows from it.
        self.serials.validate_for_items(
            validated,
            voucher_type=voucher_type,
            company_id=company_id,
            invoice_id=invoice_id,
            unserialed=unserialed,
        )

        if apply_inventory_changes and voucher_type == "sales":
            for item_schema, product, quantity_value in validated:
                if not product.maintain_inventory:
                    continue
                self.inventory.check_availability(
                    item_schema.product_id,
                    quantity_value,
                    company_id=company_id,
                    product_name=product.name,
                )
        return validated

    # ------------------------------------------------------------------
    # Totals calculation
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_item_discount(
        discount_type: str | None,
        discount_value: Decimal | None,
        taxable_amount: Decimal,
        *,
        product_name: str | None = None,
        currency_code: str | None = None,
    ) -> Decimal:
        """Compute the discount amount for a single line item.

        Returns the discount as a positive Decimal (0 if no discount). A flat
        (net) discount larger than the line amount before GST is refused with
        400 rather than capped (#1251): capping it made a 0 bill that still
        stored the typed discount, which then no longer matched what came off.
        """
        if not discount_type or discount_value is None or discount_value <= 0:
            return Decimal("0")
        if discount_type == "percentage":
            return _money(taxable_amount * discount_value / Decimal("100"))
        # net discount
        discount = _money(discount_value)
        if discount > taxable_amount:
            label = f" on {product_name}" if product_name else ""
            raise HTTPException(
                status_code=400,
                detail=(
                    f"The discount{label} "
                    f"({format_currency(float(discount), currency_code)}) can't be more than "
                    f"the line amount ({format_currency(float(taxable_amount), currency_code)})."
                ),
            )
        return discount

    @staticmethod
    def legacy_gst_lines(items: list) -> Counter:
        """Keep old product/rate/quantity/price/discount signatures, including duplicate counts."""
        return Counter(
            (
                item.product_id, stored_gst_rate(item.gst_rate),
                Decimal(str(item.quantity)), Decimal(str(item.unit_price)),
                getattr(item, "discount_type", None) if getattr(item, "discount_value", None) else None,
                Decimal(str(getattr(item, "discount_value", None) or 0)),
            )
            for item in items
        )

    def validate_gst_rates(
        self,
        validated: list[tuple],
        company: CompanyProfile | None,
        *,
        previous_lines: Counter | None = None,
    ) -> None:
        if company is None or not (company.gst or "").strip():
            return
        remaining = (previous_lines or Counter()).copy()
        for item, product, quantity in validated:
            override = getattr(item, "gst_rate", None)
            rate = stored_gst_rate(override if override is not None else product.gst_rate)
            warning = gst_rate_warning(rate)
            if warning is None:
                continue
            price = Decimal(str(item.unit_price if item.unit_price is not None else product.price))
            signature = (
                product.id, rate, quantity, price,
                getattr(item, "discount_type", None) if getattr(item, "discount_value", None) else None,
                Decimal(str(getattr(item, "discount_value", None) or 0)),
            )
            if remaining[signature]:
                remaining[signature] -= 1
                continue
            raise HTTPException(status_code=400, detail=(
                f"{product.name}: {warning} Correct the product or the line's GST rate before saving."
            ))

    @staticmethod
    def purchase_gst_warnings(invoice: Invoice, company: CompanyProfile) -> list[str]:
        if invoice.voucher_type != "purchase" or not (company.gst or "").strip():
            return []
        return [
            f"Purchase item #{item.id}: {warning} The supplier's rate was kept."
            for item in invoice.items if (warning := gst_rate_warning(item.gst_rate))
        ]

    def calculate_totals(
        self,
        validated_items: list[tuple],
        tax_inclusive: bool,
        *,
        currency_code: str | None = None,
    ) -> list[dict]:
        """Compute per-line tax and total amounts including item-level discounts.

        Accepts the output of :meth:`validate_items` and returns a list of
        dicts with the calculated fields for each line item.

        Note: the discount amount is not persisted — only ``discount_type`` and
        ``discount_value`` are, and ``taxable_amount`` is stored net of it.
        :mod:`src.services.invoice_discounts` recovers the amount by inverting
        the arithmetic below for analytics reporting, so changes to the shape of
        this calculation must be mirrored there.
        """
        results = []
        for item_schema, product, quantity_value in validated_items:
            unit_price = (
                Decimal(str(item_schema.unit_price))
                if item_schema.unit_price is not None
                else Decimal(str(product.price))
            )
            # A per-line gst_rate overrides the product master: marketplace purchases
            # must book the seller's declared rate, or the buyer's purchase invoice
            # and the seller's sales invoice disagree on tax.
            item_gst_rate = getattr(item_schema, "gst_rate", None)
            gst_rate = stored_gst_rate(
                item_gst_rate if item_gst_rate is not None else product.gst_rate
            )

            if tax_inclusive:
                line_total = _money(unit_price * quantity_value)
                taxable_amount = _money(
                    line_total / (1 + gst_rate / Decimal("100"))
                )
                tax_amount = _money(line_total - taxable_amount)
            else:
                taxable_amount = _money(unit_price * quantity_value)
                tax_amount = _money(
                    taxable_amount * gst_rate / Decimal("100")
                )
                line_total = _money(taxable_amount + tax_amount)

            # Apply item-level discount
            item_discount_type = getattr(item_schema, "discount_type", None)
            item_discount_value = (
                Decimal(str(item_schema.discount_value))
                if getattr(item_schema, "discount_value", None) is not None
                else None
            )
            discount_amount = self._compute_item_discount(
                item_discount_type,
                item_discount_value,
                taxable_amount,
                product_name=product.name,
                currency_code=currency_code,
            )

            if discount_amount > 0:
                discounted_taxable = _money(taxable_amount - discount_amount)
                if tax_inclusive:
                    # Recalculate line_total with discount
                    discounted_line_total = _money(
                        discounted_taxable * (1 + gst_rate / Decimal("100"))
                    )
                    discounted_tax = _money(discounted_line_total - discounted_taxable)
                    results.append(
                        {
                            "item_schema": item_schema,
                            "product": product,
                            "quantity_value": quantity_value,
                            "unit_price": unit_price,
                            "gst_rate": gst_rate,
                            "taxable_amount": discounted_taxable,
                            "tax_amount": discounted_tax,
                            "line_total": discounted_line_total,
                            "discount_amount": discount_amount,
                        }
                    )
                else:
                    discounted_tax = _money(
                        discounted_taxable * gst_rate / Decimal("100")
                    )
                    discounted_line_total = _money(discounted_taxable + discounted_tax)
                    results.append(
                        {
                            "item_schema": item_schema,
                            "product": product,
                            "quantity_value": quantity_value,
                            "unit_price": unit_price,
                            "gst_rate": gst_rate,
                            "taxable_amount": discounted_taxable,
                            "tax_amount": discounted_tax,
                            "line_total": discounted_line_total,
                            "discount_amount": discount_amount,
                        }
                    )
            else:
                results.append(
                    {
                        "item_schema": item_schema,
                        "product": product,
                        "quantity_value": quantity_value,
                        "unit_price": unit_price,
                        "gst_rate": gst_rate,
                        "taxable_amount": taxable_amount,
                        "tax_amount": tax_amount,
                        "line_total": line_total,
                        "discount_amount": Decimal("0"),
                    }
                )
        return results

    # ------------------------------------------------------------------
    # Main payload application
    # ------------------------------------------------------------------

    def apply_payload(
        self,
        invoice: Invoice,
        payload: InvoiceCreate,
        active_company: CompanyProfile | None = None,
        created_by: int | None = None,
        financial_year_id: int | None = None,
        active_financial_year_id: int | None = None,
        regenerate_number: bool = True,
        apply_inventory_changes: bool = True,
        stock_policy: dict[int, bool] | None = None,
        previous_gst_lines: Counter | None = None,
        unserialed: set[int] | frozenset[int] = frozenset(),
    ) -> None:
        """Apply *payload* data onto *invoice*, updating all scalar fields,
        creating new InvoiceItem rows, and recalculating totals.

        This is the primary entry-point used by both create and update routes.
        Each new line records whether it moved stock: per *stock_policy*
        (product_id -> moved) when an edit passes one, else the product's
        "Maintain inventory" setting now. It also records whether it carries
        serial numbers, read from the serial rows once they are applied; an edit
        passes the products it billed before tracking was on as *unserialed*.
        """
        company = active_company
        if company is None:
            # Only a single-tenant DB may assume "the" company. In shared
            # hosting the first company is a stranger's, so a caller that
            # forgot to pass one must fail rather than write into it.
            if settings.is_shared_hosting:
                raise ValueError("apply_payload requires the active company in shared hosting")
            company = legacy_default_company(self.db)
        company_id = company.id if company else None
        ledger = self.require_ledger(payload.ledger_id, company_id)
        same_ledger = invoice.ledger_id == ledger.id

        # Snapshot company / ledger fields onto the invoice record
        invoice.company_id = company_id
        invoice.ledger_id = ledger.id
        invoice.ledger_name = ledger.name
        invoice.ledger_address = ledger.address
        invoice.ledger_gst = ledger.gst
        invoice.ledger_phone = ledger.phone_number
        snapshot_company_fields(invoice, company)
        if payload.voucher_type != invoice.voucher_type:
            # A credit note's direction is settled from the invoices it covers
            # and drives its numbering, its stock effect and whether it is
            # filed in GSTR-1. Flipping the invoice underneath it would leave
            # every one of those wrong with nothing to notice.
            if invoice_has_credit_notes(self.db, invoice.id):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Cannot change the voucher type of an invoice that has "
                        "credit notes against it — cancel them first"
                    ),
                )
        invoice.voucher_type = payload.voucher_type
        if payload.voucher_type != "sales" or not (invoice.company_gst or "").strip():
            # The supplier's state decides a purchase, and it is on their GSTIN.
            # A seller with no GSTIN charges no IGST, so has no state to compare.
            invoice.place_of_supply = None
        elif payload.place_of_supply:
            invoice.place_of_supply = payload.place_of_supply
        elif not (same_ledger and invoice.place_of_supply):
            # An edit that does not mention it keeps what the invoice says, so
            # it cannot quietly turn an interstate sale into an intrastate one.
            invoice.place_of_supply = default_place_of_supply(invoice.company_gst, invoice.ledger_gst)
        invoice.supplier_invoice_number = payload.supplier_invoice_number
        invoice.reference_notes = payload.reference_notes

        # Snapshot shipping address
        self._apply_shipping_address(invoice, payload, ledger.id, company_id)

        if created_by is not None:
            invoice.created_by = created_by
        if financial_year_id is not None:
            invoice.financial_year_id = financial_year_id

        if payload.invoice_date is not None:
            invoice.invoice_date = datetime.combine(
                payload.invoice_date, datetime.min.time()
            )

        invoice.due_date = (
            datetime.combine(payload.due_date, datetime.min.time())
            if payload.due_date is not None
            else None
        )

        invoice.tax_inclusive = payload.tax_inclusive
        invoice.apply_round_off = payload.apply_round_off

        # Checked before stock moves, so a bad section is a clean 400.
        tcs = resolve_tcs(
            self.db,
            tcs_section_id=payload.tcs_section_id,
            tcs_rate=payload.tcs_rate,
            tcs_amount=payload.tcs_amount,
            company=company,
            ledger=ledger,
            document_date=invoice.invoice_date.date() if invoice.invoice_date else india_today(),
            voucher_type=payload.voucher_type,
            already_has_tcs=invoice.tcs_section_id is not None,
        )
        invoice.ledger_pan = buyer_pan(ledger) if tcs is not None else None

        if regenerate_number:
            invoice.invoice_number = generate_next_number(
                self.db,
                invoice.voucher_type,
                financial_year_id,
                payload.invoice_date,
                active_financial_year_id,
                company_id=company_id,
            )

        # Validate items and check inventory availability
        validated = self.validate_items(
            payload.items,
            company_id,
            payload.voucher_type,
            apply_inventory_changes=apply_inventory_changes,
            invoice_id=invoice.id,
            unserialed=unserialed,
        )

        if payload.voucher_type == "sales":
            self.validate_gst_rates(validated, company, previous_lines=previous_gst_lines)

        interstate_supply = invoice_is_interstate(invoice)

        # Apply inventory changes for new items
        if apply_inventory_changes:
            self.inventory.apply_new_items(
                validated,
                payload.voucher_type,
                company_id=company_id,
                invoice_id=invoice.id,
            )
            self.serials.apply_new_items(
                validated,
                payload.voucher_type,
                company_id=company_id,
                invoice_id=invoice.id,
            )

        # Calculate per-line totals
        line_results = self.calculate_totals(
            validated, payload.tax_inclusive, currency_code=invoice.company_currency_code
        )
        # The serials are in place by now: on create just above, on an edit
        # before the old lines went.
        linked_serials = self.serials.linked_serials(invoice)

        # Create InvoiceItem ORM objects
        created_items: list[InvoiceItem] = []
        for result in line_results:
            item_dtype = getattr(result["item_schema"], "discount_type", None)
            item_dval = (
                float(result["item_schema"].discount_value)
                if getattr(result["item_schema"], "discount_value", None) is not None
                else None
            )
            require_money_fits(
                f"The amounts for {result['product'].name}",
                result["unit_price"],
                result["taxable_amount"],
                result["tax_amount"],
                result["line_total"],
                Decimal(str(item_dval)) if item_dval is not None else Decimal("0"),
            )
            invoice_item = InvoiceItem(
                invoice_id=invoice.id,
                product_id=result["product"].id,
                quantity=float(result["quantity_value"]),
                hsn_sac=(
                    getattr(result["item_schema"], "hsn_sac", None)
                    or result["product"].hsn_sac
                ),
                unit_price=float(result["unit_price"]),
                gst_rate=float(result["gst_rate"]),
                taxable_amount=float(result["taxable_amount"]),
                tax_amount=float(result["tax_amount"]),
                line_total=float(result["line_total"]),
                description=result["item_schema"].description,
                discount_type=item_dtype,
                discount_value=item_dval,
                stock_applied=(stock_policy or {}).get(
                    result["product"].id, bool(result["product"].maintain_inventory)
                ),
                serials_applied=result["product"].id in linked_serials,
                # What the sale line went out with, kept for when a later sale
                # takes the units' link (#1302). Purchases keep theirs on the units.
                billed_serials=(
                    None
                    if payload.voucher_type == "purchase"
                    else linked_serials.get(result["product"].id, [])
                ),
            )
            created_items.append(invoice_item)
            self.db.add(invoice_item)

        assign_item_tax_split(
            created_items,
            interstate_supply=interstate_supply,
            tax_inclusive=payload.tax_inclusive,
        )
        # A new document takes the bill discount before GST (#1154): it is shared
        # over the lines' taxable values and their GST worked out again. One saved
        # before that keeps taking it after GST unless the edit switches it.
        invoice.discount_mode = resolve_discount_mode(
            invoice.discount_mode, getattr(payload, "discount_mode", None), creating=False
        )
        if invoice.discount_mode == "before_tax":
            share_bill_discount(
                created_items,
                payload.discount_type,
                payload.discount_value,
                interstate_supply=interstate_supply,
                currency_code=invoice.company_currency_code,
            )
        # The taxable base can move by a paisa on inclusive intrastate lines.
        taxable_total = _money(sum(
            (Decimal(str(item.taxable_amount or 0)) for item in created_items),
            Decimal("0"),
        ))
        invoice.taxable_amount = float(taxable_total)

        tax_total = assign_invoice_tax_totals(
            invoice, created_items, interstate_supply=interstate_supply
        )
        raw_total = _money(taxable_total + tax_total)

        # Apply invoice-level discount, TCS and round off
        apply_discount_and_round_off(invoice, raw_total, payload.discount_type, payload.discount_value, tcs=tcs)
        require_money_fits(
            "The invoice totals and discount",
            taxable_total,
            tax_total,
            Decimal(str(invoice.total_amount)),
            Decimal(str(invoice.tcs_amount or 0)),
            Decimal(str(payload.discount_value)) if payload.discount_value is not None else Decimal("0"),
        )

        # An edit that shrinks the total below what active receipts/payments
        # already settled would leave more allocated than the invoice is
        # worth — the same state validate_payment_allocations already
        # refuses from the payment side (#786). A brand-new invoice has no
        # allocations yet, so this is a no-op on create.
        allocated = payment_allocated_total(self.db, invoice.id)
        if allocated > 0 and Decimal(str(invoice.total_amount or 0)) < allocated:
            term = "receipts" if invoice.voucher_type == "sales" else "payments"
            raise HTTPException(
                status_code=400,
                detail=(
                    f"This invoice has {float(allocated):.2f} allocated from {term}. "
                    f"The total cannot be less than that."
                ),
            )

    # ------------------------------------------------------------------
    # Shipping address helpers
    # ------------------------------------------------------------------

    def _apply_shipping_address(
        self,
        invoice: Invoice,
        payload: InvoiceCreate,
        ledger_id: int,
        company_id: int | None,
    ) -> None:
        """Resolve and snapshot the shipping address onto the invoice.

        Priority:
        1. same_as_billing=True  → clear shipping fields (null)
        2. shipping_address_id   → load existing LedgerAddress row and snapshot
        3. new_shipping_address  → persist to ledger_addresses then snapshot
        """
        if payload.shipping_address_same_as_billing:
            invoice.shipping_address = None
            invoice.shipping_address_label = None
            return

        if payload.shipping_address_id is not None:
            addr = self.db.query(LedgerAddress).filter(
                LedgerAddress.id == payload.shipping_address_id,
                LedgerAddress.ledger_id == ledger_id,
            ).first()
            if addr is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Shipping address {payload.shipping_address_id} not found for this ledger",
                )
            invoice.shipping_address = addr.address
            invoice.shipping_address_label = addr.label
            return

        if payload.new_shipping_address is not None:
            if company_id is None:
                raise HTTPException(
                    status_code=400,
                    detail="Cannot save a new shipping address without an active company",
                )
            new_addr = LedgerAddress(
                ledger_id=ledger_id,
                company_id=company_id,
                label=payload.new_shipping_address.label,
                address=payload.new_shipping_address.address,
                is_default=False,
            )
            self.db.add(new_addr)
            self.db.flush()  # get id without committing
            invoice.shipping_address = new_addr.address
            invoice.shipping_address_label = new_addr.label
            return

        # No shipping address provided and same_as_billing=False — treat as same
        invoice.shipping_address = None
        invoice.shipping_address_label = None
