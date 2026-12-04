"""
SerialManager service — centralizes all per-unit serial / IMEI operations:
  * validating the serial numbers on a set of line items before anything is written
  * registering serials on a purchase and consuming them on a sale
  * computing the per-product set-diff when an invoice is edited
  * reversing / restoring invoice serials on cancel / restore
  * resolving a scanned code back to the unit it belongs to

Deliberately shaped like :class:`src.services.inventory_service.InventoryManager`
so it hooks into the same call sites.  The invariant the two of them hold
together is ``inventory.quantity == count(in_stock serials)`` for a tracked
product; every method below exists to keep that line.
"""

import logging
from decimal import Decimal

from fastapi import HTTPException
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from src.models.inventory import Inventory
from src.models.invoice import Invoice
from src.models.product import Product
from src.models.product_serial import (
    STATUS_IN_STOCK,
    STATUS_SOLD,
    STATUS_VOID,
    ProductSerial,
)
from src.schemas.invoice import InvoiceCreate
from src.services.company_access import company_scope
from src.services.inventory_service import InventoryManager

logger = logging.getLogger(__name__)

# The width of product_serials.serial_number.
MAX_SERIAL_LENGTH = ProductSerial.serial_number.type.length


class SerialManager:
    """Centralises all serial-number operations for invoices."""

    def __init__(self, db: Session) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Pure helpers
    # ------------------------------------------------------------------

    @staticmethod
    def normalize(code: str | None) -> str:
        """Return *code* stripped, with any inner whitespace collapsed.

        Scanners and pasted distributor lists both introduce stray spacing.
        The result is stored exactly as entered; comparison is case-insensitive.
        """
        return " ".join((code or "").split())

    @staticmethod
    def _checked_length(codes: list[str]) -> list[str]:
        """Refuse a serial longer than the column holds, instead of failing at flush with a 500."""
        for code in codes:
            if len(code) > MAX_SERIAL_LENGTH:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Serial {code[:20]}... is {len(code)} characters long; "
                        f"a serial number can be at most {MAX_SERIAL_LENGTH} characters"
                    ),
                )
        return codes

    @classmethod
    def _codes_for(cls, item_schema) -> list[str]:
        """Normalized, blank-free serial numbers carried by a line-item schema."""
        raw = getattr(item_schema, "serial_numbers", None) or []
        return cls._checked_length([code for code in (cls.normalize(value) for value in raw) if code])

    # ------------------------------------------------------------------
    # Row-level lookups
    # ------------------------------------------------------------------

    def _scoped(self, query, company_id: int | None):
        """Apply the tenant filter, tolerating legacy rows with a NULL company."""
        if company_id is None:
            return query
        return query.filter(
            company_scope(ProductSerial.company_id, company_id)
        )

    def _live_row(self, code: str, company_id: int | None) -> ProductSerial | None:
        """Return the non-void row matching *code* case-insensitively, if any."""
        query = self.db.query(ProductSerial).filter(
            func.upper(ProductSerial.serial_number) == code.upper(),
            ProductSerial.status != STATUS_VOID,
        )
        return self._scoped(query, company_id).first()

    def _live_rows(
        self, codes, company_id: int | None
    ) -> dict[str, ProductSerial]:
        """Bulk-resolve *codes* to their non-void rows, keyed by upper-case code."""
        upper_codes = [code.upper() for code in codes]
        if not upper_codes:
            return {}
        query = self.db.query(ProductSerial).filter(
            func.upper(ProductSerial.serial_number).in_(upper_codes),
            ProductSerial.status != STATUS_VOID,
        )
        return {
            row.serial_number.upper(): row
            for row in self._scoped(query, company_id).all()
        }

    def _get_product(
        self, product_id: int, company_id: int | None, context: str
    ) -> Product:
        """Fetch a product scoped to *company_id*, raising 404 if absent."""
        query = self.db.query(Product).filter(Product.id == product_id)
        if company_id is not None:
            query = query.filter(
                company_scope(Product.company_id, company_id)
            )
        product = query.first()
        if not product:
            raise HTTPException(
                status_code=404,
                detail=f"Product {product_id} not found",
            )
        return product

    def _product_name(self, product_id: int) -> str:
        """Best-effort display name for an error message."""
        product = self.db.query(Product).filter(Product.id == product_id).first()
        return product.name if product else f"product {product_id}"

    def _invoice_number(self, invoice_id: int | None) -> str | None:
        """Best-effort invoice number for an error message."""
        if invoice_id is None:
            return None
        invoice = self.db.query(Invoice).filter(Invoice.id == invoice_id).first()
        return invoice.invoice_number if invoice else None

    # ------------------------------------------------------------------
    # Guards — shared by validation and by the write paths that back it up
    # ------------------------------------------------------------------

    def _require_registrable(
        self, code: str, row: ProductSerial | None, *, invoice_id: int | None
    ) -> None:
        """Raise 400 unless *code* is free to be received on *invoice_id*."""
        if row is None or row.purchase_invoice_id == invoice_id:
            return
        detail = f"Serial {code} is already registered to {self._product_name(row.product_id)}"
        source = self._invoice_number(row.purchase_invoice_id)
        if source:
            detail += f" on {source}"
        logger.warning(
            "serials: registration collision for %s (existing_id=%s status=%s)",
            code,
            row.id,
            row.status,
        )
        raise HTTPException(status_code=400, detail=detail)

    def _require_sellable(
        self,
        code: str,
        row: ProductSerial | None,
        *,
        product_id: int,
        invoice_id: int | None,
    ) -> ProductSerial:
        """Raise 400 unless *code* is a unit of *product_id* that can go out."""
        if row is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Serial {code} is not in stock — check the code, "
                    "or receive it on a purchase entry first"
                ),
            )
        if row.product_id != product_id:
            raise HTTPException(
                status_code=400,
                detail=f"Serial {code} is already registered to {self._product_name(row.product_id)}",
            )
        if row.status == STATUS_SOLD and row.sales_invoice_id != invoice_id:
            sold_on = self._invoice_number(row.sales_invoice_id)
            detail = f"Serial {code} has already been sold"
            if sold_on:
                detail += f" on {sold_on}"
            logger.warning(
                "serials: attempt to re-sell %s (sold on invoice_id=%s)",
                code,
                row.sales_invoice_id,
            )
            raise HTTPException(status_code=400, detail=detail)
        return row

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate_for_items(
        self,
        validated_items: list[tuple],
        *,
        voucher_type: str,
        company_id: int | None,
        invoice_id: int | None,
        unserialed: set[int] | frozenset[int] = frozenset(),
    ) -> None:
        """Reject any serial problem on *validated_items* before anything is written.

        *validated_items* is the ``(item_schema, product, quantity_decimal)``
        sequence returned by :meth:`InvoiceProcessor.validate_items`.  Rows
        already attached to *invoice_id* are treated as belonging to this
        invoice, so re-saving an edit does not collide with itself.

        A product in *unserialed* (see :meth:`unserialed_products`) was billed on
        the invoice being edited before tracking was turned on: its line carries
        no serial numbers and takes none.
        """
        seen: dict[str, str] = {}
        lines: list[tuple[Product, list[str]]] = []
        tracked_product_ids: set[int] = set()

        for item_schema, product, quantity_value in validated_items:
            codes = self._codes_for(item_schema)

            if product.track_serials and product.id in unserialed:
                if codes:
                    raise self.untracked_line_error(
                        product.name,
                        "was billed on this invoice",
                        "save the invoice",
                        codes_given=True,
                    )
                continue

            if not product.track_serials:
                if codes:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"{product.name} is not serial-tracked — "
                            "remove the serial numbers from this line"
                        ),
                    )
                continue

            if product.id in tracked_product_ids:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{product.name} is serial-tracked and can only appear "
                        "on one line per invoice"
                    ),
                )
            tracked_product_ids.add(product.id)

            if quantity_value != quantity_value.to_integral_value():
                raise HTTPException(
                    status_code=400,
                    detail=f"{product.name} is serial-tracked, so its quantity must be a whole number",
                )

            required = int(quantity_value)
            if len(codes) != required:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{product.name} needs {required} serial "
                        f"number{'' if required == 1 else 's'} for quantity "
                        f"{required} ({len(codes)} provided)"
                    ),
                )

            for code in codes:
                if code.upper() in seen:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Serial {code} is listed more than once on this invoice",
                    )
                seen[code.upper()] = code

            lines.append((product, codes))

        if not lines:
            return

        existing = self._live_rows(seen.keys(), company_id)
        for product, codes in lines:
            for code in codes:
                row = existing.get(code.upper())
                if voucher_type == "purchase":
                    self._require_registrable(code, row, invoice_id=invoice_id)
                else:
                    self._require_sellable(
                        code, row, product_id=product.id, invoice_id=invoice_id
                    )

    # ------------------------------------------------------------------
    # Row-level state transitions
    # ------------------------------------------------------------------

    def _register(
        self,
        codes: list[str],
        *,
        product_id: int,
        company_id: int | None,
        invoice_id: int | None,
    ) -> None:
        """Receive *codes* as new in-stock units of *product_id*."""
        if not codes:
            return
        if company_id is None:
            raise HTTPException(
                status_code=400,
                detail="Serial numbers cannot be registered without an active company",
            )
        existing = self._live_rows(codes, company_id)
        for code in codes:
            self._require_registrable(code, existing.get(code.upper()), invoice_id=invoice_id)
            self.db.add(
                ProductSerial(
                    company_id=company_id,
                    product_id=product_id,
                    serial_number=code,
                    status=STATUS_IN_STOCK,
                    purchase_invoice_id=invoice_id,
                )
            )
        self.db.flush()
        logger.debug(
            "serials: registered %s unit(s) of product_id=%s on invoice_id=%s",
            len(codes),
            product_id,
            invoice_id,
        )

    def _consume(
        self,
        codes: list[str],
        *,
        product_id: int,
        company_id: int | None,
        invoice_id: int | None,
    ) -> None:
        """Send *codes* out on *invoice_id*, flipping them ``in_stock`` → ``sold``."""
        if not codes:
            return
        existing = self._live_rows(codes, company_id)
        for code in codes:
            row = self._require_sellable(
                code,
                existing.get(code.upper()),
                product_id=product_id,
                invoice_id=invoice_id,
            )
            row.status = STATUS_SOLD
            row.sales_invoice_id = invoice_id
        self.db.flush()
        logger.debug(
            "serials: consumed %s unit(s) of product_id=%s on invoice_id=%s",
            len(codes),
            product_id,
            invoice_id,
        )

    def _unregister(self, rows: list[ProductSerial]) -> None:
        """Drop *rows* from the purchase that received them, during an edit.

        Deleted rather than voided: ``void`` is reserved for cancellation, so
        that restoring a cancelled purchase resurrects exactly the set that
        cancel voided and not units an earlier edit had already dropped.
        """
        for row in rows:
            if row.status == STATUS_SOLD:
                sold_on = self._invoice_number(row.sales_invoice_id)
                detail = f"Serial {row.serial_number} cannot be removed — it has already been sold"
                if sold_on:
                    detail += f" on {sold_on}"
                raise HTTPException(status_code=400, detail=detail)
            self.db.delete(row)
        if rows:
            self.db.flush()

    def _release(self, rows: list[ProductSerial]) -> None:
        """Put *rows* back in stock, detached from the sale that carried them."""
        for row in rows:
            row.status = STATUS_IN_STOCK
            row.sales_invoice_id = None
        if rows:
            self.db.flush()

    # ------------------------------------------------------------------
    # Invoice-level operations
    # ------------------------------------------------------------------

    def _invoice_rows(
        self, invoice: Invoice, *, include_void: bool
    ) -> list[ProductSerial]:
        """Every serial row pointing at *invoice*, oldest first."""
        pointer = (
            ProductSerial.purchase_invoice_id
            if invoice.voucher_type == "purchase"
            else ProductSerial.sales_invoice_id
        )
        query = self.db.query(ProductSerial).filter(pointer == invoice.id)
        if not include_void:
            query = query.filter(ProductSerial.status != STATUS_VOID)
        return query.order_by(ProductSerial.id.asc()).all()

    def apply_new_items(
        self,
        items: list,
        voucher_type: str,
        *,
        company_id: int | None,
        invoice_id: int | None,
    ) -> None:
        """Apply serial changes for a freshly-created set of line items.

        *items* is a sequence of ``(item_schema, product, quantity_decimal)``
        tuples as returned by :meth:`InvoiceProcessor.validate_items`.  Only
        products with ``track_serials=True`` are touched.
        """
        for item_schema, product, _quantity_value in items:
            if not product.track_serials:
                continue
            codes = self._codes_for(item_schema)
            if voucher_type == "purchase":
                self._register(
                    codes,
                    product_id=product.id,
                    company_id=company_id,
                    invoice_id=invoice_id,
                )
            else:
                self._consume(
                    codes,
                    product_id=product.id,
                    company_id=company_id,
                    invoice_id=invoice_id,
                )

    def apply_invoice_changes(
        self,
        invoice: Invoice,
        payload: InvoiceCreate,
        *,
        company_id: int | None,
    ) -> None:
        """Apply the per-product set-diff of serials when editing an invoice.

        Compares the serials currently attached to *invoice* against the ones in
        *payload* and moves only the difference, so unchanged units keep their
        row — and their history — across a save.
        """
        logger.info(
            "serials: applying set-diff for invoice_id=%s company_id=%s",
            invoice.id,
            company_id,
        )
        existing: dict[int, dict[str, ProductSerial]] = {}
        for row in self._invoice_rows(invoice, include_void=False):
            existing.setdefault(row.product_id, {})[row.serial_number.upper()] = row

        incoming: dict[int, dict[str, str]] = {}
        for item in payload.items:
            for code in self._codes_for(item):
                incoming.setdefault(item.product_id, {})[code.upper()] = code

        self._require_unserialed_edit(invoice, payload, company_id=company_id)
        unserialed = self.unserialed_products(invoice)

        billed = {item.product_id for item in payload.items}
        diffs: list[tuple[int, list[ProductSerial], list[str]]] = []
        for product_id in set(existing) | set(incoming):
            product = self._get_product(
                product_id, company_id, f"editing invoice {invoice.id}"
            )
            # A product whose flag was switched off can carry no serials on the
            # edit, so the units its line went out with stay put while the
            # invoice still bills it — the history of what shipped stays
            # readable. Once the edit drops it, they go back (#1068). A line
            # billed before the flag was switched on has no serials to move.
            if product_id in billed and (
                not product.track_serials or product_id in unserialed
            ):
                continue
            current = existing.get(product_id, {})
            wanted = incoming.get(product_id, {})
            removed = [current[key] for key in current.keys() - wanted.keys()]
            added = [wanted[key] for key in wanted.keys() - current.keys()]
            if removed or added:
                diffs.append((product_id, removed, added))

        # Removals first across every product: a unit moved from one line to
        # another has to leave the first before the unique index will take it.
        for _product_id, removed, _added in diffs:
            if invoice.voucher_type == "purchase":
                self._unregister(removed)
            else:
                self._release(removed)

        for product_id, _removed, added in diffs:
            if invoice.voucher_type == "purchase":
                self._register(
                    added,
                    product_id=product_id,
                    company_id=company_id,
                    invoice_id=invoice.id,
                )
            else:
                self._consume(
                    added,
                    product_id=product_id,
                    company_id=company_id,
                    invoice_id=invoice.id,
                )

    def reverse_invoice_serials(self, invoice: Invoice) -> dict[int, int]:
        """Undo the serial effect of *invoice*.  Used when cancelling.

        Returns ``{product_id: units}`` for a purchase: the units this cancel took
        out of stock. The stock to remove is that count, not the billed quantity,
        because a unit already written off is no longer in stock to remove (#1353).
        A sale returns ``{}``.

        A cancelled purchase voids the units it brought in, and refuses outright
        if any of them has already gone out to a customer.  A cancelled sale
        puts its units back in stock but *keeps* ``sales_invoice_id`` — it is the
        only record of which handsets went out on this invoice, and both the
        invoice view and :meth:`restore_invoice_serials` read it back.
        """
        logger.info(
            "serials: reversing invoice_id=%s voucher_type=%s",
            invoice.id,
            invoice.voucher_type,
        )
        if invoice.voucher_type == "purchase":
            self._require_unserialed_lines(
                invoice,
                company_id=invoice.company_id,
                how="came in on this purchase",
                action="cancel it",
            )
        rows = self._invoice_rows(invoice, include_void=False)
        removed: dict[int, int] = {}
        if not rows:
            return removed

        if invoice.voucher_type == "purchase":
            for row in rows:
                if row.status == STATUS_SOLD:
                    sold_on = self._invoice_number(row.sales_invoice_id)
                    detail = (
                        f"Serial {row.serial_number} from this purchase has already been sold"
                    )
                    if sold_on:
                        detail += f" on {sold_on}"
                    logger.warning(
                        "serials: refusing to cancel purchase invoice_id=%s — %s is sold",
                        invoice.id,
                        row.serial_number,
                    )
                    raise HTTPException(
                        status_code=400,
                        detail=f"{detail}. Cancel that sale first",
                    )
            for row in rows:
                row.status = STATUS_VOID
                # Remembered so restore revives these units and not one that was
                # written off or returned before the cancel (#1353).
                row.voided_by_cancel = True
                removed[row.product_id] = removed.get(row.product_id, 0) + 1
        else:
            for row in rows:
                if row.status == STATUS_SOLD:
                    row.status = STATUS_IN_STOCK
        self.db.flush()
        return removed

    def restore_invoice_serials(self, invoice: Invoice, *, company_id: int) -> dict[int, int]:
        """Re-apply the serial effect of a previously-cancelled *invoice*.

        Returns ``{product_id: units}`` for a purchase: the units brought back into
        stock, which is the stock to add (#1353). A sale returns ``{}``.
        """
        logger.info(
            "serials: restoring invoice_id=%s company_id=%s",
            invoice.id,
            company_id,
        )
        if invoice.voucher_type == "purchase":
            voided = [
                row
                for row in self._invoice_rows(invoice, include_void=True)
                if row.status == STATUS_VOID and row.voided_by_cancel
            ]
            revived: dict[int, int] = {}
            for row in voided:
                clash = self._live_row(row.serial_number, company_id)
                if clash is not None:
                    detail = (
                        f"Serial {row.serial_number} has been registered again "
                        "since this purchase was cancelled"
                    )
                    source = self._invoice_number(clash.purchase_invoice_id)
                    if source:
                        detail += f" on {source}"
                    raise HTTPException(
                        status_code=400,
                        detail=f"{detail}. Remove it there before restoring this purchase",
                    )
                row.status = STATUS_IN_STOCK
                row.voided_by_cancel = False
                revived[row.product_id] = revived.get(row.product_id, 0) + 1
                # Flush per row so the partial unique index sees each one before
                # the next is checked.
                self.db.flush()
            return revived

        self._require_unserialed_lines(
            invoice,
            company_id=company_id,
            how="was sold on this invoice",
            action="restore this invoice",
        )
        unserialed = self.unserialed_products(invoice)
        billed = self.billed_serials(invoice)
        available: dict[int, list[ProductSerial]] = {}
        for row in self._invoice_rows(invoice, include_void=False):
            if row.status == STATUS_IN_STOCK:
                available.setdefault(row.product_id, []).append(row)

        for item in invoice.items:
            if item.product_id in unserialed:
                # Sold before tracking was switched on: no serial went out (#1068).
                continue
            product = self._get_product(
                item.product_id, company_id, f"restoring invoice {invoice.id}"
            )
            if item.product_id in billed:
                self._restore_billed(
                    invoice, product, billed[item.product_id], item.quantity, company_id=company_id
                )
                continue
            # No record on the line (saved before #1302): the rows still linked to
            # the invoice are its units.
            rows = available.get(item.product_id, [])
            if not product.track_serials:
                # Tracking was switched off since. The units cancel left linked are
                # what the invoice sold, so they go out again (#1068); while
                # untracked no sale can take them, so nothing more is required.
                for row in rows:
                    row.status = STATUS_SOLD
                    row.sales_invoice_id = invoice.id
                continue
            required = int(Decimal(str(item.quantity)))
            if len(rows) < required:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{product.name} no longer has the {required} serial "
                        f"number{'' if required == 1 else 's'} it was invoiced "
                        "with — they have gone out on another invoice"
                    ),
                )
            for row in rows:
                row.status = STATUS_SOLD
                row.sales_invoice_id = invoice.id
        self.db.flush()
        return {}

    def _restore_billed(
        self,
        invoice: Invoice,
        product: Product,
        codes: list[str],
        quantity,
        *,
        company_id: int,
    ) -> None:
        """Send the units a restored sale line recorded back out on it (#1302).

        The codes come from the line, not from the units' link, which a later
        sale of the same unit takes over. Each unit must be back on the shelf; one
        sold on a live invoice is refused, naming it. Once tracking is switched off
        no sale can take a unit, so only the ones still on the shelf go out (#1068).
        """
        rows = self._live_rows(codes, company_id)
        taken: list[ProductSerial] = []
        for code in codes:
            row = rows.get(code.upper())
            if row is not None and row.product_id == product.id and (
                row.status == STATUS_IN_STOCK or row.sales_invoice_id == invoice.id
            ):
                taken.append(row)
                continue
            if not product.track_serials:
                continue
            if row is not None and row.product_id == product.id and row.status == STATUS_SOLD:
                sold_on = self._invoice_number(row.sales_invoice_id) or "another invoice"
                logger.warning(
                    "serials: refusing to restore invoice_id=%s — %s is sold on invoice_id=%s",
                    invoice.id,
                    code,
                    row.sales_invoice_id,
                )
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Serial {code} from this invoice has since been sold on {sold_on}. "
                        "Cancel that sale, or take the serial off it, before restoring this invoice"
                    ),
                )
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Serial {code} from this invoice is no longer in stock, "
                    "so the invoice cannot be restored"
                ),
            )
        required = int(Decimal(str(quantity)))
        if product.track_serials and len(taken) < required:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{product.name} no longer has the {required} serial "
                    f"number{'' if required == 1 else 's'} it was invoiced "
                    "with — they have gone out on another invoice"
                ),
            )
        for row in taken:
            row.status = STATUS_SOLD
            row.sales_invoice_id = invoice.id

    # ------------------------------------------------------------------
    # Lines saved before tracking was switched on (#1068)
    # ------------------------------------------------------------------

    @staticmethod
    def unserialed_products(invoice: Invoice) -> set[int]:
        """Products whose lines on *invoice* were saved carrying no serial numbers.

        Read from the lines (``serials_applied``), not the product: "Track
        serials" may have been switched on since. Undoing such a line moves no
        serial row. A line with no record is left to the old rule.
        """
        carried = {item.product_id for item in invoice.items if item.serials_applied}
        return {
            item.product_id for item in invoice.items if item.serials_applied is False
        } - carried

    def linked_serials(self, invoice: Invoice) -> dict[int, list[str]]:
        """``{product_id: [serial_number]}`` of the live serial rows on *invoice*.

        Its keys are the products whose lines carry serials.
        """
        rows = (
            self.db.query(ProductSerial.product_id, ProductSerial.serial_number)
            .filter(
                or_(
                    ProductSerial.purchase_invoice_id == invoice.id,
                    ProductSerial.sales_invoice_id == invoice.id,
                ),
                ProductSerial.status != STATUS_VOID,
            )
            .order_by(ProductSerial.id.asc())
        )
        linked: dict[int, list[str]] = {}
        for product_id, serial_number in rows:
            linked.setdefault(product_id, []).append(serial_number)
        return linked

    @staticmethod
    def billed_serials(invoice: Invoice) -> dict[int, list[str]]:
        """``{product_id: [serial_number]}`` recorded on *invoice*'s sale lines (#1302).

        Only lines with a record; a product without one is left to the linked
        serial rows. Purchases record none: nothing takes their link away.
        """
        if invoice.voucher_type == "purchase":
            return {}
        billed: dict[int, list[str]] = {}
        for item in invoice.items or []:
            if item.billed_serials is not None:
                billed.setdefault(item.product_id, list(item.billed_serials))
        return billed

    @staticmethod
    def untracked_line_error(
        name: str, how: str, action: str, *, codes_given: bool = False
    ) -> HTTPException:
        """Why a line saved before tracking was switched on cannot be undone as asked.

        The way out is to do it untracked: with tracking off nothing needs a
        serial, and switching it back on reconciles the serials with the shelf
        (#918, #925).
        """
        way_out = (
            f"serial tracking for {name}, {action}, then turn it back on and give "
            "the serial numbers of the units on the shelf."
        )
        if codes_given:
            reason = f"so it takes no serial numbers here. Leave them out, or turn off {way_out}"
        else:
            reason = f"so there is no record of which serial numbers leave the shelf. Turn off {way_out}"
        return HTTPException(
            status_code=400,
            detail=f"{name} {how} before serial tracking was turned on, {reason}",
        )

    def require_unserialed_stock(
        self,
        product: Product,
        quantity: Decimal,
        *,
        company_id: int | None,
        how: str,
        action: str,
    ) -> None:
        """Raise 400 unless *quantity* units of *product* on the shelf have no serial.

        A line saved before tracking was switched on takes units off the shelf
        without a serial row going with them. That is sound only for units no
        serial covers; any more and the in-stock serials would outnumber the
        shelf, offering units that are gone (#925).
        """
        if quantity <= 0:
            return
        # The app's sessions don't autoflush (src/db/session.py), and a note's
        # earlier lines change stock without flushing, so send those changes
        # before reading the shelf or each line would see the stock from before
        # the note.
        self.db.flush()
        query = self.db.query(Inventory.quantity).filter(Inventory.product_id == product.id)
        if company_id is not None:
            query = query.filter(company_scope(Inventory.company_id, company_id))
        stock = Decimal(str(query.scalar() or 0))
        spare = stock - self.count_in_stock(product.id, company_id=company_id)
        if spare >= quantity:
            return
        logger.warning(
            "serials: refusing to take %s unserialed unit(s) of product_id=%s (spare=%s)",
            quantity,
            product.id,
            spare,
        )
        raise self.untracked_line_error(product.name, how, action)

    def _require_unserialed_lines(
        self, invoice: Invoice, *, company_id: int | None, how: str, action: str
    ) -> None:
        """Check the units the invoice's unserialed lines take off the shelf when undone.

        Called where undoing the invoice takes stock out: restoring a sale and
        cancelling a purchase.
        """
        for product_id in self.unserialed_products(invoice):
            product = self._get_product(product_id, company_id, f"undoing invoice {invoice.id}")
            if not product.track_serials:
                continue
            quantity = sum(
                (
                    Decimal(str(item.quantity))
                    for item in invoice.items
                    if item.product_id == product_id
                    and InventoryManager.line_moved_stock(item, product)
                ),
                Decimal("0"),
            )
            self.require_unserialed_stock(
                product, quantity, company_id=company_id, how=how, action=action
            )

    def _require_unserialed_edit(
        self, invoice: Invoice, payload: InvoiceCreate, *, company_id: int | None
    ) -> None:
        """Check the units an edit takes off the shelf for a line billed untracked.

        The edit keeps the product's stock rule (#905), so its stock moves by the
        change in quantity; only a move off the shelf needs units with no serial.
        """
        for product_id in self.unserialed_products(invoice):
            product = self._get_product(product_id, company_id, f"editing invoice {invoice.id}")
            lines = [item for item in invoice.items if item.product_id == product_id]
            if not product.track_serials or not any(
                InventoryManager.line_moved_stock(item, product) for item in lines
            ):
                continue
            before = sum(
                (InventoryManager.effect_for_voucher_type(item.quantity, invoice.voucher_type) for item in lines),
                Decimal("0"),
            )
            after = sum(
                (
                    InventoryManager.effect_for_voucher_type(item.quantity, payload.voucher_type)
                    for item in payload.items
                    if item.product_id == product_id
                ),
                Decimal("0"),
            )
            self.require_unserialed_stock(
                product,
                before - after,
                company_id=company_id,
                how="was billed on this invoice",
                action="save the invoice",
            )

    # ------------------------------------------------------------------
    # Read paths
    # ------------------------------------------------------------------

    def lookup(self, code: str, company_id: int | None) -> ProductSerial | None:
        """Resolve a scanned *code* to its live unit, case-insensitively."""
        normalized = self.normalize(code)
        if not normalized:
            return None
        return self._live_row(normalized, company_id)

    def serials_for_invoices(
        self, invoices: list[Invoice]
    ) -> dict[int, dict[int, list[str]]]:
        """``{invoice_id: {product_id: [serial_number]}}`` for a whole page.

        One query for every invoice on the page — the invoice list would
        otherwise issue one per row.
        """
        wanted = {invoice.id for invoice in invoices if invoice.id is not None}
        if not wanted:
            return {}

        rows = (
            self.db.query(ProductSerial)
            .filter(
                or_(
                    ProductSerial.purchase_invoice_id.in_(wanted),
                    ProductSerial.sales_invoice_id.in_(wanted),
                )
            )
            .order_by(ProductSerial.id.asc())
            .all()
        )

        # A sale line's own record wins over the rows: a cancelled sale's units
        # may have gone out on another invoice since, which took their link (#1302).
        billed = {invoice.id: self.billed_serials(invoice) for invoice in invoices if invoice.id in wanted}

        result: dict[int, dict[int, list[str]]] = {}
        for row in rows:
            for invoice_id in {row.purchase_invoice_id, row.sales_invoice_id} & wanted:
                if row.product_id in billed.get(invoice_id, {}):
                    continue
                result.setdefault(invoice_id, {}).setdefault(
                    row.product_id, []
                ).append(row.serial_number)
        for invoice_id, by_product in billed.items():
            for product_id, codes in by_product.items():
                if codes:
                    result.setdefault(invoice_id, {})[product_id] = codes
        return result

    def has_marked_units(self, *, product_id: int, company_id: int | None, note: str) -> bool:
        """Whether any unit of *product_id* carries *note*, the mark a return stamps."""
        query = self.db.query(ProductSerial.id).filter(
            ProductSerial.product_id == product_id,
            ProductSerial.note == note,
        )
        return self._scoped(query, company_id).first() is not None

    def serials_for_invoice(self, invoice: Invoice) -> dict[int, list[str]]:
        """``{product_id: [serial_number]}`` for a single invoice."""
        return self.serials_for_invoices([invoice]).get(invoice.id, {})

    # ------------------------------------------------------------------
    # Stock-level operations — the flows with no invoice behind them
    # ------------------------------------------------------------------

    @classmethod
    def normalize_codes(cls, values: list[str] | None) -> list[str]:
        """Normalized, blank-free serial numbers from a raw payload list."""
        return cls._checked_length([code for code in (cls.normalize(value) for value in values or []) if code])

    def _require_no_duplicates(self, codes: list[str]) -> None:
        """Reject a code listed twice in the same request.

        The partial unique index would catch it on a register, but only at flush
        time as a 500 — and on a write-off or a return it would not catch it at
        all, silently moving one unit where the caller counted two.
        """
        seen: set[str] = set()
        for code in codes:
            if code.upper() in seen:
                raise HTTPException(
                    status_code=400,
                    detail=f"Serial {code} is listed more than once",
                )
            seen.add(code.upper())

    def _require_unregistered(self, code: str, row: ProductSerial | None) -> None:
        """Raise 400 unless *code* is free to be taken into stock outside an invoice.

        :meth:`_require_registrable` lets a row through when it already belongs
        to the invoice being saved.  Stock registration has no invoice to match,
        and a ``NULL`` purchase pointer must not read as "the same invoice" —
        that would let opening stock silently adopt somebody else's unit.
        """
        if row is None:
            return
        detail = f"Serial {code} is already registered to {self._product_name(row.product_id)}"
        source = self._invoice_number(row.purchase_invoice_id)
        if source:
            detail += f" on {source}"
        logger.warning(
            "serials: stock registration collision for %s (existing_id=%s status=%s)",
            code,
            row.id,
            row.status,
        )
        raise HTTPException(status_code=400, detail=detail)

    def count_in_stock(self, product_id: int, *, company_id: int | None) -> int:
        """How many units of *product_id* are ``in_stock`` right now."""
        query = self.db.query(func.count(ProductSerial.id)).filter(
            ProductSerial.product_id == product_id,
            ProductSerial.status == STATUS_IN_STOCK,
        )
        return int(self._scoped(query, company_id).scalar() or 0)

    def register_stock(
        self,
        codes: list[str],
        *,
        product_id: int,
        company_id: int | None,
        note: str | None = None,
    ) -> None:
        """Receive *codes* as in-stock units of *product_id* outside any invoice.

        Backs a product's opening stock, the backfill that turns tracking on for
        a product that already has stock, and the positive side of a stock
        adjustment — none of which have a purchase entry to hang the units on.
        """
        if not codes:
            return
        self._require_no_duplicates(codes)
        existing = self._live_rows(codes, company_id)
        for code in codes:
            self._require_unregistered(code, existing.get(code.upper()))
        self._register(
            codes, product_id=product_id, company_id=company_id, invoice_id=None
        )
        if note:
            for row in self._live_rows(codes, company_id).values():
                row.note = note
            self.db.flush()

    def keep_only(
        self,
        keep_codes: list[str],
        *,
        product_id: int,
        company_id: int | None,
        note: str | None = None,
    ) -> int:
        """Write off every in-stock serial of *product_id* except *keep_codes*.

        Used when serial tracking is turned back on after units left while the
        product was untracked (#918): the merchant names the serials of the units
        still on the shelf, and the remaining in-stock rows are voided so the
        invariant ``inventory.quantity == count(in_stock serials)`` holds again.
        Each kept code must be an in-stock serial of this product.

        Returns the number of rows voided.
        """
        self._require_no_duplicates(keep_codes)
        rows = self._scoped(
            self.db.query(ProductSerial).filter(
                ProductSerial.product_id == product_id,
                ProductSerial.status == STATUS_IN_STOCK,
            ),
            company_id,
        ).all()
        by_code = {row.serial_number.upper(): row for row in rows}
        for code in keep_codes:
            if code.upper() not in by_code:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Serial {code} is not an in-stock unit of "
                        f"{self._product_name(product_id)} — the kept serials must be "
                        "units currently on the shelf"
                    ),
                )
        keep = {code.upper() for code in keep_codes}
        voided = 0
        for row in rows:
            if row.serial_number.upper() in keep:
                continue
            row.status = STATUS_VOID
            # Reconciliation, not a unit leaving the bill: unlink it so the
            # purchase that carried it no longer counts it toward its quantity,
            # which cancel and restore read to size the stock they move (#1353).
            row.purchase_invoice_id = None
            if note:
                row.note = note
            voided += 1
        if voided:
            self.db.flush()
            logger.info(
                "serials: wrote off %s unit(s) of product_id=%s, kept %s",
                voided,
                product_id,
                sorted(keep),
            )
        return voided

    def void_stock(
        self,
        codes: list[str],
        *,
        product_id: int,
        company_id: int | None,
        note: str | None = None,
    ) -> None:
        """Write *codes* off stock — the negative side of a stock adjustment.

        Voided rather than deleted: the unit existed, and the write-off with its
        note is the record of where it went.
        """
        if not codes:
            return
        self._require_no_duplicates(codes)
        existing = self._live_rows(codes, company_id)
        for code in codes:
            row = self._require_sellable(
                code, existing.get(code.upper()), product_id=product_id, invoice_id=None
            )
            if row.status != STATUS_IN_STOCK:
                raise HTTPException(
                    status_code=400,
                    detail=f"Serial {code} is not in stock and cannot be written off",
                )
            row.status = STATUS_VOID
            if note:
                row.note = note
        self.db.flush()
        logger.info(
            "serials: wrote off %s unit(s) of product_id=%s",
            len(codes),
            product_id,
        )

    # ------------------------------------------------------------------
    # Credit-note returns
    # ------------------------------------------------------------------

    def apply_credit_note_return(
        self,
        codes: list[str],
        *,
        product_id: int,
        company_id: int | None,
        invoice_id: int | None,
        note: str | None = None,
    ) -> None:
        """Take *codes* back into stock from the sale that carried them.

        Each code must be ``sold`` on *invoice_id* — a customer can only hand
        back the unit that invoice actually went out with.  ``sales_invoice_id``
        is left in place, exactly as on a cancelled sale: it is the only record
        of which handset went out on that invoice, and it is what
        :meth:`reverse_credit_note_return` reads back.
        """
        if not codes:
            return
        self._require_no_duplicates(codes)
        existing = self._live_rows(codes, company_id)
        for code in codes:
            row = existing.get(code.upper())
            if row is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Serial {code} is not a known unit — check the code",
                )
            if row.product_id != product_id:
                raise HTTPException(
                    status_code=400,
                    detail=f"Serial {code} is registered to {self._product_name(row.product_id)}",
                )
            if row.status != STATUS_SOLD or row.sales_invoice_id != invoice_id:
                sold_on = self._invoice_number(invoice_id) or f"invoice {invoice_id}"
                logger.warning(
                    "serials: return of %s rejected (status=%s sales_invoice_id=%s wanted=%s)",
                    code,
                    row.status,
                    row.sales_invoice_id,
                    invoice_id,
                )
                raise HTTPException(
                    status_code=400,
                    detail=f"Serial {code} did not go out on {sold_on}",
                )
            row.status = STATUS_IN_STOCK
            if note:
                row.note = note
        self.db.flush()
        logger.info(
            "serials: returned %s unit(s) of product_id=%s from invoice_id=%s",
            len(codes),
            product_id,
            invoice_id,
        )

    def apply_credit_note_supplier_return(
        self,
        codes: list[str],
        *,
        product_id: int,
        company_id: int | None,
        invoice_id: int | None,
        note: str | None = None,
    ) -> None:
        """Send *codes* back to the supplier they arrived from.

        Each code must be a unit still in stock that came in on *invoice_id* —
        you cannot return to one supplier what another shipped.  The row is
        voided rather than deleted, exactly as a cancelled purchase does it:
        the unit existed and this note is the record of where it went, and a
        voided row is outside ``ux_product_serials_company_number``, so the
        supplier can ship the same IMEI again later.
        """
        if not codes:
            return
        self._require_no_duplicates(codes)
        existing = self._live_rows(codes, company_id)
        for code in codes:
            row = existing.get(code.upper())
            if row is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Serial {code} is not a known unit — check the code",
                )
            if row.product_id != product_id:
                raise HTTPException(
                    status_code=400,
                    detail=f"Serial {code} is registered to {self._product_name(row.product_id)}",
                )
            if row.purchase_invoice_id != invoice_id:
                came_in_on = self._invoice_number(invoice_id) or f"invoice {invoice_id}"
                logger.warning(
                    "serials: supplier return of %s rejected (purchase_invoice_id=%s wanted=%s)",
                    code,
                    row.purchase_invoice_id,
                    invoice_id,
                )
                raise HTTPException(
                    status_code=400,
                    detail=f"Serial {code} did not come in on {came_in_on}",
                )
            if row.status != STATUS_IN_STOCK:
                sold_on = self._invoice_number(row.sales_invoice_id)
                detail = f"Serial {code} is no longer in stock"
                if row.status == STATUS_SOLD:
                    detail = f"Serial {code} has already been sold"
                    if sold_on:
                        detail += f" on {sold_on}"
                    detail += ". Cancel that sale before returning it to the supplier"
                raise HTTPException(status_code=400, detail=detail)
            row.status = STATUS_VOID
            if note:
                row.note = note
            # Flush per row so the partial unique index sees each void before
            # the next code is looked up.
            self.db.flush()
        logger.info(
            "serials: returned %s unit(s) of product_id=%s to the supplier on invoice_id=%s",
            len(codes),
            product_id,
            invoice_id,
        )

    def reverse_credit_note_supplier_return(
        self,
        *,
        product_id: int,
        company_id: int | None,
        invoice_id: int | None,
        note: str,
        quantity: int,
    ) -> None:
        """Bring back the units a cancelled purchase return sent out.

        Found by the *note* the return stamped on them rather than by product
        alone, so cancelling one of several returns against the same purchase
        restores exactly the units that return carried.
        """
        if quantity <= 0:
            return
        query = self.db.query(ProductSerial).filter(
            ProductSerial.product_id == product_id,
            ProductSerial.purchase_invoice_id == invoice_id,
            ProductSerial.status == STATUS_VOID,
            ProductSerial.note == note,
        )
        rows = (
            self._scoped(query, company_id)
            .order_by(ProductSerial.id.asc())
            .limit(quantity)
            .all()
        )
        if len(rows) < quantity:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{self._product_name(product_id)} no longer has the {quantity} "
                    f"unit{'' if quantity == 1 else 's'} this credit note returned "
                    "to the supplier"
                ),
            )
        for row in rows:
            clash = self._live_row(row.serial_number, company_id)
            if clash is not None:
                detail = (
                    f"Serial {row.serial_number} has been registered again since "
                    "it was returned to the supplier"
                )
                source = self._invoice_number(clash.purchase_invoice_id)
                if source:
                    detail += f" on {source}"
                raise HTTPException(
                    status_code=400,
                    detail=f"{detail}. Remove it there before cancelling this credit note",
                )
            row.status = STATUS_IN_STOCK
            row.note = None
            # Flush per row so the partial unique index sees each restore
            # before the next is checked.
            self.db.flush()
        logger.info(
            "serials: brought back %s unit(s) of product_id=%s from a cancelled supplier return on invoice_id=%s",
            len(rows),
            product_id,
            invoice_id,
        )

    def _resold_detail(self, product_id: int, company_id: int | None, note: str, quantity: int) -> str:
        """Why a return's units cannot go back out: name the sale that took them since."""
        name = self._product_name(product_id)
        query = self.db.query(ProductSerial.sales_invoice_id).filter(
            ProductSerial.product_id == product_id,
            ProductSerial.status == STATUS_SOLD,
            ProductSerial.note == note,
        )
        invoice_ids = sorted({invoice_id for (invoice_id,) in self._scoped(query, company_id).all() if invoice_id})
        numbers = [self._invoice_number(invoice_id) or str(invoice_id) for invoice_id in invoice_ids]
        if not numbers:
            return (
                f"{name} no longer has the {quantity} returned "
                f"unit{'' if quantity == 1 else 's'} this credit note took back — "
                "they have gone out on another invoice"
            )
        if len(numbers) == 1:
            return (
                f"The {name} returned on this credit note was sold again on invoice {numbers[0]}. "
                f"Cancel invoice {numbers[0]} first."
            )
        return (
            f"The {name} returned on this credit note was sold again on invoices {', '.join(numbers)}. "
            "Cancel those invoices first."
        )

    def reverse_credit_note_return(
        self,
        *,
        product_id: int,
        company_id: int | None,
        invoice_id: int | None,
        note: str,
        quantity: int,
    ) -> None:
        """Send the units a cancelled return brought back out on their sale again.

        The rows are found by the *note* the return stamped on them rather than
        by product alone, so cancelling one of several returns against the same
        invoice sends back exactly the units that return carried — serials are
        not fungible. A unit sold again keeps the note, so once that later sale
        is cancelled (or the unit taken off it) the unit is back in stock with
        the note and this return can be cancelled (#1080).
        """
        if quantity <= 0:
            return
        query = self.db.query(ProductSerial).filter(
            ProductSerial.product_id == product_id,
            ProductSerial.status == STATUS_IN_STOCK,
            ProductSerial.note == note,
        )
        rows = (
            self._scoped(query, company_id)
            .order_by(ProductSerial.id.asc())
            .limit(quantity)
            .all()
        )
        if len(rows) < quantity:
            raise HTTPException(status_code=400, detail=self._resold_detail(product_id, company_id, note, quantity))
        for row in rows:
            row.status = STATUS_SOLD
            row.sales_invoice_id = invoice_id
            row.note = None
        self.db.flush()
        logger.info(
            "serials: reversed the return of %s unit(s) of product_id=%s onto invoice_id=%s",
            len(rows),
            product_id,
            invoice_id,
        )
