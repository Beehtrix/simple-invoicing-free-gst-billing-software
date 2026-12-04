"""
InventoryManager service — centralizes all inventory quantity operations:
  * applying voucher effects
  * checking stock availability before sales
  * updating quantities (create row if absent, guard against negative stock)
  * reversing / restoring invoice inventory on cancel / restore
  * computing net deltas when an invoice is edited
"""

import logging
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal

from fastapi import HTTPException
from sqlalchemy import case, func
from sqlalchemy.orm import Session

from src.core.document_limits import QUANTITY_STORAGE_CUTOFF
from src.models.inventory import Inventory
from src.models.invoice import Invoice, InvoiceItem
from src.models.product import Product
from src.models.product_serial import ProductSerial
from src.schemas.invoice import InvoiceCreate
from src.services.company_access import company_scope

logger = logging.getLogger(__name__)


def _plain_quantity(value: Decimal) -> str:
    """3 rather than 3.000, so a shop owner reads the number they typed."""
    return format(value.normalize(), "f")


def shortfall_detail(
    action: str | None,
    document: str | None,
    product_name: str | None,
    on_hand: Decimal,
    needed: Decimal,
    context: str,
    voucher_type: str | None = None,
) -> str:
    """The 400 text for stock that can't cover a reversal, edit or return.

    Names the document by its number and the item by its name, never a database
    id. ``action`` is "cancel", "edit" or "return"; anything else reads as the
    general "not enough in stock" line. Without a product name it falls back to
    the older wording.

    The refusal never claims to know why the stock went: it left through sales,
    delivery challans, supplier returns or a manual change, and an owner sent
    looking for sales that don't exist is worse off than one told to add stock.
    ``voucher_type`` picks the noun (a sale is an invoice, a purchase is a bill)
    and the ending of an edit refusal: only a purchase bill gets "reduce the
    quantity by N or less" (#1332).
    """
    if not product_name:
        return f"Insufficient inventory while {context}"
    stock, need = _plain_quantity(on_hand), _plain_quantity(needed)
    if action == "cancel" and document:
        return (
            f"Can't cancel bill {document}: it added {need} {product_name}, but stock is now "
            f"{stock}. Add stock for {product_name} first, or undo the sales, challans or "
            "stock changes that used it."
        )
    if action == "edit" and document:
        message = (
            f"Can't save {'invoice' if voucher_type == 'sales' else 'bill'} {document}: "
            f"{product_name} would go below zero ({stock} in stock, this change takes out "
            f"{need}). Add stock for {product_name} first."
        )
        # "Reduce the quantity by N or less" only fits a purchase bill being
        # lowered. A sale that went above stock has to come down by at least
        # the shortfall, and at 0 in stock there is no number to give.
        if voucher_type != "sales" and on_hand > 0:
            message = f"{message[:-1]}, or reduce the quantity by {stock} or less."
        return message
    if action == "return" and document:
        return f"Can't return {need} {product_name} on credit note {document}: stock is only {stock}."
    return f"Not enough {product_name} in stock: {stock} in stock, {need} needed."


_DEFERRED_STOCK_CHECK = "deferred_stock_check"


@dataclass
class DeferredStockCheck:
    """Products whose stock went below zero while the check was deferred.

    ``document`` is what the caller is cancelling right now; each product keeps the
    last one that took or kept it below zero, so a refusal at the end names the
    document that left it short rather than one a later cancel made good.
    """

    document: object = None
    short: dict[int, object] = field(default_factory=dict)


@contextmanager
def deferred_stock_check(db: Session) -> Iterator[DeferredStockCheck]:
    """Let stock go below zero inside the block; the caller checks it at the end.

    Deleting a ledger (#1080) cancels a party's documents one at a time, and an
    order that refuses no document cannot always be found: cancelling a return
    takes its goods out of stock again before cancelling the sale puts them back.
    The net change is what matters, so the shortfalls are recorded here instead
    of refused, and the caller refuses the whole change if any is left at the end.
    Nothing else turns this on, so every other stock check is unchanged.
    """
    check = DeferredStockCheck()
    db.info[_DEFERRED_STOCK_CHECK] = check
    try:
        yield check
    finally:
        db.info.pop(_DEFERRED_STOCK_CHECK, None)


def defer_shortfall(db: Session, product_id: int) -> bool:
    """Record a shortfall for the end, if the check is deferred. False means refuse now."""
    check = db.info.get(_DEFERRED_STOCK_CHECK)
    if check is None:
        return False
    check.short[product_id] = check.document
    return True


class InsufficientStockError(HTTPException):
    """HTTP 400 for a sale that needs more stock than is on hand.

    ``detail`` stays a plain string, so every caller that reads it keeps working.
    The app's handler also puts the fields below in the response body, so the
    invoice composer can offer to add the missing stock.
    """

    def __init__(
        self,
        *,
        product_id: int,
        product_name: str,
        available: Decimal,
        required: Decimal,
        document: str = "this invoice",
    ) -> None:
        self.product_id = product_id
        self.product_name = product_name
        self.available = available
        self.required = required
        super().__init__(
            status_code=400,
            detail=(
                f"Insufficient inventory for {product_name}: only "
                f"{_plain_quantity(available)} in stock, and {document} needs "
                f"{_plain_quantity(required)}. Add stock for this product and try again. "
                "If you don't keep count of its stock, edit the product and turn off "
                "stock counting (Maintain inventory) instead."
            ),
        )

    def body(self) -> dict:
        return {
            "detail": self.detail,
            "code": "insufficient_stock",
            "product_id": self.product_id,
            "product_name": self.product_name,
            "available": _plain_quantity(self.available),
            "required": _plain_quantity(self.required),
        }


class InventoryManager:
    """Centralises all inventory quantity operations for invoices."""

    def __init__(self, db: Session) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Pure helpers
    # ------------------------------------------------------------------

    @staticmethod
    def effect_for_voucher_type(quantity: float, voucher_type: str) -> Decimal:
        """Return the signed inventory delta for *quantity* and *voucher_type*.

        Sales reduce stock (negative); purchases increase it (positive).
        """
        quantity_value = Decimal(str(quantity))
        return -quantity_value if voucher_type == "sales" else quantity_value

    # ------------------------------------------------------------------
    # Row-level operations
    # ------------------------------------------------------------------

    def update_quantity(
        self,
        product_id: int,
        quantity_delta: Decimal,
        *,
        company_id: int | None,
        context: str,
        product_name: str | None = None,
        action: str | None = None,
        document: str | None = None,
        voucher_type: str | None = None,
    ) -> None:
        """Apply *quantity_delta* to the inventory row for *product_id*.

        Creates the row if it does not exist yet.  Raises HTTP 400 if the
        resulting quantity would drop below zero or exceed the column limit.
        """
        query = self.db.query(Inventory).filter(Inventory.product_id == product_id)
        if company_id is not None:
            query = (
                query
                .filter(
                    company_scope(Inventory.company_id, company_id)
                )
                # Prefer the tenant-scoped row; fall back to global (NULL) only
                # when no company-specific row exists.
                .order_by(
                    case((Inventory.company_id == company_id, 0), else_=1)
                )
            )
        inventory = query.with_for_update().first()
        if not inventory:
            inventory = Inventory(
                company_id=company_id, product_id=product_id, quantity=0
            )
            self.db.add(inventory)
            self.db.flush()
            logger.debug(
                "inventory: created new row for product_id=%s company_id=%s",
                product_id,
                company_id,
            )

        new_quantity = Decimal(str(inventory.quantity or 0)) + quantity_delta
        if new_quantity < 0 and not defer_shortfall(self.db, product_id):
            logger.warning(
                "inventory: quantity would go negative for product_id=%s "
                "(current=%s delta=%s context=%s)",
                product_id,
                inventory.quantity,
                quantity_delta,
                context,
            )
            raise HTTPException(
                status_code=400,
                detail=shortfall_detail(
                    action,
                    document,
                    product_name,
                    Decimal(str(inventory.quantity or 0)),
                    -quantity_delta,
                    context,
                    voucher_type,
                ),
            )
        if new_quantity >= Decimal(str(QUANTITY_STORAGE_CUTOFF)):
            name = product_name or f"product {product_id}"
            logger.warning(
                "inventory: quantity would exceed storage limit for product_id=%s "
                "(new_qty=%s context=%s)",
                product_id,
                new_quantity,
                context,
            )
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Stock for {name} can't go above 999,999,999.999."
                ),
            )
        inventory.quantity = new_quantity
        logger.debug(
            "inventory: updated product_id=%s delta=%s new_qty=%s (%s)",
            product_id,
            quantity_delta,
            new_quantity,
            context,
        )

    def check_availability(
        self,
        product_id: int,
        quantity: Decimal,
        *,
        company_id: int | None,
        product_name: str,
        document: str = "this invoice",
    ) -> None:
        """Raise HTTP 400 if there is insufficient stock for a sales item.

        Only call this when *voucher_type* is ``"sales"``.
        """
        inventory_query = self.db.query(Inventory).filter(
            Inventory.product_id == product_id
        )
        if company_id is not None:
            inventory_query = (
                inventory_query
                .filter(
                    company_scope(Inventory.company_id, company_id)
                )
                # Prefer the tenant-scoped row over the global fallback row.
                .order_by(
                    case((Inventory.company_id == company_id, 0), else_=1)
                )
            )
        inventory = inventory_query.first()
        on_hand = Decimal(str(inventory.quantity or 0)) if inventory else Decimal("0")
        if on_hand < quantity and not defer_shortfall(self.db, product_id):
            logger.warning(
                "inventory: insufficient stock for product_id=%s "
                "(available=%s required=%s)",
                product_id,
                inventory.quantity if inventory else 0,
                quantity,
            )
            raise InsufficientStockError(
                product_id=product_id,
                product_name=product_name,
                available=on_hand,
                required=quantity,
                document=document,
            )

    # ------------------------------------------------------------------
    # Invoice-level operations
    # ------------------------------------------------------------------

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

    @staticmethod
    def line_moved_stock(item: InvoiceItem, product: Product) -> bool:
        """Whether saving *item* moved stock (#905).

        Read from the line, not the product: "Maintain inventory" may have been
        switched since. A line with no record follows the product's setting now.
        """
        if item.stock_applied is None:
            return bool(product.maintain_inventory)
        return bool(item.stock_applied)

    def stock_policy(self, invoice: Invoice) -> dict[int, bool]:
        """product_id -> whether the invoice's lines for that product moved stock."""
        policy: dict[int, bool] = {}
        for item in invoice.items:
            product = self._get_product(
                item.product_id, invoice.company_id, f"reading invoice {invoice.id}"
            )
            policy[item.product_id] = policy.get(item.product_id, False) or self.line_moved_stock(
                item, product
            )
        return policy

    def _quantity_by_product(
        self, invoice: Invoice, company_id: int | None, context: str
    ) -> tuple[dict[int, Decimal], dict[int, Product]]:
        """The quantity each product moved on *invoice*, with the product row.

        Summed over the lines that moved stock before anything is applied: the
        same item on two lines takes its whole quantity out at once, so a
        refusal names the bill's own total rather than a running balance (#1332).
        """
        totals: dict[int, Decimal] = defaultdict(Decimal)
        products: dict[int, Product] = {}
        for item in invoice.items:
            product = self._get_product(item.product_id, company_id, context)
            if not self.line_moved_stock(item, product):
                continue
            products[item.product_id] = product
            totals[item.product_id] += Decimal(str(item.quantity))
        return totals, products

    def _purchase_quantities(
        self, invoice: Invoice, serial_units: dict[int, int] | None
    ) -> dict[int, Decimal]:
        """product_id -> the stock a purchase puts in or takes out on cancel or restore.

        A product with serial rows linked to the purchase moves the units the
        serial step moved (#1353): a unit written off before the cancel is no
        longer in stock to remove, and restore brings back only the units cancel
        voided. Units billed beyond the linked rows (added while tracking was
        off) carry no serial row and move in full. Products with no linked rows,
        and sales, are left to the billed quantity (an empty result).
        """
        if invoice.voucher_type != "purchase" or serial_units is None:
            return {}
        linked = dict(
            self.db.query(ProductSerial.product_id, func.count(ProductSerial.id))
            .filter(ProductSerial.purchase_invoice_id == invoice.id)
            .group_by(ProductSerial.product_id)
            .all()
        )
        if not linked:
            return {}
        billed: dict[int, Decimal] = defaultdict(Decimal)
        for item in invoice.items:
            if item.product_id not in linked:
                continue
            product = self._get_product(
                item.product_id, invoice.company_id, f"reading invoice {invoice.id}"
            )
            if self.line_moved_stock(item, product):
                billed[item.product_id] += Decimal(str(item.quantity))
        return {
            product_id: min(
                billed[product_id],
                Decimal(serial_units.get(product_id, 0))
                + max(Decimal(0), billed[product_id] - Decimal(count)),
            )
            for product_id, count in linked.items()
            if product_id in billed
        }




    def reverse_invoice_inventory(
        self, invoice: Invoice, *, serial_units: dict[int, int] | None = None
    ) -> None:
        """Undo the inventory effect of all line items on *invoice*.

        Used when cancelling an invoice.  *serial_units* is what the serial
        reversal returned: the units of each tracked product it took off a purchase.
        """
        by_product = self._purchase_quantities(invoice, serial_units)
        logger.info(
            "inventory: reversing invoice_id=%s voucher_type=%s",
            invoice.id,
            invoice.voucher_type,
        )
        totals, products = self._quantity_by_product(
            invoice, invoice.company_id, f"reversing invoice {invoice.id}"
        )
        sign = Decimal(1) if invoice.voucher_type == "sales" else Decimal(-1)
        for product_id, quantity in totals.items():
            quantity = by_product.get(product_id, quantity)
            if quantity == 0:
                continue
            self.update_quantity(
                product_id,
                sign * quantity,
                company_id=invoice.company_id,
                context=f"reversing invoice {invoice.id}",
                product_name=products[product_id].name,
                action="cancel",
                document=invoice.invoice_number or f"#{invoice.id}",
            )

    def restore_invoice_inventory(
        self,
        invoice: Invoice,
        *,
        company_id: int,
        serial_units: dict[int, int] | None = None,
    ) -> None:
        """Re-apply the inventory effect of a previously-cancelled invoice.

        Used when restoring an invoice.  *serial_units* is what the serial restore
        returned: the units of each tracked product it brought back on a purchase.
        """
        by_product = self._purchase_quantities(invoice, serial_units)
        logger.info(
            "inventory: restoring invoice_id=%s company_id=%s",
            invoice.id,
            company_id,
        )
        totals, products = self._quantity_by_product(
            invoice, company_id, f"restoring invoice {invoice.id}"
        )
        sign = Decimal(-1) if invoice.voucher_type == "sales" else Decimal(1)
        for product_id, quantity in totals.items():
            quantity = by_product.get(product_id, quantity)
            if quantity == 0:
                continue
            self.update_quantity(
                product_id,
                sign * quantity,
                company_id=company_id,
                context=f"restoring invoice {invoice.id}",
                product_name=products[product_id].name,
            )

    def apply_invoice_changes(
        self,
        invoice: Invoice,
        payload: InvoiceCreate,
        *,
        company_id: int | None,
    ) -> dict[int, bool]:
        """Compute and apply the *net* inventory delta when editing an invoice.

        Compares existing line items against incoming payload items and applies
        only the difference, avoiding a full reverse-then-reapply cycle.

        A product already on the invoice keeps what its lines did to stock, so an
        edit of an invoice saved before "Maintain inventory" was switched moves
        nothing it would not have moved then (#905). A product new to the invoice
        follows its setting now. Returns that product_id -> moves-stock map, for
        the new lines to record.
        """
        logger.info(
            "inventory: applying net delta for invoice_id=%s company_id=%s",
            invoice.id,
            company_id,
        )
        context = f"editing invoice {invoice.id}"
        policy = self.stock_policy(invoice)
        products: dict[int, Product] = {}
        for item in payload.items:
            if item.product_id not in policy:
                products[item.product_id] = self._get_product(item.product_id, company_id, context)
                policy[item.product_id] = bool(products[item.product_id].maintain_inventory)

        existing_effect: dict[int, Decimal] = defaultdict(lambda: Decimal("0"))
        for item in invoice.items:
            if policy[item.product_id]:
                existing_effect[item.product_id] += self.effect_for_voucher_type(
                    item.quantity, invoice.voucher_type
                )

        next_effect: dict[int, Decimal] = defaultdict(lambda: Decimal("0"))
        for item in payload.items:
            if policy[item.product_id]:
                next_effect[item.product_id] += self.effect_for_voucher_type(
                    item.quantity, payload.voucher_type
                )

        for product_id in set(existing_effect) | set(next_effect):
            delta = next_effect[product_id] - existing_effect[product_id]
            if delta == 0:
                continue

            product = products.get(product_id) or self._get_product(product_id, company_id, context)
            self.update_quantity(
                product_id,
                delta,
                company_id=company_id,
                context=context,
                product_name=product.name,
                action="edit",
                document=invoice.invoice_number or f"#{invoice.id}",
                voucher_type=payload.voucher_type,
            )
        return policy

    def apply_new_items(
        self,
        items: list,
        voucher_type: str,
        *,
        company_id: int | None,
        invoice_id: int | None,
    ) -> None:
        """Apply inventory changes for a freshly-created set of line items.

        *items* is a sequence of ``(item_schema, product, quantity_decimal)``
        tuples as returned by :meth:`InvoiceProcessor.validate_items`.
        Only products with ``maintain_inventory=True`` are touched.
        """
        context = f"applying invoice {invoice_id or 'new'}"
        for item_schema, product, quantity_value in items:
            if not product.maintain_inventory:
                continue
            delta = self.effect_for_voucher_type(item_schema.quantity, voucher_type)
            self.update_quantity(
                item_schema.product_id,
                delta,
                company_id=company_id,
                context=context,
                product_name=product.name,
            )
