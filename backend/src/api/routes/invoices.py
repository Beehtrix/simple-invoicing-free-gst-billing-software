import csv
import logging
from io import BytesIO, StringIO
from datetime import date, datetime  # noqa: F401
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from sqlalchemy import case, func, or_
from sqlalchemy.orm import Session, joinedload
from decimal import Decimal

logger = logging.getLogger(__name__)

from src.services.pdf_paper import Paper, is_thermal, render_pdf, resolve_paper
from src.services.pdf_templates.thermal_template import build_thermal_copies, thermal_invoice_doc
from src.services.pdf_templates.invoice_design import design_for

from src.db.session import get_db
from src.models.company_account import CompanyAccount
from src.models.company import CompanyProfile
from src.models.financial_year import FinancialYear
from src.models.invoice import Invoice, InvoiceItem
from src.models.product import Product
from src.models.product_serial import ProductSerial
from src.models.user import User
from src.schemas.invoice import (
    DuesAgeingOut,
    DueToRepeatOut,
    InvoiceCreate,
    InvoiceItemCreate,
    InvoiceOut,
    InvoiceRepeatOut,
    PaginatedInvoiceOut,
)
from src.api.deps import get_active_company, get_current_user
from src.api.pagination import MAX_PAGE
from src.api.search import contains_pattern
from src.core.analytics import distinct_id_for, track
from src.services.document_totals import copied_discount_note, copied_discount_value
from src.services.financial_year import get_active_fy, get_fy_for_date, require_financial_year_for_date
from src.services.gst_tax_service import india_today
from src.services.invoice_payments import (
    build_invoice_payment_summaries,
    invoice_has_active_payment_allocations,
    outstanding_due_invoices as _outstanding_due_invoices,
)
from src.services.pdf_templates import (
    _build_invoice_html,
    _build_multi_copy_invoice_html,
    _copy_label,
)
from src.services.invoice_cancellation import cancel_invoice_record
from src.services.invoice_creation import create_invoice_record
from src.services import invoice_repeat
from src.services.invoice_processor import InvoiceProcessor, detach_cancelled_credit_notes, invoice_has_credit_notes
from src.services.delivery_challan import (
    close_challan_after_invoice_restored,
    lock_source_challan,
    require_challan_restorable,
)
from src.services.quotation import (
    close_after_invoice_restored,
    lock_invoice,
    lock_invoice_for_status_change,
    require_restorable,
)
from src.services.serial_service import SerialManager
from src.services.tcs import copied_tcs_fields
from src.services.share_documents import (
    RESOURCE_INVOICE,
    document_share_url,
    get_invoice as get_shared_invoice,
    render_invoice_pdf,
)

router = APIRouter()


def _enrich_items_with_product_names(invoices: list[Invoice], db: Session, active_company_id: int) -> None:
    """Attach product_name attribute to each InvoiceItem across all given invoices."""
    all_product_ids = set()
    for inv in invoices:
        for item in (inv.items or []):
            all_product_ids.add(item.product_id)
    if not all_product_ids:
        return
    products = (
        db.query(Product)
        .filter(Product.id.in_(all_product_ids), Product.company_id == active_company_id)
        .all()
    )
    product_map = {p.id: p for p in products}
    for inv in invoices:
        for item in (inv.items or []):
            prod = product_map.get(item.product_id)
            setattr(item, "product_name", prod.name if prod else None)


def _enrich_items_with_serials(invoices: list[Invoice], db: Session) -> None:
    """Attach serial_numbers to each InvoiceItem across all given invoices.

    One query for the whole page: the serials of every invoice are fetched
    together and bucketed per invoice and product.
    """
    serials_by_invoice = SerialManager(db).serials_for_invoices(invoices)
    for inv in invoices:
        by_product = serials_by_invoice.get(inv.id, {})
        for item in (inv.items or []):
            setattr(item, "serial_numbers", by_product.get(item.product_id, []))


def _to_invoice_out(
    invoice: Invoice,
    *,
    payment_summary=None,
) -> InvoiceOut:
    result = InvoiceOut.model_validate(invoice)
    if payment_summary is not None:
        result.paid_amount = payment_summary.paid_amount
        result.tds_amount = payment_summary.tds_amount
        result.remaining_amount = payment_summary.remaining_amount
        result.outstanding_amount = payment_summary.outstanding_amount
        result.payment_status = payment_summary.payment_status
        result.due_in_days = payment_summary.due_in_days
    return result


def build_invoice_out(
    db: Session,
    invoice: Invoice,
    active_company: CompanyProfile,
    warnings: list[str],
) -> InvoiceOut:
    """The response for an invoice that has just been committed."""
    summary = build_invoice_payment_summaries(db, [invoice]).get(invoice.id)
    _enrich_items_with_product_names([invoice], db, active_company.id)
    _enrich_items_with_serials([invoice], db)
    result = _to_invoice_out(invoice, payment_summary=summary)
    result.warnings = warnings
    return result


def track_invoice_created(
    current_user: User,
    invoice: Invoice,
    payload: InvoiceCreate,
    warnings: list[str],
    *,
    source: str | None = None,
) -> None:
    properties = {
        "invoice_id": invoice.id,
        "voucher_type": invoice.voucher_type,
        "line_item_count": len(payload.items),
        "total_amount": float(invoice.total_amount or 0),
        "total_tax_amount": float(invoice.total_tax_amount or 0),
        "tax_inclusive": payload.tax_inclusive,
        "has_invoice_discount": bool(payload.discount_value),
        "serial_line_count": sum(
            1 for line in payload.items if line.serial_numbers
        ),
        "outside_active_fy": "invoice_date_outside_fy" in warnings,
    }
    if source is not None:
        properties["source"] = source
    track("invoice_created", distinct_id_for(current_user), properties)


@router.post("", response_model=InvoiceOut, include_in_schema=False)
@router.post("/", response_model=InvoiceOut)
def create_invoice(
    payload: InvoiceCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    try:
        active_fy = get_active_fy(db, company_id=active_company.id)
        # Before the invoice and its stock: the source bill's row lock is what
        # makes two saves of one "Create bill" end in one bill and a 409 (#1225).
        repeat_source = invoice_repeat.check_repeat_on_create(db, payload, active_company.id)
        invoice, warnings = create_invoice_record(
            db,
            payload,
            created_by=current_user.id,
            company=active_company,
            active_fy=active_fy,
        )
        invoice_repeat.apply_repeat_on_create(db, invoice, payload, active_company.id, repeat_source)
        db.commit()
        db.refresh(invoice)
        result = build_invoice_out(db, invoice, active_company, warnings)
    except HTTPException:
        db.rollback()
        raise
    except Exception:
        logger.exception("Error creating invoice")
        db.rollback()
        raise HTTPException(status_code=500, detail="Failed to create invoice")

    # The app's core conversion event. Captured after the try block, not inside
    # it: the handler turns any stray exception into a 500, and an invoice that
    # is committed and returned must not be reported as a failure because the
    # analytics host was unreachable.
    track_invoice_created(current_user, invoice, payload, warnings)
    return result


def _apply_invoice_filters(
    query,
    db: Session,
    active_company: CompanyProfile,
    *,
    search: str = "",
    show_cancelled: bool = False,
    financial_year_id: int | None = None,
    product_id: int | None = None,
    include_description: bool = False,
    voucher_type: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
):
    """Apply the Invoice Feed filters to a base query. Shared by the list and CSV export endpoints."""
    if not show_cancelled:
        query = query.filter(Invoice.status == "active")
    if financial_year_id is not None:
        query = query.filter(Invoice.financial_year_id == financial_year_id)
    if voucher_type is not None:
        query = query.filter(Invoice.voucher_type == voucher_type)
    if date_from is not None:
        query = query.filter(func.date(Invoice.invoice_date) >= date_from)
    if date_to is not None:
        query = query.filter(func.date(Invoice.invoice_date) <= date_to)
    if search.strip():
        cleaned = search.strip()
        term = contains_pattern(search)
        product_match = Product.name.ilike(term, escape="\\")
        if include_description:
            product_match = or_(product_match, InvoiceItem.description.ilike(term, escape="\\"))
        product_match_subq = (
            db.query(InvoiceItem.invoice_id)
            .join(Product, Product.id == InvoiceItem.product_id)
            .filter(
                Product.company_id == active_company.id,
                product_match,
            )
            .subquery()
        )
        # Serials are stored exactly as the operator typed them but are compared
        # case-insensitively everywhere else (the unique index is on
        # ``upper(serial_number)``), so both sides are upper-cased here too
        # instead of leaning on ilike's collation.
        #
        # Contains-match rather than exact or prefix: an operator reading a
        # handset's box types the whole IMEI, but one reading the sticker on the
        # unit usually types only its last few digits, and both have to land on
        # the same invoice.  A leading wildcard cannot seek in
        # ``ux_product_serials_company_number``, but ``company_id`` is that
        # index's leading column, so Postgres still narrows to this company's
        # rows and matches the pattern from the index rather than the heap.
        #
        # Void rows are deliberately included: a unit whose purchase was later
        # cancelled must still lead back to the voucher it arrived on, which is
        # exactly the trace an operator is doing when they type an IMEI.
        serial_term = contains_pattern(cleaned.upper())
        serial_matches = db.query(ProductSerial).filter(
            # Tenancy: the serial rows themselves are scoped, not just the
            # invoices they point at — a serial must never be able to name an
            # invoice belonging to another company.
            ProductSerial.company_id == active_company.id,
            func.upper(ProductSerial.serial_number).ilike(serial_term, escape="\\"),
        )
        # scalar_subquery() rather than subquery(): these feed IN() directly,
        # and a plain Subquery is coerced with a SAWarning on every call.
        serial_purchase_subq = serial_matches.with_entities(
            ProductSerial.purchase_invoice_id
        ).scalar_subquery()
        serial_sales_subq = serial_matches.with_entities(
            ProductSerial.sales_invoice_id
        ).scalar_subquery()
        query = query.filter(
            or_(
                Invoice.ledger_name.ilike(term, escape="\\"),
                # Our own document number, plus the counterparty's number as
                # recorded on a purchase — an operator typing "the invoice
                # number" means whichever of the two is printed on the paper in
                # front of them.
                Invoice.invoice_number.ilike(term, escape="\\"),
                Invoice.supplier_invoice_number.ilike(term, escape="\\"),
                Invoice.id.in_(product_match_subq),
                Invoice.id.in_(serial_purchase_subq),
                Invoice.id.in_(serial_sales_subq),
            )
        )
    if product_id is not None:
        product_subq = db.query(InvoiceItem.invoice_id).filter(InvoiceItem.product_id == product_id).subquery()
        query = query.filter(Invoice.id.in_(product_subq))
    return query


@router.get("", response_model=PaginatedInvoiceOut, include_in_schema=False)
@router.get("/", response_model=PaginatedInvoiceOut)
def list_invoices(
    page: int = Query(1, ge=1, le=MAX_PAGE),
    page_size: int = Query(20, ge=1, le=500),
    search: str = Query(""),
    show_cancelled: bool = Query(False),
    financial_year_id: int | None = Query(None),
    product_id: int | None = Query(None),
    include_description: bool = Query(False),
    voucher_type: str | None = Query(None),
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    try:
      base = _apply_invoice_filters(
        db.query(Invoice).filter(Invoice.company_id == active_company.id),
        db,
        active_company,
        search=search,
        show_cancelled=show_cancelled,
        financial_year_id=financial_year_id,
        product_id=product_id,
        include_description=include_description,
        voucher_type=voucher_type,
        date_from=date_from,
        date_to=date_to,
      )

      summary_row = base.with_entities(
        func.coalesce(func.sum(Invoice.total_amount), 0),
        func.coalesce(func.sum(case((Invoice.voucher_type == "purchase", Invoice.total_amount), else_=0)), 0),
        func.coalesce(func.sum(case((Invoice.voucher_type == "sales", Invoice.total_amount), else_=0)), 0),
        func.coalesce(func.sum(case((Invoice.status == "cancelled", Invoice.total_amount), else_=0)), 0),
        func.coalesce(func.sum(case((Invoice.status == "active", Invoice.total_amount), else_=0)), 0),
      ).one()

      total_listed = Decimal(summary_row[0] or 0)
      credit_total = Decimal(summary_row[1] or 0)
      debit_total = Decimal(summary_row[2] or 0)
      cancelled_total = Decimal(summary_row[3] or 0)
      active_total = Decimal(summary_row[4] or 0)
      others_total = total_listed - (credit_total + debit_total + cancelled_total)

      total = base.count()
      invoices = (
        base.options(joinedload(Invoice.ledger), joinedload(Invoice.items))
        .order_by(Invoice.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
      )

      payment_summaries = build_invoice_payment_summaries(db, invoices)
      _enrich_items_with_product_names(invoices, db, active_company.id)
      _enrich_items_with_serials(invoices, db)
      items = [_to_invoice_out(invoice, payment_summary=payment_summaries.get(invoice.id)) for invoice in invoices]

      visible_page_total = sum((Decimal(str(item.total_amount or 0)) for item in items), Decimal("0"))

      return PaginatedInvoiceOut(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=(total + page_size - 1) // page_size if total > 0 else 1,
        summary=PaginatedInvoiceOut.SummaryMeta(
          total_listed=float(total_listed),
          credit_total=float(credit_total),
          debit_total=float(debit_total),
          cancelled_total=float(cancelled_total),
          active_total=float(active_total),
          others_total=float(others_total),
          visible_page_total=float(visible_page_total),
          visible_page_count=len(items),
          filtered_count=total,
          include_cancelled=show_cancelled,
          financial_year_id=financial_year_id,
        ),
      )
    except Exception:
        logger.exception("Error listing invoices")
        raise HTTPException(status_code=500, detail="Failed to list invoices")


_VOUCHER_TYPE_LABELS = {"sales": "Sales", "purchase": "Purchase"}

_CSV_COLUMNS = [
    "Invoice Number",
    "Invoice Date",
    "Voucher Type",
    "Party Name",
    "GSTIN",
    "Taxable Value",
    "CGST",
    "SGST",
    "IGST",
    "Grand Total",
    "Payment Status",
]


@router.get("/export")
def export_invoices_csv(
    search: str = Query(""),
    show_cancelled: bool = Query(False),
    financial_year_id: int | None = Query(None),
    product_id: int | None = Query(None),
    include_description: bool = Query(False),
    voucher_type: str | None = Query(None),
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Export every invoice matching the current Invoice Feed filters as CSV (all pages)."""
    try:
        base = _apply_invoice_filters(
            db.query(Invoice).filter(Invoice.company_id == active_company.id),
            db,
            active_company,
            search=search,
            show_cancelled=show_cancelled,
            financial_year_id=financial_year_id,
            product_id=product_id,
            include_description=include_description,
            voucher_type=voucher_type,
            date_from=date_from,
            date_to=date_to,
        )

        invoices = (
            base.options(joinedload(Invoice.ledger))
            .order_by(Invoice.id.desc())
            .all()
        )
        payment_summaries = build_invoice_payment_summaries(db, invoices)

        buffer = StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(_CSV_COLUMNS)
        for invoice in invoices:
            summary = payment_summaries.get(invoice.id)
            if invoice.status == "cancelled":
                payment_status = "cancelled"
            else:
                payment_status = summary.payment_status if summary else "unpaid"
            invoice_date = invoice.invoice_date.date().isoformat() if invoice.invoice_date else ""
            writer.writerow([
                invoice.invoice_number or "",
                invoice_date,
                _VOUCHER_TYPE_LABELS.get(invoice.voucher_type, invoice.voucher_type or ""),
                invoice.ledger_name or "",
                invoice.ledger_gst or "",
                f"{Decimal(invoice.taxable_amount or 0):.2f}",
                f"{Decimal(invoice.cgst_amount or 0):.2f}",
                f"{Decimal(invoice.sgst_amount or 0):.2f}",
                f"{Decimal(invoice.igst_amount or 0):.2f}",
                f"{Decimal(invoice.total_amount or 0):.2f}",
                payment_status,
            ])

        # utf-8-sig: the BOM makes Excel read non-ASCII party names / symbols correctly.
        csv_bytes = buffer.getvalue().encode("utf-8-sig")
        filename = f"invoices_{date.today().isoformat()}.csv"
        return StreamingResponse(
            BytesIO(csv_bytes),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception:
        logger.exception("Error exporting invoices")
        raise HTTPException(status_code=500, detail="Failed to export invoices")


_AGEING_BUCKETS = [
    ("not_yet_due", "Not yet due"),
    ("1_30", "1 to 30 days overdue"),
    ("31_60", "31 to 60 days overdue"),
    ("61_90", "61 to 90 days overdue"),
    ("over_90", "Over 90 days overdue"),
]


def _ageing_bucket_key(days_overdue: int) -> str:
    if days_overdue <= 0:
        return "not_yet_due"
    if days_overdue <= 30:
        return "1_30"
    if days_overdue <= 60:
        return "31_60"
    if days_overdue <= 90:
        return "61_90"
    return "over_90"


@router.get("/dues/ageing", response_model=DuesAgeingOut)
def dues_ageing_summary(
    search: str = Query(""),
    ledger_id: int | None = Query(None),
    due_date_from: date | None = Query(None),
    due_date_to: date | None = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Bucket outstanding dues by days past the due date.

    Uses the date in India, the same definition of overdue as the dashboard,
    so the two surfaces agree. An invoice due today counts as not yet due.
    """
    try:
        today = india_today()
        outstanding_invoices, payment_summaries, _ = _outstanding_due_invoices(
            db,
            active_company.id,
            search=search,
            ledger_id=ledger_id,
            due_date_from=due_date_from,
            due_date_to=due_date_to,
            eager_load=False,
        )
        totals: dict[str, Decimal] = {key: Decimal("0") for key, _ in _AGEING_BUCKETS}
        counts: dict[str, int] = {key: 0 for key, _ in _AGEING_BUCKETS}
        for invoice in outstanding_invoices:
            days_overdue = (today - (invoice.due_date or invoice.invoice_date).date()).days
            key = _ageing_bucket_key(days_overdue)
            totals[key] += Decimal(str(payment_summaries[invoice.id].remaining_amount or 0))
            counts[key] += 1
        return DuesAgeingOut(
            as_of_date=today,
            buckets=[
                {
                    "key": key,
                    "label": label,
                    "invoice_count": counts[key],
                    "total_remaining": float(totals[key]),
                }
                for key, label in _AGEING_BUCKETS
            ],
            total_invoice_count=len(outstanding_invoices),
            total_remaining=float(sum(totals.values(), Decimal("0"))),
        )
    except Exception:
        logger.exception("Error building dues ageing summary")
        raise HTTPException(status_code=500, detail="Failed to load dues ageing summary")


_InvoiceDueSort = Literal["default", "amount-desc", "due-date-asc", "customer-asc"]


def _sort_due_invoices(invoices: list[Invoice], payment_summaries, sort: _InvoiceDueSort) -> list[Invoice]:
    """Order the complete dues list before pagination."""
    if sort == "default":
        return invoices
    if sort == "amount-desc":
        return sorted(invoices, key=lambda invoice: (-payment_summaries[invoice.id].remaining_amount, invoice.id))
    if sort == "due-date-asc":
        def due_date_key(invoice):
            effective_due_date = invoice.due_date or invoice.invoice_date
            return (effective_due_date is None, effective_due_date, invoice.id)

        return sorted(invoices, key=due_date_key)

    def customer_key(invoice):
        name = (invoice.ledger_name or "").strip().casefold()
        return (not name, name, invoice.id)

    return sorted(invoices, key=customer_key)


@router.get("/dues", response_model=PaginatedInvoiceOut)
def list_due_invoices(
    page: int = Query(1, ge=1, le=MAX_PAGE),
    page_size: int = Query(20, ge=1, le=500),
    search: str = Query(""),
    ledger_id: int | None = Query(None),
    due_date_from: date | None = Query(None),
    due_date_to: date | None = Query(None),
    sort: _InvoiceDueSort = Query("default"),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    try:
        outstanding_invoices, payment_summaries, open_amounts = _outstanding_due_invoices(
            db,
            active_company.id,
            search=search,
            ledger_id=ledger_id,
            due_date_from=due_date_from,
            due_date_to=due_date_to,
        )

        outstanding_invoices = _sort_due_invoices(outstanding_invoices, payment_summaries, sort)
        total = len(outstanding_invoices)
        page_start = (page - 1) * page_size
        page_end = page_start + page_size
        paged_invoices = outstanding_invoices[page_start:page_end]
        _enrich_items_with_product_names(paged_invoices, db, active_company.id)
        _enrich_items_with_serials(paged_invoices, db)
        items = [_to_invoice_out(invoice, payment_summary=payment_summaries.get(invoice.id)) for invoice in paged_invoices]

        today = india_today()
        for item in items:
            # The Dues page, its overdue badge and the reminder read these two
            # fields, so an invoice with no due date shows as due on its invoice date.
            if item.due_date is None:
                item.due_date = item.invoice_date
                item.due_in_days = (item.invoice_date.date() - today).days
            receivable, payable = open_amounts.get(item.ledger_id, (0.0, 0.0))
            item.ledger_payable_amount = payable
            item.ledger_net_receivable = round(receivable - payable, 2)

        total_listed = sum((Decimal(str(invoice.total_amount or 0)) for invoice in outstanding_invoices), Decimal("0"))
        visible_page_total = sum((Decimal(str(item.total_amount or 0)) for item in items), Decimal("0"))

        return PaginatedInvoiceOut(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=(total + page_size - 1) // page_size if total > 0 else 1,
            summary=PaginatedInvoiceOut.SummaryMeta(
                total_listed=float(total_listed),
                credit_total=0.0,
                debit_total=float(total_listed),
                cancelled_total=0.0,
                active_total=float(total_listed),
                others_total=0.0,
                visible_page_total=float(visible_page_total),
                visible_page_count=len(items),
                filtered_count=total,
                include_cancelled=False,
                financial_year_id=None,
            ),
        )
    except Exception:
        logger.exception("Error listing due invoices")
        raise HTTPException(status_code=500, detail="Failed to list due invoices")


@router.get("/due-to-repeat", response_model=DueToRepeatOut)
def list_bills_due_to_repeat(
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Every bill in the active company whose monthly repeat is due, oldest due first (#1225).

    Not filtered by search or financial year: a due bill shows whatever the feed shows.
    """
    today = invoice_repeat.india_today()
    invoices = (
        db.query(Invoice)
        .filter(
            Invoice.company_id == active_company.id,
            Invoice.status == "active",
            Invoice.repeat_next_date.isnot(None),
            Invoice.repeat_next_date <= today,
        )
        .order_by(Invoice.repeat_next_date.asc(), Invoice.id.asc())
        .all()
    )
    return DueToRepeatOut(
        as_of_date=today,
        items=[InvoiceRepeatOut.model_validate(invoice) for invoice in invoices],
    )


def _change_repeat(db: Session, invoice_id: int, company_id: int, change) -> InvoiceRepeatOut:
    try:
        invoice = invoice_repeat.lock_repeating_invoice(db, invoice_id, company_id)
        change(invoice)
        db.commit()
        db.refresh(invoice)
        return InvoiceRepeatOut.model_validate(invoice)
    except HTTPException:
        db.rollback()
        raise
    except Exception:
        logger.exception("Error changing an invoice's repeat")
        db.rollback()
        raise HTTPException(status_code=500, detail="Failed to update the repeat")


@router.post("/{invoice_id}/repeat/skip", response_model=InvoiceRepeatOut)
def skip_repeat(
    invoice_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Skip the due month: the next date moves one month on (#1225). No bill is made."""
    return _change_repeat(db, invoice_id, active_company.id, invoice_repeat.skip_month)


@router.post("/{invoice_id}/repeat/stop", response_model=InvoiceRepeatOut)
def stop_repeat(
    invoice_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """End the series. Bills already made stay as they are (#1225)."""
    return _change_repeat(db, invoice_id, active_company.id, invoice_repeat.clear_repeat)


@router.get("/{invoice_id}", response_model=InvoiceOut)
def get_invoice(
    invoice_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    invoice = (
        db.query(Invoice)
        .options(joinedload(Invoice.ledger), joinedload(Invoice.items))
        .filter(Invoice.id == invoice_id, Invoice.company_id == active_company.id)
        .first()
    )
    if not invoice:
        raise HTTPException(status_code=404, detail=f"Invoice {invoice_id} not found")
    _enrich_items_with_product_names([invoice], db, active_company.id)
    _enrich_items_with_serials([invoice], db)
    summary = build_invoice_payment_summaries(db, [invoice]).get(invoice.id)
    return _to_invoice_out(invoice, payment_summary=summary)


@router.put("/{invoice_id}", response_model=InvoiceOut)
def update_invoice(
    invoice_id: int,
    payload: InvoiceCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    invoice = (
        db.query(Invoice)
        .options(joinedload(Invoice.items))
        .filter(Invoice.id == invoice_id, Invoice.company_id == active_company.id)
        .first()
    )
    if not invoice:
        raise HTTPException(status_code=404, detail=f"Invoice {invoice_id} not found")

    if invoice.status == "cancelled":
        raise HTTPException(
            status_code=400,
            detail="Cancelled invoices cannot be edited. Restore the invoice first.",
        )

    if invoice.source_quotation_id is not None and payload.voucher_type != invoice.voucher_type:
        raise HTTPException(
            status_code=400,
            detail="Cannot change the voucher type of an invoice created from a quotation",
        )

    # The number comes from the series of the voucher type the invoice was
    # created with and is kept on edit, so switching between Sales and
    # Purchase would leave a sales invoice with a purchase number and a gap
    # in the other series.
    if payload.voucher_type != invoice.voucher_type:
        raise HTTPException(
            status_code=400,
            detail=(
                "An invoice can't change between Sales and Purchase. "
                "Cancel it and create a new one."
            ),
        )

    try:
        # Invoice before stock, the order cancel and restore use, so an edit and a
        # cancel of one invoice wait for each other instead of deadlocking. The status
        # is checked again because a cancel may have committed while this waited.
        invoice = lock_invoice(db, invoice_id, active_company.id)
        if invoice is None:
            raise HTTPException(status_code=404, detail=f"Invoice {invoice_id} not found")
        if invoice.status == "cancelled":
            raise HTTPException(
                status_code=400,
                detail="Cancelled invoices cannot be edited. Restore the invoice first.",
            )

        # The items are deleted and recreated below. An active note credits
        # them, so the edit is refused; a cancelled note only lets go of them
        # (detach_cancelled_credit_notes, just before they are deleted).
        if invoice_has_credit_notes(db, invoice.id):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Cannot edit an invoice that has credit notes against it "
                    "— cancel them first"
                ),
            )

        # A receipt or payment settles against this invoice's current ledger.
        # Moving the invoice to a different party would leave the allocation
        # pointing at the wrong customer/supplier with nothing to notice —
        # the same state validate_payment_allocations already refuses from
        # the payment side (#786).
        if payload.ledger_id != invoice.ledger_id and invoice_has_active_payment_allocations(
            db, invoice.id
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "This invoice has receipts allocated to it. Remove them from "
                    "the receipt first."
                    if invoice.voucher_type == "sales"
                    else (
                        "This invoice has payments allocated to it. Remove them "
                        "from the payment first."
                    )
                ),
            )

        active_fy = get_active_fy(db, company_id=active_company.id)

        # Turn the monthly repeat on or off, or change its day or stop date (#1225).
        # Before any stock moves, so a refused repeat leaves nothing to undo.
        invoice_repeat.apply_repeat_on_update(db, invoice, payload, active_company.id)

        # The invoice's financial year and number series are fixed at
        # creation and are not regenerated on edit, so a date change that
        # would move the invoice into a different financial year is blocked
        # instead of leaving it filed under the old year. So is a date that
        # no financial year covers (#1132).
        current_day = invoice.invoice_date.date() if invoice.invoice_date else None
        if (
            payload.invoice_date is not None
            and payload.invoice_date != current_day
            and invoice.financial_year_id is not None
        ):
            date_fy = get_fy_for_date(db, payload.invoice_date, company_id=active_company.id)
            if date_fy is None:
                require_financial_year_for_date(db, payload.invoice_date, company_id=active_company.id)
            elif date_fy.id != invoice.financial_year_id:
                current_fy = (
                    db.query(FinancialYear)
                    .filter(FinancialYear.id == invoice.financial_year_id)
                    .first()
                )
                current_label = current_fy.label if current_fy else f"id {invoice.financial_year_id}"
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"This date is in {date_fy.label}, but the invoice belongs to "
                        f"{current_label}. Cancel it and create a new invoice in "
                        f"{date_fy.label} instead."
                    ),
                )

        processor = InvoiceProcessor(db)
        previous_gst_lines = (
            processor.legacy_gst_lines(invoice.items) if invoice.voucher_type == "sales" else None
        )
        # Lines billed before "Track serials" was switched on carry none, and
        # keep carrying none (#1068). Read now: the old lines go below.
        unserialed = processor.serials.unserialed_products(invoice)
        # Validate before either delta touches stock. apply_payload validates
        # again later, but by then the inventory delta has already run and a
        # serial-tracked line would report the stock shortfall that follows
        # from a missing IMEI rather than the missing IMEI itself. Reads only,
        # so running it twice costs nothing.
        processor.validate_items(
            payload.items,
            active_company.id,
            payload.voucher_type,
            apply_inventory_changes=False,
            invoice_id=invoice.id,
            unserialed=unserialed,
        )
        if payload.voucher_type == "sales":
            processor.validate_gst_rates(
                processor.resolve_items(payload.items, active_company.id), active_company,
                previous_lines=previous_gst_lines,
            )
        processor.apply_serial_delta_for_update(
            invoice,
            payload,
            company_id=active_company.id,
        )
        stock_policy = processor.apply_inventory_delta_for_update(
            invoice,
            payload,
            company_id=active_company.id,
        )

        detach_cancelled_credit_notes(db, invoice.id)
        for item in list(invoice.items):
            db.delete(item)
        db.flush()

        processor.apply_payload(
            invoice,
            payload,
            active_company,
            regenerate_number=False,
            apply_inventory_changes=False,
            stock_policy=stock_policy,
            previous_gst_lines=previous_gst_lines,
            unserialed=unserialed,
        )
        db.commit()
        db.refresh(invoice)

        warnings: list[str] = []
        if active_fy and payload.invoice_date:
            inv_date = payload.invoice_date
            if not (active_fy.start_date <= inv_date <= active_fy.end_date):
                warnings.append("invoice_date_outside_fy")

        summary = build_invoice_payment_summaries(db, [invoice]).get(invoice.id)
        _enrich_items_with_product_names([invoice], db, active_company.id)
        _enrich_items_with_serials([invoice], db)
        result = _to_invoice_out(invoice, payment_summary=summary)
        result.warnings = warnings + processor.purchase_gst_warnings(invoice, active_company)
    except HTTPException:
        db.rollback()
        raise
    except Exception:
        logger.exception("Error updating invoice")
        db.rollback()
        raise HTTPException(status_code=500, detail="Failed to update invoice")

    track(
        "invoice_updated",
        distinct_id_for(current_user),
        {
            "invoice_id": invoice.id,
            "voucher_type": invoice.voucher_type,
            "line_item_count": len(payload.items),
            "total_amount": float(invoice.total_amount or 0),
            "tax_inclusive": payload.tax_inclusive,
        },
    )
    return result







def _build_invoice_pdf(invoice: Invoice, products: list[Product], invoice_bank_accounts: list[CompanyAccount], active_company: CompanyProfile | None = None, serials: dict[int, list[str]] | None = None, pay_qr_html: str = "", settlement: dict[str, float] | None = None, paper: Paper = "a4", qr_uri: str = "") -> BytesIO:
    """One copy of an invoice as a PDF. ``qr_uri`` is the pay QR for the thermal layout."""
    if is_thermal(paper):
        doc = thermal_invoice_doc(
            invoice,
            products,
            bank_accounts=invoice_bank_accounts,
            copy_label="" if invoice.voucher_type == "purchase" else _copy_label(1),
            serials=serials,
            qr_uri=qr_uri,
            settlement=settlement,
        )
        return BytesIO(render_pdf(build_thermal_copies([doc], paper), paper))
    show_sku = active_company.show_sku_on_pdf if active_company else True
    html = _build_invoice_html(invoice, products, invoice_bank_accounts, copy_label=_copy_label(1), show_sku=show_sku, serials=serials, pay_qr_html=pay_qr_html, settlement=settlement, paper=paper, design=design_for(active_company))
    return BytesIO(render_pdf(html, paper))


def _build_multi_copy_invoice_pdf(invoice: Invoice, products: list[Product], invoice_bank_accounts: list[CompanyAccount], copies: int, active_company: CompanyProfile | None = None, serials: dict[int, list[str]] | None = None, pay_qr_html: str = "", settlement: dict[str, float] | None = None) -> BytesIO:
    show_sku = active_company.show_sku_on_pdf if active_company else True
    html = _build_multi_copy_invoice_html(invoice, products, invoice_bank_accounts, copies, show_sku=show_sku, serials=serials, pay_qr_html=pay_qr_html, settlement=settlement, design=design_for(active_company))
    return BytesIO(render_pdf(html))


@router.get("/{invoice_id}/pdf")
def download_invoice_pdf(
    invoice_id: int,
    request: Request,
    copies: int = Query(default=1, ge=1, le=10),
    paper: Paper | None = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    # The rendering itself lives in src/services/share_documents so that the
    # owner's copy and the copy a customer downloads from a public share link are
    # byte-for-byte the same document. Do not inline it back here.
    invoice = get_shared_invoice(db, active_company.id, invoice_id)
    if not invoice:
        raise HTTPException(status_code=404, detail=f"Invoice {invoice_id} not found")

    # Returns None -- and prints no QR -- unless the company has opted in. When it
    # has, this mints the invoice's share link if it does not already have one, so
    # `request` is needed for the origin the printed URL will carry.
    share_url = None
    if invoice.status == "active":
        share_url = document_share_url(
            db, request, active_company, RESOURCE_INVOICE, invoice_id, user_id=current_user.id
        )

    pdf_buffer = render_invoice_pdf(
        db,
        active_company.id,
        invoice_id,
        copies=copies,
        share_url=share_url,
        paper=resolve_paper(paper, active_company),
    )
    filename = f"invoice_{invoice.invoice_number or invoice.id}.pdf"

    # The preview pane fetches this endpoint too, so this counts renders rather
    # than saves -- the browser event it replaces fired only on the Download
    # button. Read it as "how often is this invoice put on paper", not as a
    # download count.
    track(
        "invoice_pdf_downloaded",
        distinct_id_for(current_user),
        {
            "invoice_id": invoice.id,
            "voucher_type": invoice.voucher_type,
            "copies": copies,
        },
    )

    return StreamingResponse(
        pdf_buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.delete("/{invoice_id}", response_model=InvoiceOut)
def cancel_invoice(
    invoice_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    invoice = (
        db.query(Invoice)
        .options(joinedload(Invoice.items))
        .filter(Invoice.id == invoice_id, Invoice.company_id == active_company.id)
        .first()
    )
    if not invoice:
        raise HTTPException(status_code=404, detail=f"Invoice {invoice_id} not found")

    try:
        invoice = cancel_invoice_record(db, invoice)
        db.commit()
        db.refresh(invoice)
    except HTTPException:
        db.rollback()
        raise
    except Exception:
        logger.exception("Error cancelling invoice")
        db.rollback()
        raise HTTPException(status_code=500, detail="Failed to cancel invoice")

    track(
        "invoice_cancelled",
        distinct_id_for(current_user),
        {
            "invoice_id": invoice.id,
            "voucher_type": invoice.voucher_type,
            "total_amount": float(invoice.total_amount or 0),
        },
    )
    return invoice


@router.post("/{invoice_id}/restore", response_model=InvoiceOut)
def restore_invoice(
    invoice_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    invoice = (
        db.query(Invoice)
        .options(joinedload(Invoice.items))
        .filter(Invoice.id == invoice_id, Invoice.company_id == active_company.id)
        .first()
    )
    if not invoice:
        raise HTTPException(status_code=404, detail=f"Invoice {invoice_id} not found")

    try:
        source_challan = lock_source_challan(db, invoice)
        invoice, source_quotation = lock_invoice_for_status_change(db, invoice)
        if invoice.status != "cancelled":
            raise HTTPException(status_code=400, detail="Invoice is not cancelled")
        # Deleting a ledger cancels its invoices (#1050); one brought back would be
        # live on a ledger that no longer shows anywhere.
        if invoice.ledger is not None and invoice.ledger.deleted_at is not None:
            raise HTTPException(
                status_code=400,
                detail="This invoice's ledger was deleted, so the invoice cannot be restored",
            )
        require_restorable(db, source_quotation, invoice)
        require_challan_restorable(db, source_challan, invoice)
        processor = InvoiceProcessor(db)
        serial_units = processor.restore_serials(invoice, company_id=active_company.id)
        # Release the challan's hold before the invoice takes its own goods out.
        close_challan_after_invoice_restored(db, source_challan, invoice)
        processor.restore_inventory(
            invoice, company_id=active_company.id, serial_units=serial_units
        )
        invoice.status = "active"
        invoice.cancelled_at = None
        close_after_invoice_restored(source_quotation)
        db.commit()
        db.refresh(invoice)
        return invoice
    except HTTPException:
        db.rollback()
        raise
    except Exception:
        logger.exception("Error restoring invoice")
        db.rollback()
        raise HTTPException(status_code=500, detail="Failed to restore invoice")


@router.post("/{invoice_id}/duplicate")
def duplicate_invoice(
    invoice_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Create an active invoice dated today, with normal stock checks and movement.

    Copies line pricing, discounts, notes and shipping details; refreshes the
    ledger/company snapshots and assigns a new number and the calling user.
    Serial-tracked invoices must be copied from the UI to select new serials.
    The copy takes the bill discount before GST (#1154), so an old flat discount
    above the subtotal comes down to it, and ``notes`` says so.
    """
    original = (
        db.query(Invoice)
        .options(joinedload(Invoice.items))
        .filter(Invoice.id == invoice_id, Invoice.company_id == active_company.id)
        .first()
    )
    if not original:
        raise HTTPException(status_code=404, detail=f"Invoice {invoice_id} not found")

    serial_product = (
        db.query(Product.id)
        .filter(
            Product.company_id == active_company.id,
            Product.id.in_([item.product_id for item in original.items]),
            Product.track_serials.is_(True),
        )
        .first()
    )
    if serial_product:
        raise HTTPException(
            status_code=400,
            detail="Copy this invoice from the UI and pick serials for serial-tracked products",
        )

    discount_value = copied_discount_value(original)
    notes = []
    if discount_value is not None and discount_value < float(original.discount_value):
        notes.append(copied_discount_note(
            float(original.discount_value), discount_value, active_company.currency_code,
        ))

    try:
        active_fy = get_active_fy(db, company_id=active_company.id)
        payload = InvoiceCreate(
            ledger_id=original.ledger_id,
            voucher_type=original.voucher_type,
            invoice_date=india_today(),
            place_of_supply=original.place_of_supply,
            supplier_invoice_number=original.supplier_invoice_number,
            reference_notes=original.reference_notes,
            tax_inclusive=original.tax_inclusive,
            apply_round_off=original.apply_round_off,
            discount_type=original.discount_type,
            discount_value=discount_value,
            **copied_tcs_fields(db, original, india_today(), active_company),
            items=[
                InvoiceItemCreate(
                    product_id=item.product_id,
                    quantity=item.quantity,
                    unit_price=item.unit_price,
                    gst_rate=item.gst_rate,
                    hsn_sac=item.hsn_sac,
                    description=item.description,
                    discount_type=item.discount_type,
                    discount_value=item.discount_value,
                )
                for item in original.items
            ],
        )
        new_invoice, warnings = create_invoice_record(
            db,
            payload,
            created_by=current_user.id,
            company=active_company,
            active_fy=active_fy,
        )
        # Keep the original shipping snapshot without saving another copy of
        # the same address in the ledger's address book.
        new_invoice.shipping_address = original.shipping_address
        new_invoice.shipping_address_label = original.shipping_address_label

        db.commit()
        db.refresh(new_invoice)

        result = {"id": new_invoice.id, "invoice_number": new_invoice.invoice_number, "notes": notes}
    except ValidationError:
        db.rollback()
        raise HTTPException(
            status_code=400,
            detail="This invoice has details that no longer pass validation. Copy it from the UI and correct them.",
        )
    except HTTPException:
        db.rollback()
        raise
    except Exception:
        logger.exception("Error duplicating invoice")
        db.rollback()
        raise HTTPException(status_code=500, detail="Failed to duplicate invoice")

    track_invoice_created(current_user, new_invoice, payload, warnings, source="duplicate")
    return result
