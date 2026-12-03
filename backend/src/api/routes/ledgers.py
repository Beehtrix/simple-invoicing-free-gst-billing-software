import calendar
import csv
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from io import BytesIO, StringIO

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import and_, case, func, not_, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

from src.services.pdf_paper import ReportPaper, page_css, render_pdf, resolve_paper

from src.api.deps import get_active_company, get_current_user, require_company_role
from src.api.pagination import MAX_PAGE
from src.api.search import contains_pattern
from src.core.analytics import distinct_id_for, track
from src.db.session import get_db
from src.models.buyer import Buyer as Ledger
from src.models.company import CompanyProfile
from src.models.credit_note import CreditNote, CreditNoteItem
from src.models.invoice import Invoice
from src.models.invoice import InvoiceItem
from src.models.ledger_address import LedgerAddress
from src.models.payment import Payment, PaymentInvoiceAllocation
from src.models.product import Product
from src.models.quotation import Quotation
from src.models.delivery_challan import DeliveryChallan
from src.models.user import User, UserRole
from src.schemas.invoice import OutstandingInvoiceOut
from src.schemas.ledger import LedgerDeletePreviewOut, LedgerDeleteWithEntriesOut, LedgerEntryCountsOut
from src.schemas.ledger import DayBookEntry, DayBookOut, Gstr1B2BInvoice, Gstr1CategorySummary, Gstr1DocSummary, Gstr1HsnSummaryItem, Gstr1JsonExport, Gstr1Summary, Gstr1ValidationError, Gstr1ValidationResult, LedgerCreate, LedgerOut, LedgerStatementEntry, LedgerStatementInvoiceAllocation, LedgerStatementOut, PaginatedLedgerOut, TaxLedgerEntry, TaxLedgerOut, TaxLedgerTotals, TaxLiability, TaxLiabilityBucket
from src.schemas.ledger_address import LedgerAddressCreate, LedgerAddressOut, LedgerAddressUpdate
from src.services.credit_note_reporting import get_credit_note_ledger_summary
from src.services.ledger_deletion import delete_ledger_with_entries, ledger_has_documents, preview_ledger_deletion
from src.services.credit_note_deadline import section34_warning
from src.services.financial_year import get_active_fy
from src.services.gst_returns.setoff import compute_setoff
from src.services.gst_returns.classification import gstin_problem
from src.services.invoice_payments import auto_allocate_outstanding_invoices, build_invoice_payment_summaries, get_outstanding_invoices_for_ledger
# _build_statement_html is re-exported for src.api.routes.email, which imports it
# from here; the statement PDF itself is now rendered by src.services.share_documents.
from src.services.pdf_templates import _build_day_book_html, _build_statement_html  # noqa: F401
from src.services.pdf_templates.builders import _e
from src.services.share_documents import get_ledger as get_shared_ledger, render_statement_pdf
from src.services.gst_tax_service import b2cl_limit, gstr1_section, india_now, invoice_filing_pos, is_b2cl_invoice, is_interstate_pos, needs_place_of_supply
from src.services.uqc import hsn_uqc
from src.core.validation import GSTIN_REGEX, GSTR1_DOCUMENT_NUMBER_RULE, HSN_SAC_REGEX, is_gst_rate_slab, is_gstr1_document_number, is_known_hsn_sac
from src.services.company_access import company_scope, legacy_default_company

logger = logging.getLogger(__name__)

router = APIRouter()


@dataclass
class LedgerStatementData:
    opening_balance: float
    period_debit: float
    period_credit: float
    closing_balance: float
    entries: list[LedgerStatementEntry]


@dataclass
class DayBookData:
  total_debit: float
  total_credit: float
  entries: list[DayBookEntry]


def _make_aware(dt: datetime) -> datetime:
    """Ensure a datetime is timezone-aware (UTC) for consistent sorting."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _entry_order(entry) -> tuple:
    """Sort key for a report's entries: by day, with a day's credit notes last."""
    # A note is dated at midnight, so its time would put it ahead of the invoice
    # it reverses whenever both fall on one day.
    moment = _make_aware(entry.date)
    return moment.date(), entry.entry_type == "credit_note", moment


def _active_invoices_query(db: Session, company_id: int | None = None):
  query = db.query(Invoice).filter(Invoice.status == "active")
  if company_id is not None:
    query = query.filter(company_scope(Invoice.company_id, company_id))
  return query


def _active_payments_query(db: Session, company_id: int | None = None):
  query = db.query(Payment).filter(Payment.status == "active")
  if company_id is not None:
    query = query.filter(company_scope(Payment.company_id, company_id))
  return query


def _get_opening_balance_payment(db: Session, ledger_id: int, company_id: int | None = None) -> Payment | None:
  query = (
    db.query(Payment)
    .filter(
      Payment.ledger_id == ledger_id,
      Payment.voucher_type == "opening_balance",
      Payment.status == "active",
    )
  )
  if company_id is not None:
    query = query.filter(company_scope(Payment.company_id, company_id))
  return query.first()


def _serialize_ledger(db: Session, ledger: Ledger, company_id: int | None = None) -> LedgerOut:
  opening_balance_payment = _get_opening_balance_payment(db, ledger.id, company_id=company_id)
  return LedgerOut(
    id=ledger.id,
    name=ledger.name,
    address=ledger.address,
    gst=ledger.gst,
    pan=ledger.pan,
    party_type=ledger.party_type,
    tcs_declaration_received=bool(ledger.tcs_declaration_received),
    opening_balance=float(opening_balance_payment.amount) if opening_balance_payment else None,
    phone_number=ledger.phone_number,
    email=ledger.email,
    website=ledger.website,
    bank_name=ledger.bank_name,
    branch_name=ledger.branch_name,
    account_name=ledger.account_name,
    account_number=ledger.account_number,
    ifsc_code=ledger.ifsc_code,
  )


def _default_opening_balance_date(db: Session, company_id: int | None = None) -> tuple[datetime, int | None]:
  active_fy = get_active_fy(db, company_id=company_id)
  if active_fy is not None:
    return datetime.combine(active_fy.start_date, time.min), active_fy.id
  return india_now(), None


def _sync_opening_balance(
  db: Session,
  ledger_id: int,
  opening_balance: float | None,
  current_user_id: int,
  company_id: int | None = None,
) -> None:
  existing = _get_opening_balance_payment(db, ledger_id, company_id=company_id)
  normalized = None if opening_balance is None or opening_balance == 0 else float(opening_balance)

  if normalized is None:
    if existing is not None:
      db.delete(existing)
    return

  if existing is not None:
    existing.amount = normalized
    return

  opening_date, fy_id = _default_opening_balance_date(db, company_id=company_id)
  db.add(Payment(
    ledger_id=ledger_id,
    company_id=company_id,
    voucher_type="opening_balance",
    amount=normalized,
    date=opening_date,
    payment_number=None,
    financial_year_id=fy_id,
    created_by=current_user_id,
    status="active",
  ))


def _format_voucher_label(voucher_type: str) -> str:
  return voucher_type.replace("_", " ").title()


def _payment_debit_credit(payment: Payment) -> tuple[float, float]:
  amount = float(payment.amount)
  if payment.voucher_type == "payment":
    return amount, 0.0
  if payment.voucher_type == "receipt":
    return 0.0, amount
  if payment.voucher_type == "opening_balance":
    if amount > 0:
      return amount, 0.0
    return 0.0, abs(amount)
  return 0.0, 0.0


def _tds_totals_by_ledger(
  db: Session,
  ledger_ids: list[int],
  company_id: int | None = None,
  before: datetime | None = None,
):
  """(ledger_id, TDS on payments, TDS on receipts) on active vouchers."""
  query = (
    _active_payments_query(db, company_id=company_id)
    .join(PaymentInvoiceAllocation, PaymentInvoiceAllocation.payment_id == Payment.id)
    .with_entities(
      Payment.ledger_id,
      func.coalesce(func.sum(case((Payment.voucher_type == "payment", PaymentInvoiceAllocation.tds_amount), else_=0)), 0),
      func.coalesce(func.sum(case((Payment.voucher_type == "receipt", PaymentInvoiceAllocation.tds_amount), else_=0)), 0),
    )
    .filter(Payment.ledger_id.in_(ledger_ids))
    .filter(PaymentInvoiceAllocation.tds_amount > 0)
  )
  if before is not None:
    query = query.filter(Payment.date < before)
  return query.group_by(Payment.ledger_id).all()


def _tds_statement_entry(payment: Payment, allocation: PaymentInvoiceAllocation) -> LedgerStatementEntry:
  """The ledger line for TDS kept back on one invoice of a receipt or payment."""
  tds_amount = float(allocation.tds_amount or 0)
  section = f", s.{allocation.tds_section_ref}" if allocation.tds_section_ref else ""
  invoice_number = allocation.invoice.invoice_number if allocation.invoice else None
  against = f" on {invoice_number}" if invoice_number else ""
  return LedgerStatementEntry(
    entry_id=payment.id,
    entry_type="tds",
    date=payment.date,
    voucher_type="TDS",
    reference_number=payment.payment_number,
    particulars=f"TDS deducted{section}{against}",
    # A receipt's TDS credits the customer; a payment's TDS debits the supplier.
    debit=tds_amount if payment.voucher_type == "payment" else 0.0,
    credit=tds_amount if payment.voucher_type == "receipt" else 0.0,
  )


def _ledger_balances(
  db: Session,
  ledger_ids: list[int],
  company_id: int | None = None,
) -> dict[int, float]:
  """Closing balance (debit - credit) per ledger, to date.

  Mirrors the debit/credit sides of `_build_ledger_statement_data` but as three
  grouped aggregates instead of a per-ledger statement build, so a page of
  ledgers costs a constant number of queries.
  """
  if not ledger_ids:
    return {}

  balances: dict[int, float] = {ledger_id: 0.0 for ledger_id in ledger_ids}

  invoice_rows = (
    _active_invoices_query(db, company_id=company_id)
    .with_entities(
      Invoice.ledger_id,
      func.coalesce(func.sum(case((Invoice.voucher_type == "sales", Invoice.total_amount), else_=0)), 0),
      func.coalesce(func.sum(case((Invoice.voucher_type == "purchase", Invoice.total_amount), else_=0)), 0),
    )
    .filter(Invoice.ledger_id.in_(ledger_ids))
    .group_by(Invoice.ledger_id)
    .all()
  )
  for ledger_id, sales_total, purchase_total in invoice_rows:
    balances[ledger_id] = balances.get(ledger_id, 0.0) + float(sales_total) - float(purchase_total)

  payment_rows = (
    _active_payments_query(db, company_id=company_id)
    .with_entities(
      Payment.ledger_id,
      func.coalesce(func.sum(case((Payment.voucher_type == "payment", Payment.amount), else_=0)), 0),
      func.coalesce(func.sum(case((Payment.voucher_type == "receipt", Payment.amount), else_=0)), 0),
      func.coalesce(func.sum(case((Payment.voucher_type == "opening_balance", Payment.amount), else_=0)), 0),
    )
    .filter(Payment.ledger_id.in_(ledger_ids))
    .group_by(Payment.ledger_id)
    .all()
  )
  for ledger_id, payment_total, receipt_total, opening_total in payment_rows:
    # An opening balance is signed: positive is a debit, negative a credit, so
    # the plain sum already lands on the right side of the balance.
    balances[ledger_id] = balances.get(ledger_id, 0.0) + float(payment_total) - float(receipt_total) + float(opening_total)

  # TDS kept back on receipts credits the customer like cash; TDS we kept back
  # on payments debits the supplier (#768, #770). It is not cash, so it lives on
  # the allocations, not in Payment.amount.
  for ledger_id, payment_tds, receipt_tds in _tds_totals_by_ledger(db, ledger_ids, company_id=company_id):
    balances[ledger_id] = balances.get(ledger_id, 0.0) + float(payment_tds) - float(receipt_tds)

  # A sales note's TCS share (#769) sits outside line_total but reverses TCS the
  # invoice charged, so it credits the customer too; purchase notes carry none.
  credit_note_amount = CreditNoteItem.line_total + func.coalesce(CreditNoteItem.tcs_amount, 0)
  credit_note_rows = (
    db.query(
      CreditNote.ledger_id,
      func.coalesce(func.sum(case((Invoice.voucher_type == "purchase", credit_note_amount), else_=0)), 0),
      func.coalesce(func.sum(case((Invoice.voucher_type != "purchase", credit_note_amount), else_=0)), 0),
    )
    .join(CreditNoteItem, CreditNoteItem.credit_note_id == CreditNote.id)
    .join(Invoice, Invoice.id == CreditNoteItem.invoice_id)
    .filter(CreditNote.status == "active")
    .filter(CreditNote.ledger_id.in_(ledger_ids))
  )
  if company_id is not None:
    credit_note_rows = credit_note_rows.filter(
      company_scope(CreditNote.company_id, company_id)
    )
  for ledger_id, purchase_credit_total, sales_credit_total in credit_note_rows.group_by(CreditNote.ledger_id).all():
    balances[ledger_id] = balances.get(ledger_id, 0.0) + float(purchase_credit_total) - float(sales_credit_total)

  return balances


def _build_day_book_data(
    db: Session,
    from_date: date,
    to_date: date,
    company_id: int | None = None,
  ) -> DayBookData:
    period_start = datetime.combine(from_date, time.min)
    period_end = datetime.combine(to_date, time.max)

    invoices = (
      _active_invoices_query(db, company_id=company_id)
      .filter(Invoice.invoice_date >= period_start)
      .filter(Invoice.invoice_date <= period_end)
      .order_by(Invoice.invoice_date.asc(), Invoice.id.asc())
      .all()
    )

    payments = (
      _active_payments_query(db, company_id=company_id)
      .options(joinedload(Payment.account))
      .filter(Payment.date >= period_start)
      .filter(Payment.date <= period_end)
      .order_by(Payment.date.asc(), Payment.id.asc())
      .all()
    )

    credit_note_summary = get_credit_note_ledger_summary(
      db,
      company_id=company_id,
      created_from=period_start,
      created_to=period_end,
    )

    ledgers_by_id: dict[int, Ledger] = {}
    ledger_ids = {payment.ledger_id for payment in payments if payment.ledger_id is not None}
    if ledger_ids:
      ledger_query = db.query(Ledger).filter(Ledger.id.in_(ledger_ids))
      if company_id is not None:
        ledger_query = ledger_query.filter(company_scope(Ledger.company_id, company_id))
      ledgers_by_id = {ledger.id: ledger for ledger in ledger_query.all()}

    entries: list[DayBookEntry] = []
    for invoice in invoices:
      entries.append(DayBookEntry(
        entry_id=invoice.id,
        entry_type="invoice",
        date=invoice.invoice_date,
        voucher_type=invoice.voucher_type.title(),
        reference_number=invoice.invoice_number,
        ledger_name=invoice.ledger_name or "Unknown ledger",
        particulars=f"{invoice.voucher_type.title()} Invoice #{invoice.id}",
        debit=float(invoice.total_amount) if invoice.voucher_type == "sales" else 0.0,
        credit=float(invoice.total_amount) if invoice.voucher_type == "purchase" else 0.0,
      ))
    for payment in payments:
      debit, credit = _payment_debit_credit(payment)
      if payment.ledger_id is None:
        ledger_name = "Account entry"
      else:
        payment_ledger = ledgers_by_id.get(payment.ledger_id)
        ledger_name = payment_ledger.name if payment_ledger else "Unknown ledger"
      entries.append(DayBookEntry(
        entry_id=payment.id,
        entry_type="payment",
        date=payment.date,
        voucher_type=_format_voucher_label(payment.voucher_type),
        reference_number=payment.payment_number,
        ledger_name=ledger_name,
        particulars=f"{_format_voucher_label(payment.voucher_type)} #{payment.id}" + (f" ({payment.mode})" if payment.mode else ""),
        debit=debit,
        credit=credit,
        account_display_name=payment.account.display_name if payment.account else None,
        account_type=payment.account.account_type if payment.account else None,
      ))
    for credit_note_entry in credit_note_summary.entries:
      entries.append(DayBookEntry(
        entry_id=credit_note_entry.entry_id,
        entry_type="credit_note",
        date=credit_note_entry.date,
        voucher_type=credit_note_entry.voucher_type,
        reference_number=credit_note_entry.credit_note_number,
        ledger_name=credit_note_entry.ledger_name,
        particulars=credit_note_entry.particulars,
        debit=credit_note_entry.debit,
        credit=credit_note_entry.credit,
      ))
    entries.sort(key=_entry_order)

    return DayBookData(
      total_debit=sum(entry.debit for entry in entries),
      total_credit=sum(entry.credit for entry in entries),
      entries=entries,
    )


def _build_ledger_statement_data(
    db: Session,
    ledger: Ledger,
    from_date: date,
    to_date: date,
  company_id: int | None = None,
) -> LedgerStatementData:
    period_start = datetime.combine(from_date, time.min)
    period_end = datetime.combine(to_date, time.max)
    # The opening balance voucher sits at the start of the financial year. When a
    # statement starts that very day the voucher is the statement's opening, not
    # a period debit or credit, so it is counted with the earlier entries (#1315).
    first_day_end = period_start + timedelta(days=1)
    is_opening_on_first_day = and_(
        Payment.voucher_type == "opening_balance",
        Payment.date >= period_start,
        Payment.date < first_day_end,
    )

    opening_totals = (
        _active_invoices_query(db, company_id=company_id)
        .with_entities(
            func.coalesce(func.sum(case((Invoice.voucher_type == "sales", Invoice.total_amount), else_=0)), 0),
            func.coalesce(func.sum(case((Invoice.voucher_type == "purchase", Invoice.total_amount), else_=0)), 0),
        )
        .filter(Invoice.ledger_id == ledger.id)
        .filter(Invoice.invoice_date < period_start)
        .one()
    )

    opening_payment_totals = (
        _active_payments_query(db, company_id=company_id)
        .with_entities(
            func.coalesce(func.sum(case((Payment.voucher_type == "payment", Payment.amount), else_=0)), 0),
            func.coalesce(func.sum(case((Payment.voucher_type == "receipt", Payment.amount), else_=0)), 0),
        func.coalesce(func.sum(case((((Payment.voucher_type == "opening_balance") & (Payment.amount > 0)), Payment.amount), else_=0)), 0),
        func.coalesce(func.sum(case((((Payment.voucher_type == "opening_balance") & (Payment.amount < 0)), -Payment.amount), else_=0)), 0),
        )
        .filter(Payment.ledger_id == ledger.id)
        .filter(or_(Payment.date < period_start, is_opening_on_first_day))
        .one()
    )

    opening_credit_note_summary = get_credit_note_ledger_summary(
        db,
        ledger_id=ledger.id,
      company_id=company_id,
        created_before=period_start,
    )

    opening_tds_debit = 0.0
    opening_tds_credit = 0.0
    for _, payment_tds, receipt_tds in _tds_totals_by_ledger(db, [ledger.id], company_id=company_id, before=period_start):
        opening_tds_debit += float(payment_tds)
        opening_tds_credit += float(receipt_tds)

    period_invoices = (
        _active_invoices_query(db, company_id=company_id)
        .filter(Invoice.ledger_id == ledger.id)
        .filter(Invoice.invoice_date >= period_start)
        .filter(Invoice.invoice_date <= period_end)
        .order_by(Invoice.invoice_date.asc(), Invoice.id.asc())
        .all()
    )

    period_payments = (
        _active_payments_query(db, company_id=company_id)
      .options(
        joinedload(Payment.account),
        joinedload(Payment.invoice_allocations).joinedload(PaymentInvoiceAllocation.invoice),
      )
        .filter(Payment.ledger_id == ledger.id)
        .filter(Payment.date >= period_start)
        .filter(Payment.date <= period_end)
        .filter(not_(is_opening_on_first_day))
        .order_by(Payment.date.asc(), Payment.id.asc())
        .all()
    )

    payment_allocation_invoices_by_id: dict[int, Invoice] = {}
    for payment in period_payments:
      for allocation in payment.invoice_allocations:
        if allocation.invoice is not None:
          payment_allocation_invoices_by_id[allocation.invoice.id] = allocation.invoice

    payment_invoice_summaries = build_invoice_payment_summaries(
      db,
      list(payment_allocation_invoices_by_id.values()),
    )

    period_credit_note_summary = get_credit_note_ledger_summary(
        db,
        ledger_id=ledger.id,
      company_id=company_id,
        created_from=period_start,
        created_to=period_end,
    )

    entries: list[LedgerStatementEntry] = []
    for invoice in period_invoices:
        entries.append(LedgerStatementEntry(
            entry_id=invoice.id,
            entry_type="invoice",
            date=invoice.invoice_date,
            voucher_type=invoice.voucher_type.title(),
            reference_number=invoice.invoice_number,
            particulars=invoice.ledger_name or ledger.name,
            debit=float(invoice.total_amount) if invoice.voucher_type == "sales" else 0.0,
            credit=float(invoice.total_amount) if invoice.voucher_type == "purchase" else 0.0,
        ))
    for payment in period_payments:
        debit, credit = _payment_debit_credit(payment)
        entry_allocations = []
        for allocation in payment.invoice_allocations:
          summary = payment_invoice_summaries.get(allocation.invoice_id)
          entry_allocations.append(
            LedgerStatementInvoiceAllocation(
              invoice_id=allocation.invoice_id,
              invoice_number=allocation.invoice.invoice_number if allocation.invoice else None,
              invoice_date=allocation.invoice.invoice_date if allocation.invoice else None,
              due_date=allocation.invoice.due_date if allocation.invoice else None,
              payment_status=summary.payment_status if summary else None,
              allocated_amount=float(allocation.allocated_amount or 0),
              tds_amount=float(allocation.tds_amount or 0),
              tds_section_ref=allocation.tds_section_ref,
            )
          )
        entries.append(LedgerStatementEntry(
            entry_id=payment.id,
            entry_type="payment",
            date=payment.date,
            voucher_type=_format_voucher_label(payment.voucher_type),
            reference_number=payment.payment_number,
            particulars=f"{_format_voucher_label(payment.voucher_type)}" + (f" ({payment.mode})" if payment.mode else ""),
            debit=debit,
            credit=credit,
            account_display_name=payment.account.display_name if payment.account else None,
            account_type=payment.account.account_type if payment.account else None,
            payment_reference=payment.reference,
            notes=payment.notes,
            invoice_allocations=entry_allocations,
        ))
        for allocation in payment.invoice_allocations:
            if float(allocation.tds_amount or 0) > 0:
                entries.append(_tds_statement_entry(payment, allocation))
    for credit_note_entry in period_credit_note_summary.entries:
        entries.append(LedgerStatementEntry(
            entry_id=credit_note_entry.entry_id,
            entry_type="credit_note",
            date=credit_note_entry.date,
            voucher_type=credit_note_entry.voucher_type,
            reference_number=credit_note_entry.credit_note_number,
            particulars=credit_note_entry.particulars,
            debit=credit_note_entry.debit,
            credit=credit_note_entry.credit,
        ))
    entries.sort(key=_entry_order)

    period_debit = sum(entry.debit for entry in entries)
    period_credit = sum(entry.credit for entry in entries)
    opening_debit = float(opening_totals[0]) + float(opening_payment_totals[0]) + float(opening_payment_totals[2]) + opening_credit_note_summary.purchase_credit_total + opening_tds_debit
    opening_credit = float(opening_totals[1]) + float(opening_payment_totals[1]) + float(opening_payment_totals[3]) + opening_credit_note_summary.sales_credit_total + opening_tds_credit
    opening_balance = opening_debit - opening_credit
    closing_balance = opening_balance + period_debit - period_credit

    # These are plain float sums, so a settled account (e.g. 0.10 + 0.20 - 0.30)
    # can leave a tiny residue such as -5.55e-17 instead of 0. Rounding to 2
    # places and adding 0.0 folds that residue away and turns any resulting
    # -0.0 into 0.0, so callers (the JSON API, the PDF and the share link,
    # which picks Dr/Cr by `closing >= 0`) always see a clean zero.
    period_debit = round(period_debit, 2) + 0.0
    period_credit = round(period_credit, 2) + 0.0
    opening_balance = round(opening_balance, 2) + 0.0
    closing_balance = round(closing_balance, 2) + 0.0

    return LedgerStatementData(
        opening_balance=opening_balance,
        period_debit=period_debit,
        period_credit=period_credit,
        closing_balance=closing_balance,
        entries=entries,
    )


def _build_tax_ledger_totals(entries: list[TaxLedgerEntry]) -> TaxLedgerTotals:
    debit_taxable = sum(entry.debit_taxable for entry in entries)
    credit_taxable = sum(entry.credit_taxable for entry in entries)

    debit_cgst = sum(entry.debit_cgst for entry in entries)
    debit_sgst = sum(entry.debit_sgst for entry in entries)
    debit_igst = sum(entry.debit_igst for entry in entries)
    debit_total_tax = sum(entry.debit_total_tax for entry in entries)

    credit_cgst = sum(entry.credit_cgst for entry in entries)
    credit_sgst = sum(entry.credit_sgst for entry in entries)
    credit_igst = sum(entry.credit_igst for entry in entries)
    credit_total_tax = sum(entry.credit_total_tax for entry in entries)

    return TaxLedgerTotals(
        debit_taxable=debit_taxable,
        credit_taxable=credit_taxable,
        net_taxable=debit_taxable - credit_taxable,
        debit_cgst=debit_cgst,
        debit_sgst=debit_sgst,
        debit_igst=debit_igst,
        debit_total_tax=debit_total_tax,
        credit_cgst=credit_cgst,
        credit_sgst=credit_sgst,
        credit_igst=credit_igst,
        credit_total_tax=credit_total_tax,
        net_cgst=debit_cgst - credit_cgst,
        net_sgst=debit_sgst - credit_sgst,
        net_igst=debit_igst - credit_igst,
        net_total_tax=debit_total_tax - credit_total_tax,
        debit_gross=debit_taxable + debit_total_tax,
        credit_gross=credit_taxable + credit_total_tax,
        net_gross=(debit_taxable + debit_total_tax) - (credit_taxable + credit_total_tax),
    )



def _build_tax_liability(entries: list[TaxLedgerEntry]) -> TaxLiability:
    """What actually has to be paid, after input credit is set off.

    Output tax is what sales collected and input credit what purchases paid,
    each net of its own credit notes. A head whose net runs backwards crosses
    over: an output reversal beyond the output itself becomes credit, and an
    input reversal beyond the input becomes liability.

    Set-off follows s.49(5), 49A, 49B and r.88A and is done by
    `compute_setoff`: IGST credit pays IGST first, then CGST or SGST in
    whichever order leaves least to pay, while CGST and SGST credit pay their
    own head and then IGST — never each other. Netting the three heads together instead, which is all
    `net_total_tax` does, understates the cash due whenever CGST credit sits
    against an SGST liability: unusable there, but it looks like it nets off.
    """
    heads = ("cgst", "sgst", "igst")
    output = dict.fromkeys(heads, 0.0)
    inp = dict.fromkeys(heads, 0.0)

    for entry in entries:
        # A credit note takes back what the invoice it is raised against put on
        # the same side, so it subtracts rather than moving to the other side.
        sign = -1.0 if entry.entry_type == "credit_note" else 1.0
        side = output if entry.source_voucher_type == "sales" else inp
        for head in heads:
            # Exactly one of the two carries the amount; which one is the
            # entry's Dr/Cr side, which is already what `side` picked out.
            side[head] += sign * (getattr(entry, f"debit_{head}") + getattr(entry, f"credit_{head}"))

    result = compute_setoff(output, inp)
    liability = {h: getattr(result, h).payable for h in heads}
    credit = {h: getattr(result, h).credit_carried_forward for h in heads}
    applied = {h: getattr(result, h).credit_used for h in heads}

    buckets = {
        head: TaxLiabilityBucket(
            output_tax=round(output[head], 2),
            input_credit=round(inp[head], 2),
            credit_used=round(applied[head], 2),
            payable=round(liability[head], 2),
            credit_carried_forward=round(credit[head], 2),
        )
        for head in heads
    }

    return TaxLiability(
        **buckets,
        output_tax=round(sum(output.values()), 2),
        input_credit=round(sum(inp.values()), 2),
        credit_used=round(sum(applied.values()), 2),
        payable=round(sum(liability.values()), 2),
        credit_carried_forward=round(sum(credit.values()), 2),
    )


@router.post("", response_model=LedgerOut, include_in_schema=False)
@router.post("/", response_model=LedgerOut)
def create_ledger(
    payload: LedgerCreate,
    db: Session = Depends(get_db),
  current_user: User = Depends(require_company_role(UserRole.admin, UserRole.manager)),
  active_company: CompanyProfile = Depends(get_active_company),
):
  company_id = getattr(active_company, "id", None)
  gst = payload.gst
  if gst:
    # A deleted ledger's GSTIN is free again (#1050).
    existing_query = db.query(Ledger).filter(Ledger.gst == gst, Ledger.deleted_at.is_(None))
    if company_id is not None:
      existing_query = existing_query.filter(company_scope(Ledger.company_id, company_id))
    existing_ledger = existing_query.first()
    if existing_ledger:
      raise HTTPException(status_code=400, detail="Ledger with this GST already exists")

  ledger = Ledger(
    name=payload.name.strip(),
    address=payload.address.strip(),
    gst=gst,
    pan=payload.pan,
    party_type=payload.party_type,
    tcs_declaration_received=bool(payload.tcs_declaration_received),
    phone_number=payload.phone_number.strip(),
    email=payload.email.strip() if payload.email else None,
    website=payload.website.strip() if payload.website else None,
    bank_name=payload.bank_name.strip() if payload.bank_name else None,
    branch_name=payload.branch_name.strip() if payload.branch_name else None,
    account_name=payload.account_name.strip() if payload.account_name else None,
    account_number=payload.account_number.strip() if payload.account_number else None,
    ifsc_code=payload.ifsc_code.strip().upper() if payload.ifsc_code else None,
    company_id=company_id,
  )
  db.add(ledger)
  try:
    db.flush()
    _sync_opening_balance(db, ledger.id, payload.opening_balance, current_user.id, company_id=company_id)
    db.commit()
  except IntegrityError as exc:
    db.rollback()
    if "ix_buyers_gst" in str(exc.orig) or "buyers_gst_key" in str(exc.orig):
      raise HTTPException(
        status_code=400,
        detail="Buyer with this GST already exists. Run latest migrations to enable per-company GST uniqueness.",
      )
    raise
  db.refresh(ledger)

  track(
    "ledger_created",
    distinct_id_for(current_user),
    {
      "ledger_id": ledger.id,
      "has_gst": bool(ledger.gst),
      "has_opening_balance": float(payload.opening_balance or 0) != 0,
      "has_bank_details": bool(ledger.account_number),
    },
  )
  return _serialize_ledger(db, ledger, company_id=company_id)


# Sort values accepted by list_ledgers. `balance_desc` is not a column, so it
# is applied in Python from _ledger_balances (see below) rather than in SQL.
_LEDGER_SORT_ORDERS = {
    "name": (Ledger.name.asc(), Ledger.id.asc()),
    "-name": (Ledger.name.desc(), Ledger.id.asc()),
    "newest": (Ledger.created_at.desc(), Ledger.id.desc()),
}


@router.get("", response_model=PaginatedLedgerOut, include_in_schema=False)
@router.get("/", response_model=PaginatedLedgerOut)
def list_ledgers(
    page: int = Query(1, ge=1, le=MAX_PAGE),
    page_size: int = Query(20, ge=1, le=500),
    search: str = Query(""),
    sort: str = Query("name", pattern="^(name|-name|newest|balance_desc)$"),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    # Every ledger picker and search reads this list, so a deleted ledger (#1050)
    # drops out of all of them here.
    query = db.query(Ledger).filter(Ledger.deleted_at.is_(None))
    if company_id is not None:
      query = query.filter(company_scope(Ledger.company_id, company_id))
    if search.strip():
        pattern = contains_pattern(search)
        query = query.filter(
            or_(
                Ledger.name.ilike(pattern, escape="\\"),
                Ledger.gst.ilike(pattern, escape="\\"),
                Ledger.phone_number.ilike(pattern, escape="\\"),
                Ledger.email.ilike(pattern, escape="\\"),
            )
        )
    total = query.count()
    if sort == "balance_desc":
        # Balances come from grouped aggregates, not a column, so ordering in
        # SQL would need a balance subquery. Sort the matching ids by their
        # computed balance instead, then page the ordered ids: sorting only
        # the fetched page would give the wrong order across pages.
        id_name_rows = query.with_entities(Ledger.id, Ledger.name).all()
        all_balances = _ledger_balances(db, [row[0] for row in id_name_rows], company_id=company_id)
        ordered_ids = [
            row[0]
            for row in sorted(
                id_name_rows,
                key=lambda row: (-all_balances.get(row[0], 0.0), row[1]),
            )
        ]
        page_ids = ordered_ids[(page - 1) * page_size: page * page_size]
        items_by_id = {
            ledger.id: ledger
            for ledger in db.query(Ledger).filter(Ledger.id.in_(page_ids)).all()
        }
        items = [items_by_id[ledger_id] for ledger_id in page_ids if ledger_id in items_by_id]
        balances = all_balances
    else:
        items = (
            query.order_by(*_LEDGER_SORT_ORDERS[sort])
            .offset((page - 1) * page_size)
            .limit(page_size)
            .all()
        )
        balances = _ledger_balances(db, [ledger.id for ledger in items], company_id=company_id)
    ledgers_out = [
        LedgerOut.model_validate(ledger).model_copy(update={"balance": balances.get(ledger.id, 0.0)})
        for ledger in items
    ]
    return PaginatedLedgerOut(
        items=ledgers_out,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=(total + page_size - 1) // page_size if total > 0 else 1,
    )


@router.get("/day-book", response_model=DayBookOut)
def get_day_book(
    from_date: date | None = Query(None),
    to_date: date | None = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    fy_label: str | None = None
    financial_year_id: int | None = None
    if from_date is None or to_date is None:
        active_fy = get_active_fy(db, company_id=company_id)
        if active_fy is None:
            raise HTTPException(
                status_code=400,
                detail="No active financial year found. Please provide from_date and to_date, or activate a financial year.",
            )
        from_date = active_fy.start_date
        to_date = active_fy.end_date
        fy_label = active_fy.label
        financial_year_id = active_fy.id

    if from_date > to_date:
        raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    day_book_data = _build_day_book_data(
      db,
      from_date=from_date,
      to_date=to_date,
      company_id=company_id,
    )

    return DayBookOut(
        from_date=from_date,
        to_date=to_date,
      total_debit=day_book_data.total_debit,
      total_credit=day_book_data.total_credit,
      entries=day_book_data.entries,
        fy_label=fy_label,
        financial_year_id=financial_year_id,
    )


@router.get("/day-book/pdf")
def download_day_book_pdf(
    from_date: date = Query(...),
    to_date: date = Query(...),
    paper: ReportPaper | None = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
  ):
    company_id = getattr(active_company, "id", None)
    if from_date > to_date:
      raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    company = active_company if company_id is not None else legacy_default_company(db)
    currency = company.currency_code if company and company.currency_code else "INR"
    resolved_paper = resolve_paper(paper, company, report=True)

    day_book_data = _build_day_book_data(
      db,
      from_date=from_date,
      to_date=to_date,
      company_id=company_id,
    )

    html = _build_day_book_html(
      company=company,
      from_date=from_date,
      to_date=to_date,
      entries=day_book_data.entries,
      total_debit=day_book_data.total_debit,
      total_credit=day_book_data.total_credit,
      currency=currency,
      paper=resolved_paper,
    )

    pdf_bytes = render_pdf(html, resolved_paper)
    buf = BytesIO(pdf_bytes)
    filename = f"day_book_{from_date}_{to_date}.pdf"

    return StreamingResponse(
      buf,
      media_type="application/pdf",
      headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/day-book/csv")
def download_day_book_csv(
    from_date: date = Query(...),
    to_date: date = Query(...),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
  ):
    company_id = getattr(active_company, "id", None)
    if from_date > to_date:
      raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    day_book_data = _build_day_book_data(
      db,
      from_date=from_date,
      to_date=to_date,
      company_id=company_id,
    )

    csv_buffer = StringIO(newline="")
    writer = csv.writer(csv_buffer)
    writer.writerow(["Date", "Voucher Type", "Reference", "Ledger", "Particulars", "Debit", "Credit"])

    for entry in day_book_data.entries:
      writer.writerow([
        entry.date.date().isoformat(),
        entry.voucher_type,
        entry.reference_number or "",
        entry.ledger_name,
        entry.particulars,
        f"{entry.debit:.2f}" if entry.debit > 0 else "",
        f"{entry.credit:.2f}" if entry.credit > 0 else "",
      ])

    writer.writerow([])
    writer.writerow(["", "", "", "", "Totals", f"{day_book_data.total_debit:.2f}", f"{day_book_data.total_credit:.2f}"])

    csv_bytes = csv_buffer.getvalue().encode("utf-8-sig")
    filename = f"day_book_{from_date}_{to_date}.csv"

    return StreamingResponse(
      BytesIO(csv_bytes),
      media_type="text/csv; charset=utf-8",
      headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/tax-ledger", response_model=TaxLedgerOut, include_in_schema=False)
@router.get("/tax-ledger/", response_model=TaxLedgerOut)
def get_tax_ledger(
    from_date: date | None = Query(None),
    to_date: date | None = Query(None),
    voucher_type: str | None = Query(None, pattern="^(sales|purchase)$"),
    gst_rate: float | None = Query(None, ge=0, allow_inf_nan=False),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    fy_label: str | None = None
    financial_year_id: int | None = None
    if from_date is None or to_date is None:
        active_fy = get_active_fy(db, company_id=company_id)
        if active_fy is None:
            raise HTTPException(
                status_code=400,
                detail="No active financial year found. Please provide from_date and to_date, or activate a financial year.",
            )
        from_date = active_fy.start_date
        to_date = active_fy.end_date
        fy_label = active_fy.label
        financial_year_id = active_fy.id

    if from_date > to_date:
        raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    period_start = datetime.combine(from_date, time.min)
    period_end = datetime.combine(to_date, time.max)

    invoice_query = (
        db.query(
            Invoice.id.label("entry_id"),
            Invoice.invoice_date.label("entry_date"),
            Invoice.voucher_type.label("source_voucher_type"),
            Invoice.invoice_number.label("reference_number"),
            Invoice.ledger_name.label("ledger_name"),
            Invoice.ledger_gst.label("ledger_gst"),
            InvoiceItem.gst_rate.label("gst_rate"),
            func.coalesce(func.sum(InvoiceItem.taxable_amount), 0).label("taxable_amount"),
            func.coalesce(func.sum(InvoiceItem.cgst_amount), 0).label("cgst_amount"),
            func.coalesce(func.sum(InvoiceItem.sgst_amount), 0).label("sgst_amount"),
            func.coalesce(func.sum(InvoiceItem.igst_amount), 0).label("igst_amount"),
        )
        .join(InvoiceItem, InvoiceItem.invoice_id == Invoice.id)
        .filter(Invoice.status == "active")
        .filter(Invoice.invoice_date >= period_start)
        .filter(Invoice.invoice_date <= period_end)
    )
    if company_id is not None:
        invoice_query = invoice_query.filter(company_scope(Invoice.company_id, company_id))

    if voucher_type is not None:
        invoice_query = invoice_query.filter(Invoice.voucher_type == voucher_type)
    if gst_rate is not None:
        invoice_query = invoice_query.filter(InvoiceItem.gst_rate == gst_rate)

    invoice_rows = (
        invoice_query
        .group_by(
            Invoice.id,
            Invoice.invoice_date,
            Invoice.voucher_type,
            Invoice.invoice_number,
            Invoice.ledger_name,
            Invoice.ledger_gst,
            InvoiceItem.gst_rate,
        )
        .order_by(Invoice.invoice_date.asc(), Invoice.id.asc(), InvoiceItem.gst_rate.asc())
        .all()
    )

    credit_note_query = (
        db.query(
            CreditNote.id.label("entry_id"),
            CreditNote.credit_note_date.label("entry_date"),
            Invoice.voucher_type.label("source_voucher_type"),
            CreditNote.credit_note_number.label("reference_number"),
            Invoice.ledger_name.label("ledger_name"),
            Invoice.ledger_gst.label("ledger_gst"),
            CreditNoteItem.gst_rate.label("gst_rate"),
            func.coalesce(func.sum(CreditNoteItem.taxable_amount), 0).label("taxable_amount"),
        func.coalesce(
          func.sum(
            case(
              (func.coalesce(InvoiceItem.igst_amount, 0) > 0, 0),
              else_=CreditNoteItem.tax_amount / 2,
            )
          ),
          0,
        ).label("cgst_amount"),
        func.coalesce(
          func.sum(
            case(
              (func.coalesce(InvoiceItem.igst_amount, 0) > 0, 0),
              else_=CreditNoteItem.tax_amount / 2,
            )
          ),
          0,
        ).label("sgst_amount"),
        func.coalesce(
          func.sum(
            case(
              (func.coalesce(InvoiceItem.igst_amount, 0) > 0, CreditNoteItem.tax_amount),
              else_=0,
            )
          ),
          0,
        ).label("igst_amount"),
        )
        .join(CreditNoteItem, CreditNoteItem.credit_note_id == CreditNote.id)
        .join(Invoice, Invoice.id == CreditNoteItem.invoice_id)
      .outerjoin(InvoiceItem, InvoiceItem.id == CreditNoteItem.invoice_item_id)
        .filter(CreditNote.status == "active")
        .filter(CreditNote.credit_note_date >= period_start)
        .filter(CreditNote.credit_note_date <= period_end)
    )
    if company_id is not None:
      credit_note_query = credit_note_query.filter(company_scope(CreditNote.company_id, company_id))

    if voucher_type is not None:
        credit_note_query = credit_note_query.filter(Invoice.voucher_type == voucher_type)
    if gst_rate is not None:
        credit_note_query = credit_note_query.filter(CreditNoteItem.gst_rate == gst_rate)

    credit_note_rows = (
        credit_note_query
        .group_by(
            CreditNote.id,
            CreditNote.credit_note_date,
            Invoice.voucher_type,
            CreditNote.credit_note_number,
            Invoice.ledger_name,
            Invoice.ledger_gst,
            CreditNoteItem.gst_rate,
        )
        .order_by(CreditNote.credit_note_date.asc(), CreditNote.id.asc(), CreditNoteItem.gst_rate.asc())
        .all()
    )

    entries: list[TaxLedgerEntry] = []
    for row in invoice_rows:
        cgst_amount = float(row.cgst_amount or 0)
        sgst_amount = float(row.sgst_amount or 0)
        igst_amount = float(row.igst_amount or 0)
        total_tax = cgst_amount + sgst_amount + igst_amount

        is_sales = row.source_voucher_type == "sales"
        entries.append(TaxLedgerEntry(
            entry_id=row.entry_id,
            entry_type="invoice",
            date=row.entry_date,
            voucher_type=row.source_voucher_type.title(),
            source_voucher_type=row.source_voucher_type,
            reference_number=row.reference_number or f"INV-{row.entry_id}",
            ledger_name=row.ledger_name or "Unknown ledger",
            ledger_gst=row.ledger_gst,
            particulars=f"{row.source_voucher_type.title()} Invoice",
            gst_rate=float(row.gst_rate or 0),
            taxable_amount=float(row.taxable_amount or 0),
            debit_taxable=float(row.taxable_amount or 0) if is_sales else 0.0,
            credit_taxable=0.0 if is_sales else float(row.taxable_amount or 0),
            debit_cgst=cgst_amount if is_sales else 0.0,
            debit_sgst=sgst_amount if is_sales else 0.0,
            debit_igst=igst_amount if is_sales else 0.0,
            debit_total_tax=total_tax if is_sales else 0.0,
            credit_cgst=0.0 if is_sales else cgst_amount,
            credit_sgst=0.0 if is_sales else sgst_amount,
            credit_igst=0.0 if is_sales else igst_amount,
            credit_total_tax=0.0 if is_sales else total_tax,
        ))

    for row in credit_note_rows:
        cgst_amount = float(row.cgst_amount or 0)
        sgst_amount = float(row.sgst_amount or 0)
        igst_amount = float(row.igst_amount or 0)
        total_tax = cgst_amount + sgst_amount + igst_amount

        source_is_sales = row.source_voucher_type == "sales"
        entries.append(TaxLedgerEntry(
            entry_id=row.entry_id,
            entry_type="credit_note",
            date=row.entry_date,
            voucher_type="Credit Note",
            source_voucher_type=row.source_voucher_type,
            reference_number=row.reference_number or f"CN-{row.entry_id}",
            ledger_name=row.ledger_name or "Unknown ledger",
            ledger_gst=row.ledger_gst,
            particulars=f"Credit Note against {row.source_voucher_type.title()} Invoice",
            gst_rate=float(row.gst_rate or 0),
            taxable_amount=float(row.taxable_amount or 0),
            debit_taxable=0.0 if source_is_sales else float(row.taxable_amount or 0),
            credit_taxable=float(row.taxable_amount or 0) if source_is_sales else 0.0,
            debit_cgst=0.0 if source_is_sales else cgst_amount,
            debit_sgst=0.0 if source_is_sales else sgst_amount,
            debit_igst=0.0 if source_is_sales else igst_amount,
            debit_total_tax=0.0 if source_is_sales else total_tax,
            credit_cgst=cgst_amount if source_is_sales else 0.0,
            credit_sgst=sgst_amount if source_is_sales else 0.0,
            credit_igst=igst_amount if source_is_sales else 0.0,
            credit_total_tax=total_tax if source_is_sales else 0.0,
        ))

    entries.sort(key=lambda entry: (*_entry_order(entry), entry.entry_id, entry.gst_rate))

    return TaxLedgerOut(
        from_date=from_date,
        to_date=to_date,
        voucher_type=voucher_type,
        gst_rate=gst_rate,
        entries=entries,
        totals=_build_tax_ledger_totals(entries),
        liability=_build_tax_liability(entries),
        fy_label=fy_label,
        financial_year_id=financial_year_id,
    )


@router.get("/{ledger_id}", response_model=LedgerOut)
def get_ledger(
    ledger_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    ledger = _get_ledger_or_404(db, ledger_id, company_id)
    return _serialize_ledger(db, ledger, company_id=company_id)

@router.get("/{ledger_id}/unpaid-invoices", response_model=list[OutstandingInvoiceOut])
def list_unpaid_invoices(
    ledger_id: int,
    voucher_type: str = Query("receipt", pattern="^(receipt|payment)$"),
    amount: float | None = Query(None, gt=0),
    payment_id: int | None = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    _get_ledger_or_404(db, ledger_id, company_id)

    rows = get_outstanding_invoices_for_ledger(
        db,
        ledger_id,
        voucher_type=voucher_type,
        exclude_payment_id=payment_id,
        company_id=company_id,
    )
    suggestions = auto_allocate_outstanding_invoices(rows, amount) if amount is not None else {}

    return [
        OutstandingInvoiceOut(
            id=invoice.id,
            invoice_number=invoice.invoice_number,
            invoice_date=invoice.invoice_date,
            due_date=invoice.due_date,
            total_amount=float(invoice.total_amount or 0),
            taxable_amount=float(invoice.taxable_amount or 0),
            paid_amount=summary.paid_amount,
            tds_amount=summary.tds_amount,
            remaining_amount=summary.remaining_amount,
            outstanding_amount=summary.outstanding_amount,
            payment_status=summary.payment_status,
            due_in_days=summary.due_in_days,
            suggested_allocation_amount=suggestions.get(invoice.id),
        )
        for invoice, summary in rows
    ]


@router.put("/{ledger_id}", response_model=LedgerOut)
def update_ledger(
    ledger_id: int,
    payload: LedgerCreate,
    db: Session = Depends(get_db),
  current_user: User = Depends(require_company_role(UserRole.admin, UserRole.manager)),
  active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    ledger = _get_ledger_or_404(db, ledger_id, company_id)

    gst = payload.gst
    if gst:
        gst_owner_query = db.query(Ledger).filter(
            Ledger.gst == gst, Ledger.id != ledger_id, Ledger.deleted_at.is_(None)
        )
        if company_id is not None:
          gst_owner_query = gst_owner_query.filter(company_scope(Ledger.company_id, company_id))
        gst_owner = gst_owner_query.first()
        if gst_owner:
            raise HTTPException(status_code=400, detail="Ledger with this GST already exists")

    ledger.name = payload.name.strip()
    # Address and phone are optional (#955). One left out of the request keeps
    # what is saved; an explicit blank or null clears it.
    if "address" in payload.model_fields_set:
        ledger.address = payload.address
    ledger.gst = gst
    ledger.pan = payload.pan
    ledger.party_type = payload.party_type
    if payload.tcs_declaration_received is not None:
        ledger.tcs_declaration_received = payload.tcs_declaration_received
    if "phone_number" in payload.model_fields_set:
        ledger.phone_number = payload.phone_number
    ledger.email = payload.email.strip() if payload.email else None
    ledger.website = payload.website.strip() if payload.website else None
    ledger.bank_name = payload.bank_name.strip() if payload.bank_name else None
    ledger.branch_name = payload.branch_name.strip() if payload.branch_name else None
    ledger.account_name = payload.account_name.strip() if payload.account_name else None
    ledger.account_number = payload.account_number.strip() if payload.account_number else None
    ledger.ifsc_code = payload.ifsc_code.strip().upper() if payload.ifsc_code else None
    # A client that does not send the field keeps the stored opening balance; an explicit
    # null or 0 still removes it.
    if "opening_balance" in payload.model_fields_set:
      _sync_opening_balance(db, ledger.id, payload.opening_balance, current_user.id, company_id=company_id)

    try:
      db.commit()
    except IntegrityError as exc:
      db.rollback()
      if "ix_buyers_gst" in str(exc.orig) or "buyers_gst_key" in str(exc.orig):
        raise HTTPException(
          status_code=400,
          detail="Buyer with this GST already exists. Run latest migrations to enable per-company GST uniqueness.",
        )
      raise
    db.refresh(ledger)
    return _serialize_ledger(db, ledger, company_id=company_id)


@router.delete("/{ledger_id}")
def delete_ledger(
    ledger_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_company_role(UserRole.admin, UserRole.manager)),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    ledger = _get_ledger_or_404(db, ledger_id, company_id)

    # A ledger with entries is only deleted together with them, through
    # delete-with-entries below, which the UI asks for after a warning.
    has_invoices_query = db.query(Invoice.id).filter(Invoice.ledger_id == ledger_id)
    if company_id is not None:
        has_invoices_query = has_invoices_query.filter(company_scope(Invoice.company_id, company_id))
    has_invoices = has_invoices_query.first()
    if has_invoices:
        raise HTTPException(status_code=400, detail="Cannot delete ledger linked to invoices")

    has_quotations_query = db.query(Quotation.id).filter(Quotation.ledger_id == ledger_id)
    if company_id is not None:
        has_quotations_query = has_quotations_query.filter(Quotation.company_id == company_id)
    if has_quotations_query.first():
        raise HTTPException(status_code=400, detail="Cannot delete ledger linked to quotations")

    has_challans_query = db.query(DeliveryChallan.id).filter(DeliveryChallan.ledger_id == ledger_id)
    if company_id is not None:
        has_challans_query = has_challans_query.filter(DeliveryChallan.company_id == company_id)
    if has_challans_query.first():
        raise HTTPException(status_code=400, detail="Cannot delete ledger linked to delivery challans")

    has_payments_query = db.query(Payment.id).filter(Payment.ledger_id == ledger_id)
    if company_id is not None:
        has_payments_query = has_payments_query.filter(company_scope(Payment.company_id, company_id))
    has_payments = has_payments_query.first()
    if has_payments:
        raise HTTPException(status_code=400, detail="Cannot delete ledger linked to payments")

    # A cancelled note stays on the ledger it was issued to (#800), even after
    # its invoice moves to another party.
    has_credit_notes_query = db.query(CreditNote.id).filter(CreditNote.ledger_id == ledger_id)
    if company_id is not None:
        has_credit_notes_query = has_credit_notes_query.filter(company_scope(CreditNote.company_id, company_id))
    if has_credit_notes_query.first():
        raise HTTPException(status_code=400, detail="Cannot delete ledger linked to credit notes")

    db.delete(ledger)
    db.commit()
    return {"message": "Ledger deleted"}


# Both routes below are include_in_schema=False so that they never become MCP tools
# (see src/mcp_server/registry.py): cancelling every document of a party is a step a
# person takes in the UI, after reading what it does.
@router.get("/{ledger_id}/delete-preview", response_model=LedgerDeletePreviewOut, include_in_schema=False)
def preview_delete_ledger(
    ledger_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_company_role(UserRole.admin, UserRole.manager)),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """What deleting the ledger cancels, for the warning dialog (#1050)."""
    company_id = getattr(active_company, "id", None)
    ledger = _get_ledger_or_404(db, ledger_id, company_id)
    counts, earlier_months = preview_ledger_deletion(db, ledger, company_id)
    return LedgerDeletePreviewOut(
        ledger_id=ledger.id,
        ledger_name=ledger.name,
        has_entries=ledger_has_documents(db, ledger.id, company_id),
        to_cancel=LedgerEntryCountsOut(**counts.as_dict()),
        has_invoices_from_earlier_months=earlier_months,
    )


@router.post("/{ledger_id}/delete-with-entries", response_model=LedgerDeleteWithEntriesOut, include_in_schema=False)
def delete_ledger_with_entries_route(
    ledger_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_company_role(UserRole.admin)),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Cancel everything live on the ledger and hide it, in one transaction (#1050).

    Admins only. If any document refuses to cancel, nothing changes and the 409
    names that document.
    """
    company_id = getattr(active_company, "id", None)
    ledger = _get_ledger_or_404(db, ledger_id, company_id)
    try:
        counts = delete_ledger_with_entries(db, ledger, company_id, current_user.id)
        db.commit()
    except HTTPException:
        db.rollback()
        raise
    except Exception:
        logger.exception("Error deleting ledger %s with its entries", ledger_id)
        db.rollback()
        raise HTTPException(status_code=500, detail="Failed to delete the ledger")

    track(
        "ledger_deleted_with_entries",
        distinct_id_for(current_user),
        {"ledger_id": ledger_id, **counts.as_dict()},
    )
    return LedgerDeleteWithEntriesOut(
        message="Ledger deleted and its entries cancelled",
        cancelled=LedgerEntryCountsOut(**counts.as_dict()),
    )


@router.get("/{ledger_id}/statement", response_model=LedgerStatementOut)
def get_ledger_statement(
    ledger_id: int,
    from_date: date | None = Query(None),
    to_date: date | None = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    fy_label: str | None = None
    financial_year_id: int | None = None
    if from_date is None or to_date is None:
        active_fy = get_active_fy(db, company_id=company_id)
        if active_fy is None:
            raise HTTPException(
                status_code=400,
                detail="No active financial year found. Please provide from_date and to_date, or activate a financial year.",
            )
        from_date = active_fy.start_date
        to_date = active_fy.end_date
        fy_label = active_fy.label
        financial_year_id = active_fy.id

    if from_date > to_date:
        raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    ledger = _get_ledger_or_404(db, ledger_id, company_id)

    statement_data = _build_ledger_statement_data(db, ledger, from_date, to_date, company_id=company_id)

    return LedgerStatementOut(
        ledger=ledger,
        from_date=from_date,
        to_date=to_date,
        opening_balance=statement_data.opening_balance,
        period_debit=statement_data.period_debit,
        period_credit=statement_data.period_credit,
        closing_balance=statement_data.closing_balance,
        entries=statement_data.entries,
        fy_label=fy_label,
        financial_year_id=financial_year_id,
    )


@router.get("/{ledger_id}/statement/pdf")
def download_ledger_statement_pdf(
    ledger_id: int,
    from_date: date = Query(...),
    to_date: date = Query(...),
    paper: ReportPaper | None = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    # The rendering itself lives in src/services/share_documents so that the owner's
    # copy and the copy a customer downloads from a public share link are
    # byte-for-byte the same document. Do not inline it back here.
    company_id = active_company.id
    if from_date > to_date:
        raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    ledger = get_shared_ledger(db, company_id, ledger_id)
    if not ledger:
        raise HTTPException(status_code=404, detail=f"Ledger {ledger_id} not found")

    buf = render_statement_pdf(
        db, company_id, ledger_id, from_date, to_date,
        paper=resolve_paper(paper, active_company, report=True),
    )
    filename = _statement_filename(ledger, from_date, to_date, "pdf")

    return StreamingResponse(
        buf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _statement_filename(ledger: Ledger, from_date: date, to_date: date, extension: str) -> str:
    """The download name for a ledger statement.

    Response headers are encoded as latin-1, so a ledger named in Devanagari (or
    any other non-Latin script) made the download fail with a 500. A quote in the
    name would also end the quoted filename early. Only plain ASCII survives.
    """
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", ledger.name).strip("_")[:30] or f"ledger_{ledger.id}"
    return f"statement_{safe_name}_{from_date}_{to_date}.{extension}"


def _statement_balance_cells(balance: Decimal) -> list[str]:
    """A balance as an unsigned amount and its side, the way a ledger prints it.

    Dr means the party owes us; Cr means we owe them (the same reading as the
    shared statement page).
    """
    if balance == 0:
        return ["0.00", ""]
    return [f"{abs(balance):.2f}", "Dr" if balance > 0 else "Cr"]


@router.get("/{ledger_id}/statement/csv")
def download_ledger_statement_csv(
    ledger_id: int,
    from_date: date = Query(...),
    to_date: date = Query(...),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    if from_date > to_date:
        raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    ledger = _get_ledger_or_404(db, ledger_id, company_id)
    # The same builder as the JSON statement and the PDF, so all three agree.
    statement_data = _build_ledger_statement_data(db, ledger, from_date, to_date, company_id=company_id)

    csv_buffer = StringIO(newline="")
    writer = csv.writer(csv_buffer)
    writer.writerow(["Date", "Voucher Type", "Reference", "Particulars", "Debit", "Credit", "Balance", "Dr/Cr"])

    # The running balance is summed in Decimal. In floats a settled account does
    # not come back to zero (0.10 + 0.20 - 0.30 leaves 5.5e-17), and that residue
    # would print as "0.00 Cr".
    balance = Decimal(str(statement_data.opening_balance))
    writer.writerow([from_date.isoformat(), "", "", "Opening Balance", "", "", *_statement_balance_cells(balance)])

    for entry in statement_data.entries:
        balance += Decimal(str(entry.debit)) - Decimal(str(entry.credit))
        writer.writerow([
            entry.date.date().isoformat(),
            entry.voucher_type,
            entry.reference_number or "",
            entry.particulars,
            f"{entry.debit:.2f}" if entry.debit > 0 else "",
            f"{entry.credit:.2f}" if entry.credit > 0 else "",
            *_statement_balance_cells(balance),
        ])

    writer.writerow([])
    writer.writerow([
        "",
        "",
        "",
        "Totals",
        f"{statement_data.period_debit:.2f}",
        f"{statement_data.period_credit:.2f}",
        *_statement_balance_cells(Decimal(f"{statement_data.closing_balance:.2f}")),
    ])

    csv_bytes = csv_buffer.getvalue().encode("utf-8-sig")
    filename = _statement_filename(ledger, from_date, to_date, "csv")

    return StreamingResponse(
        BytesIO(csv_bytes),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------------------------------------------------------------------------
# Ledger address endpoints
# ---------------------------------------------------------------------------

def _get_ledger_or_404(db: Session, ledger_id: int, company_id: int | None) -> Ledger:
    """A live ledger of the company. A deleted one (#1050) is not found: its
    documents keep its name, but the ledger itself is gone from every screen."""
    query = db.query(Ledger).filter(Ledger.id == ledger_id, Ledger.deleted_at.is_(None))
    if company_id is not None:
        query = query.filter(company_scope(Ledger.company_id, company_id))
    ledger = query.first()
    if not ledger:
        raise HTTPException(status_code=404, detail=f"Ledger {ledger_id} not found")
    return ledger


@router.get("/{ledger_id}/addresses/", response_model=list[LedgerAddressOut])
def list_ledger_addresses(
    ledger_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """List all saved addresses for a ledger."""
    company_id = active_company.id
    _get_ledger_or_404(db, ledger_id, company_id)
    return (
        db.query(LedgerAddress)
        .filter(LedgerAddress.ledger_id == ledger_id, LedgerAddress.company_id == company_id)
        .order_by(LedgerAddress.is_default.desc(), LedgerAddress.created_at.asc())
        .all()
    )


@router.post("/{ledger_id}/addresses/", response_model=LedgerAddressOut, status_code=201)
def create_ledger_address(
    ledger_id: int,
    payload: LedgerAddressCreate,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Create a new saved address for a ledger."""
    company_id = active_company.id
    _get_ledger_or_404(db, ledger_id, company_id)
    addr = LedgerAddress(
        ledger_id=ledger_id,
        company_id=company_id,
        label=payload.label,
        address=payload.address,
        is_default=payload.is_default,
    )
    db.add(addr)
    db.commit()
    db.refresh(addr)
    return addr


@router.put("/{ledger_id}/addresses/{address_id}", response_model=LedgerAddressOut)
def update_ledger_address(
    ledger_id: int,
    address_id: int,
    payload: LedgerAddressUpdate,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Update a saved ledger address."""
    company_id = active_company.id
    _get_ledger_or_404(db, ledger_id, company_id)
    addr = db.query(LedgerAddress).filter(
        LedgerAddress.id == address_id,
        LedgerAddress.ledger_id == ledger_id,
        LedgerAddress.company_id == company_id,
    ).first()
    if not addr:
        raise HTTPException(status_code=404, detail="Address not found")
    if payload.label is not None:
        addr.label = payload.label
    if payload.address is not None:
        addr.address = payload.address
    if payload.is_default is not None:
        addr.is_default = payload.is_default
    db.commit()
    db.refresh(addr)
    return addr


@router.delete("/{ledger_id}/addresses/{address_id}", status_code=204)
def delete_ledger_address(
    ledger_id: int,
    address_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Delete a saved ledger address."""
    company_id = active_company.id
    _get_ledger_or_404(db, ledger_id, company_id)
    addr = db.query(LedgerAddress).filter(
        LedgerAddress.id == address_id,
        LedgerAddress.ledger_id == ledger_id,
        LedgerAddress.company_id == company_id,
    ).first()
    if not addr:
        raise HTTPException(status_code=404, detail="Address not found")
    db.delete(addr)
    db.commit()


# ═══════════════════════════════════════════════════════════════════════════
#  Tax Ledger CSV & PDF Exports
# ═══════════════════════════════════════════════════════════════════════════


@router.get("/tax-ledger/csv")
def download_tax_ledger_csv(
    from_date: date = Query(...),
    to_date: date = Query(...),
    voucher_type: str | None = Query(None, pattern="^(sales|purchase)$"),
    gst_rate: float | None = Query(None, ge=0, allow_inf_nan=False),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    if from_date > to_date:
        raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    result = _build_full_tax_ledger(db, from_date, to_date, voucher_type, gst_rate, company_id)

    csv_buffer = StringIO(newline="")
    writer = csv.writer(csv_buffer)
    writer.writerow([
        "Date", "Voucher Number", "Voucher Type", "Party Name", "GSTIN",
        "Taxable Value", "CGST", "SGST", "IGST", "CESS", "Total Amount",
    ])

    for entry in result.entries:
        total_amount = entry.taxable_amount + entry.debit_cgst + entry.debit_sgst + entry.debit_igst + \
            entry.credit_cgst + entry.credit_sgst + entry.credit_igst
        writer.writerow([
            entry.date.date().isoformat(),
            entry.reference_number,
            entry.voucher_type,
            entry.ledger_name,
            entry.ledger_gst or "",
            f"{entry.taxable_amount:.2f}",
            f"{entry.debit_cgst + entry.credit_cgst:.2f}",
            f"{entry.debit_sgst + entry.credit_sgst:.2f}",
            f"{entry.debit_igst + entry.credit_igst:.2f}",
            "0.00",
            f"{total_amount:.2f}",
        ])

    csv_bytes = csv_buffer.getvalue().encode("utf-8-sig")
    filename = f"tax_ledger_{from_date}_{to_date}.csv"

    return StreamingResponse(
        BytesIO(csv_bytes),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/tax-ledger/pdf")
def download_tax_ledger_pdf(
    from_date: date = Query(...),
    to_date: date = Query(...),
    voucher_type: str | None = Query(None, pattern="^(sales|purchase)$"),
    gst_rate: float | None = Query(None, ge=0, allow_inf_nan=False),
    paper: ReportPaper | None = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    if from_date > to_date:
        raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    company = active_company if company_id is not None else legacy_default_company(db)
    currency = company.currency_code if company and company.currency_code else "INR"
    resolved_paper = resolve_paper(paper, company, report=True)
    result = _build_full_tax_ledger(db, from_date, to_date, voucher_type, gst_rate, company_id)
    totals = _build_tax_ledger_totals(result.entries)

    html = _build_tax_ledger_pdf_html(
        company=company,
        from_date=from_date,
        to_date=to_date,
        entries=result.entries,
        totals=totals,
        liability=result.liability,
        currency=currency,
        paper=resolved_paper,
    )

    pdf_bytes = render_pdf(html, resolved_paper)
    buf = BytesIO(pdf_bytes)
    filename = f"tax_ledger_{from_date}_{to_date}.pdf"

    return StreamingResponse(
        buf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _build_full_tax_ledger(
    db: Session,
    from_date: date,
    to_date: date,
    voucher_type: str | None,
    gst_rate: float | None,
    company_id: int | None,
) -> TaxLedgerOut:
    """Shared builder for tax ledger data used by CSV/PDF endpoints."""
    period_start = datetime.combine(from_date, time.min)
    period_end = datetime.combine(to_date, time.max)

    invoice_query = (
        db.query(
            Invoice.id.label("entry_id"),
            Invoice.invoice_date.label("entry_date"),
            Invoice.voucher_type.label("source_voucher_type"),
            Invoice.invoice_number.label("reference_number"),
            Invoice.ledger_name.label("ledger_name"),
            Invoice.ledger_gst.label("ledger_gst"),
            InvoiceItem.gst_rate.label("gst_rate"),
            func.coalesce(func.sum(InvoiceItem.taxable_amount), 0).label("taxable_amount"),
            func.coalesce(func.sum(InvoiceItem.cgst_amount), 0).label("cgst_amount"),
            func.coalesce(func.sum(InvoiceItem.sgst_amount), 0).label("sgst_amount"),
            func.coalesce(func.sum(InvoiceItem.igst_amount), 0).label("igst_amount"),
        )
        .join(InvoiceItem, InvoiceItem.invoice_id == Invoice.id)
        .filter(Invoice.status == "active")
        .filter(Invoice.invoice_date >= period_start)
        .filter(Invoice.invoice_date <= period_end)
    )
    if company_id is not None:
        invoice_query = invoice_query.filter(company_scope(Invoice.company_id, company_id))
    if voucher_type is not None:
        invoice_query = invoice_query.filter(Invoice.voucher_type == voucher_type)
    if gst_rate is not None:
        invoice_query = invoice_query.filter(InvoiceItem.gst_rate == gst_rate)

    invoice_rows = (
        invoice_query
        .group_by(Invoice.id, Invoice.invoice_date, Invoice.voucher_type,
                  Invoice.invoice_number, Invoice.ledger_name, Invoice.ledger_gst,
                  InvoiceItem.gst_rate)
        .order_by(Invoice.invoice_date.asc(), Invoice.id.asc(), InvoiceItem.gst_rate.asc())
        .all()
    )

    entries: list[TaxLedgerEntry] = []
    for row in invoice_rows:
        cgst_amount = float(row.cgst_amount or 0)
        sgst_amount = float(row.sgst_amount or 0)
        igst_amount = float(row.igst_amount or 0)
        total_tax = cgst_amount + sgst_amount + igst_amount
        is_sales = row.source_voucher_type == "sales"
        entries.append(TaxLedgerEntry(
            entry_id=row.entry_id,
            entry_type="invoice",
            date=row.entry_date,
            voucher_type=row.source_voucher_type.title(),
            source_voucher_type=row.source_voucher_type,
            reference_number=row.reference_number or f"INV-{row.entry_id}",
            ledger_name=row.ledger_name or "Unknown ledger",
            ledger_gst=row.ledger_gst,
            particulars=f"{row.source_voucher_type.title()} Invoice",
            gst_rate=float(row.gst_rate or 0),
            taxable_amount=float(row.taxable_amount or 0),
            debit_taxable=float(row.taxable_amount or 0) if is_sales else 0.0,
            credit_taxable=0.0 if is_sales else float(row.taxable_amount or 0),
            debit_cgst=cgst_amount if is_sales else 0.0,
            debit_sgst=sgst_amount if is_sales else 0.0,
            debit_igst=igst_amount if is_sales else 0.0,
            debit_total_tax=total_tax if is_sales else 0.0,
            credit_cgst=0.0 if is_sales else cgst_amount,
            credit_sgst=0.0 if is_sales else sgst_amount,
            credit_igst=0.0 if is_sales else igst_amount,
            credit_total_tax=0.0 if is_sales else total_tax,
        ))

    # Credit notes
    cn_query = (
        db.query(
            CreditNote.id.label("entry_id"),
            CreditNote.credit_note_date.label("entry_date"),
            Invoice.voucher_type.label("source_voucher_type"),
            CreditNote.credit_note_number.label("reference_number"),
            Invoice.ledger_name.label("ledger_name"),
            Invoice.ledger_gst.label("ledger_gst"),
            CreditNoteItem.gst_rate.label("gst_rate"),
            func.coalesce(func.sum(CreditNoteItem.taxable_amount), 0).label("taxable_amount"),
            func.coalesce(func.sum(case((func.coalesce(InvoiceItem.igst_amount, 0) > 0, 0), else_=CreditNoteItem.tax_amount / 2)), 0).label("cgst_amount"),
            func.coalesce(func.sum(case((func.coalesce(InvoiceItem.igst_amount, 0) > 0, 0), else_=CreditNoteItem.tax_amount / 2)), 0).label("sgst_amount"),
            func.coalesce(func.sum(case((func.coalesce(InvoiceItem.igst_amount, 0) > 0, CreditNoteItem.tax_amount), else_=0)), 0).label("igst_amount"),
        )
        .join(CreditNoteItem, CreditNoteItem.credit_note_id == CreditNote.id)
        .join(Invoice, Invoice.id == CreditNoteItem.invoice_id)
        .outerjoin(InvoiceItem, InvoiceItem.id == CreditNoteItem.invoice_item_id)
        .filter(CreditNote.status == "active")
        .filter(CreditNote.credit_note_date >= period_start)
        .filter(CreditNote.credit_note_date <= period_end)
    )
    if company_id is not None:
        cn_query = cn_query.filter(company_scope(CreditNote.company_id, company_id))
    if voucher_type is not None:
        cn_query = cn_query.filter(Invoice.voucher_type == voucher_type)
    if gst_rate is not None:
        cn_query = cn_query.filter(CreditNoteItem.gst_rate == gst_rate)

    cn_rows = (
        cn_query
        .group_by(CreditNote.id, CreditNote.credit_note_date, Invoice.voucher_type,
                  CreditNote.credit_note_number, Invoice.ledger_name,
                  Invoice.ledger_gst, CreditNoteItem.gst_rate)
        .order_by(CreditNote.credit_note_date.asc(), CreditNote.id.asc(), CreditNoteItem.gst_rate.asc())
        .all()
    )

    for row in cn_rows:
        cgst_amount = float(row.cgst_amount or 0)
        sgst_amount = float(row.sgst_amount or 0)
        igst_amount = float(row.igst_amount or 0)
        total_tax = cgst_amount + sgst_amount + igst_amount
        source_is_sales = row.source_voucher_type == "sales"
        entries.append(TaxLedgerEntry(
            entry_id=row.entry_id,
            entry_type="credit_note",
            date=row.entry_date,
            voucher_type="Credit Note",
            source_voucher_type=row.source_voucher_type,
            reference_number=row.reference_number or f"CN-{row.entry_id}",
            ledger_name=row.ledger_name or "Unknown ledger",
            ledger_gst=row.ledger_gst,
            particulars=f"Credit Note against {row.source_voucher_type.title()} Invoice",
            gst_rate=float(row.gst_rate or 0),
            taxable_amount=float(row.taxable_amount or 0),
            debit_taxable=0.0 if source_is_sales else float(row.taxable_amount or 0),
            credit_taxable=float(row.taxable_amount or 0) if source_is_sales else 0.0,
            debit_cgst=0.0 if source_is_sales else cgst_amount,
            debit_sgst=0.0 if source_is_sales else sgst_amount,
            debit_igst=0.0 if source_is_sales else igst_amount,
            debit_total_tax=0.0 if source_is_sales else total_tax,
            credit_cgst=cgst_amount if source_is_sales else 0.0,
            credit_sgst=sgst_amount if source_is_sales else 0.0,
            credit_igst=igst_amount if source_is_sales else 0.0,
            credit_total_tax=total_tax if source_is_sales else 0.0,
        ))

    entries.sort(key=lambda entry: (*_entry_order(entry), entry.entry_id, entry.gst_rate))
    return TaxLedgerOut(
        from_date=from_date, to_date=to_date,
        voucher_type=voucher_type, gst_rate=gst_rate,
        entries=entries, totals=_build_tax_ledger_totals(entries),
        liability=_build_tax_liability(entries),
    )


# A5 overrides for the plain report PDFs (tax ledger, GSTR-1). They follow the
# template's own styles; A4 output is unchanged.
_A5_PLAIN_REPORT_CSS = """
    body { margin: 0; }
    h1 { font-size: 14px; }
    th, td { padding: 3px 2px; font-size: 7px; }
    td { white-space: nowrap; }
"""
# The party name wraps; the nine columns do not fit on A5 otherwise.
_A5_TAX_LEDGER_CSS = """
    .party { white-space: normal; }
"""
_A5_GSTR1_CSS = """
    h2 { font-size: 11px; }
    td.category { white-space: normal; }
"""


def _build_tax_ledger_pdf_html(
    *,
    company,
    from_date: date,
    to_date: date,
    entries: list[TaxLedgerEntry],
    totals: TaxLedgerTotals,
    liability: TaxLiability,
    currency: str,
    paper: ReportPaper = "a4",
) -> str:
    rows_html = ""
    for entry in entries:
        cgst = entry.debit_cgst + entry.credit_cgst
        sgst = entry.debit_sgst + entry.credit_sgst
        igst = entry.debit_igst + entry.credit_igst
        rows_html += f"""
        <tr>
            <td>{entry.date.date().isoformat()}</td>
            <td>{_e(entry.reference_number)}</td>
            <td class="party">{_e(entry.ledger_name)}</td>
            <td>{_e(entry.ledger_gst or '')}</td>
            <td>{entry.gst_rate:.0f}%</td>
            <td style="text-align:right">₹{entry.taxable_amount:,.2f}</td>
            <td style="text-align:right">₹{cgst:,.2f}</td>
            <td style="text-align:right">₹{sgst:,.2f}</td>
            <td style="text-align:right">₹{igst:,.2f}</td>
        </tr>"""

    a5_style = f"<style>{_A5_PLAIN_REPORT_CSS}{_A5_TAX_LEDGER_CSS}</style>" if paper == "a5" else ""

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
    {page_css(paper) if paper == "a5" else ""}
    body {{ font-family: Arial, sans-serif; font-size: 11px; margin: 24px; }}
    h1 {{ font-size: 18px; margin-bottom: 4px; }}
    .meta {{ color: #555; margin-bottom: 16px; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #ccc; padding: 5px 8px; font-size: 10px; }}
    th {{ background: #f5f5f5; text-align: left; }}
    .totals {{ margin-top: 16px; }}
    .totals table {{ width: 60%; }}
</style>
{a5_style}</head><body>
<h1>Tax Ledger</h1>
<p class="meta">
    {_e(company.name if company else '')} &mdash;
    {from_date} to {to_date} &mdash; Currency: {currency}
</p>
<table>
    <thead><tr>
        <th>Date</th><th>Voucher No.</th><th>Party</th><th>GSTIN</th>
        <th>Rate</th><th>Taxable</th><th>CGST</th><th>SGST</th><th>IGST</th>
    </tr></thead>
    <tbody>{rows_html}</tbody>
</table>
<div class="totals">
    <table>
        <tr><th>Net Taxable Value</th><td>₹{totals.net_taxable:,.2f}</td></tr>
        <tr><th>Net CGST</th><td>₹{totals.net_cgst:,.2f}</td></tr>
        <tr><th>Net SGST</th><td>₹{totals.net_sgst:,.2f}</td></tr>
        <tr><th>Net IGST</th><td>₹{totals.net_igst:,.2f}</td></tr>
        <tr><th>Net Total Tax</th><td>₹{totals.net_total_tax:,.2f}</td></tr>
        <tr><th>Net Gross Value</th><td>₹{totals.net_gross:,.2f}</td></tr>
    </table>
    <table style="margin-top:12px">
        <tr><th>Output Tax</th><td>₹{liability.output_tax:,.2f}</td></tr>
        <tr><th>Input Credit</th><td>₹{liability.input_credit:,.2f}</td></tr>
        <tr><th>Credit Set Off</th><td>₹{liability.credit_used:,.2f}</td></tr>
        <tr><th>Payable in Cash</th><td><b>₹{liability.payable:,.2f}</b></td></tr>
        <tr><th>Credit Carried Forward</th><td>₹{liability.credit_carried_forward:,.2f}</td></tr>
    </table>
</div>
</body></html>"""


# ═══════════════════════════════════════════════════════════════════════════
#  GSTR-1 Filing Endpoints
# ═══════════════════════════════════════════════════════════════════════════


def _derive_place_of_supply(company_gst: str | None) -> str:
    """Derive a state code from a GSTIN (first 2 digits), or "00" without one."""
    if company_gst and len(company_gst) >= 2 and company_gst[:2].isdigit():
        return company_gst[:2]
    return "00"


# GSTN caps the Table 12 description at 30 characters.
HSN_DESC_LIMIT = 30


def _gstr1_period_error(from_date: date, to_date: date) -> str | None:
    """Why a date range cannot be one GSTR-1 file, or None if it can."""
    # A return covers one month, or one quarter under QRMP. Anything else would
    # file the whole range under a single return period.
    month_ends = to_date == to_date.replace(day=calendar.monthrange(to_date.year, to_date.month)[1])
    if from_date.day == 1 and month_ends and from_date.year == to_date.year:
        if from_date.month == to_date.month:
            return None
        if from_date.month in (1, 4, 7, 10) and to_date.month == from_date.month + 2:
            return None
    return (
        f"{from_date} to {to_date} is not a return period. "
        "A GSTR-1 file covers one whole month, or one whole quarter if you file quarterly."
    )


def _gstr1_credit_notes(
    db: Session, from_date: date, to_date: date, company_id: int | None, *, status: str = "active",
    include_expired: bool = False,
) -> list[CreditNote]:
    """Credit notes on our sales dated in the range, with items eagerly loaded.

    Eligible active ones by default; validation and Table 13 also need expired
    commercial notes, whose numbers still belong to the issued series.
    """
    query = (
        db.query(CreditNote)
        .options(joinedload(CreditNote.items).joinedload(CreditNoteItem.invoice_item))
        .filter(CreditNote.status == status)
        .filter(CreditNote.credit_note_date >= datetime.combine(from_date, time.min))
        .filter(CreditNote.credit_note_date <= datetime.combine(to_date, time.max))
    )
    if company_id is not None:
        query = query.filter(company_scope(CreditNote.company_id, company_id))
    notes = query.all()

    invoice_ids = {item.invoice_id for cn in notes for item in cn.items if item.invoice_id}
    sources: dict[int, Invoice] = {}
    if invoice_ids:
        types_query = db.query(Invoice).filter(Invoice.id.in_(invoice_ids))
        if company_id is not None:
            types_query = types_query.filter(company_scope(Invoice.company_id, company_id))
        sources = {inv.id: inv for inv in types_query.all()}

    def _is_on_a_sale(cn: CreditNote) -> bool:
        # GSTR-1 reports outward supplies. A note against a purchase is the
        # supplier's own, which they file and which reaches us through GSTR-2B, so
        # filing it here would lower our output tax. The invoice decides, as it does
        # on the Tax Ledger: migration 20260904000001 stamped every older note
        # outward, including those against purchases. With no known invoice, the
        # note's direction is all there is to go by.
        types = {sources[item.invoice_id].voucher_type for item in cn.items if item.invoice_id in sources}
        return "sales" in types if types else (cn.direction or "outward") == "outward"

    return [
        cn for cn in notes if _is_on_a_sale(cn)
        and (include_expired or status != "active" or not _note_deadline_warnings(cn, sources))
    ]


def _note_invoices(db: Session, credit_notes: list[CreditNote], company_id: int | None = None) -> dict[int, Invoice]:
    """The invoices these notes were raised against, by id."""
    invoice_ids = {item.invoice_id for cn in credit_notes for item in cn.items if item.invoice_id}
    if not invoice_ids:
        return {}
    query = db.query(Invoice).filter(Invoice.id.in_(invoice_ids))
    if company_id is not None:
        query = query.filter(company_scope(Invoice.company_id, company_id))
    return {inv.id: inv for inv in query.all()}


def _note_deadline_warnings(cn: CreditNote, invoices_by_id: dict[int, Invoice]) -> list[str]:
    warnings = []
    for invoice_id in sorted({item.invoice_id for item in cn.items if item.invoice_id}):
        inv = invoices_by_id.get(invoice_id)
        if inv is not None and inv.voucher_type == "sales":
            warning = section34_warning(cn.credit_note_date, inv.invoice_date, inv.invoice_number or f"INV-{inv.id}")
            if warning:
                warnings.append(warning)
    return warnings


def _note_item_heads(cn: CreditNote, item: CreditNoteItem) -> tuple[float, float, float]:
    """A note line's tax as (IGST, CGST, SGST)."""
    # Items carry a single tax_amount, so split it across the heads the note
    # itself used. Apportioning the note total by item count would land the
    # wrong tax in each bucket once a note mixes GST rates.
    tax = float(item.tax_amount or 0)
    if float(cn.igst_amount or 0) > 0:
        return tax, 0.0, 0.0
    return 0.0, tax / 2, tax / 2


def _note_item_hsn(item: CreditNoteItem) -> str:
    return ((item.invoice_item.hsn_sac if item.invoice_item else None) or "").strip()


def _note_item_qty(cn: CreditNote, item: CreditNoteItem) -> float:
    """The quantity a note line takes off Table 12."""
    # Only a return brings goods back. A discount or an adjustment lowers the
    # value of what was sold, and its line quantity is a placeholder.
    return float(item.quantity or 0) if cn.credit_note_type == "return" else 0.0


def _note_section(cn: CreditNote, invoices_by_id: dict[int, Invoice], company_pos: str) -> tuple[str, str, str]:
    """Where a credit note is filed, as (CDNR, CDNUR or B2CS; buyer GSTIN; state)."""
    originals = [invoices_by_id[item.invoice_id] for item in cn.items if item.invoice_id in invoices_by_id]
    original = originals[0] if originals else None
    ctin = (original.ledger_gst or "").strip().upper() if original else ""
    pos = invoice_filing_pos(original, company_pos) if original else company_pos
    if ctin and GSTIN_REGEX.fullmatch(ctin):
        return "CDNR", ctin, pos
    # An unregistered note goes in CDNUR only when it belongs with a B2CL invoice.
    # The rest reduce their B2CS row, because CDNUR takes no B2CS type. Its invoices
    # decide: several small ones in B2CS can add up to a note over the limit.
    large = (
        any(is_b2cl_invoice(inv, company_pos) for inv in originals)
        if originals
        else float(cn.total_amount or 0) > b2cl_limit(cn.credit_note_date)
    )
    return ("CDNUR" if is_interstate_pos(pos, company_pos) and large else "B2CS"), "", pos


def _tax_heads_error(igst: float, cgst: float, sgst: float, pos: str, company_pos: str) -> str | None:
    """Why this tax cannot be filed under this place of supply, or None."""
    if company_pos == "00":
        return None
    if is_interstate_pos(pos, company_pos):
        if cgst + sgst > 0:
            return f"CGST/SGST charged, but the place of supply ({pos}) is another state, which needs IGST"
    elif igst > 0:
        return f"IGST charged, but the place of supply ({pos}) is the seller's own state, which needs CGST/SGST"
    return None


def _is_zero_value_invoice(inv: Invoice) -> bool:
    """A real invoice that charges nothing, such as a 100% discount.

    It has a number, so Table 13 counts it, but no value for any other table.
    """
    if inv.taxable_amount is None:
        return False
    amounts = [inv.taxable_amount, inv.total_tax_amount, inv.total_amount]
    for item in inv.items:
        amounts += [item.taxable_amount, item.tax_amount]
    return all(float(amount or 0) == 0 for amount in amounts)


def _is_zero_value_note(cn: CreditNote) -> bool:
    """A note with nothing left to credit. Like a zero-value invoice, only Table 13 sees it."""
    return all(
        float(amount or 0) == 0
        for amount in (cn.taxable_amount, cn.cgst_amount, cn.sgst_amount, cn.igst_amount, cn.total_amount)
    )


def _filed_sales(invoices: list[Invoice]) -> list[Invoice]:
    """The sales that carry a value into the GSTR-1 tables."""
    return [inv for inv in invoices if inv.voucher_type == "sales" and not _is_zero_value_invoice(inv)]


def _invoice_filing_errors(inv: Invoice, company_gstin: str | None, company_pos: str) -> list[tuple[str, str]]:
    """What stops a sales invoice being filed, as (field, message), beyond its GSTIN and lines."""
    errors: list[tuple[str, str]] = []
    if inv.taxable_amount is None or float(inv.taxable_amount) <= 0:
        errors.append(("Taxable Value", "Missing or zero taxable value"))

    # Tax calculation checks: CGST+SGST or IGST
    total_item_tax = sum(
        (float(item.cgst_amount or 0) + float(item.sgst_amount or 0) + float(item.igst_amount or 0))
        for item in inv.items
    )
    expected_tax = float(inv.total_tax_amount or 0)
    if total_item_tax > 0 and abs(total_item_tax - expected_tax) > 0.01:
        errors.append((
            "Tax Calculation",
            f"Item tax sum ({total_item_tax:.2f}) ≠ invoice tax total ({expected_tax:.2f})",
        ))

    ctin = (inv.ledger_gst or "").strip().upper()
    if needs_place_of_supply(inv):
        errors.append((
            "Place of Supply",
            f"The buyer's GSTIN {ctin} starts with a code that isn't a state. Edit the invoice and choose a place of supply",
        ))
    else:
        heads_error = _tax_heads_error(
            float(inv.igst_amount or 0), float(inv.cgst_amount or 0), float(inv.sgst_amount or 0),
            invoice_filing_pos(inv, company_pos), company_pos,
        )
        if heads_error:
            errors.append(("Place of Supply", heads_error))

    if ctin and ctin == (company_gstin or "").strip().upper():
        errors.append(("GSTIN", "The buyer's GSTIN is your own, and a sale to yourself is not a B2B supply"))
    return errors


def _note_line_fix(cn_num: str, item: CreditNoteItem, invoices_by_id: dict[int, Invoice], change: str) -> str:
    """How to repair the invoice line behind a note, which the note itself stops being edited."""
    original = invoices_by_id.get(item.invoice_id)
    inv_num = (original.invoice_number or f"INV-{original.id}") if original else "the original invoice"
    return (
        f"The line is on {inv_num}, which can't be edited while this note is against it. "
        f"Cancel credit note {cn_num}, edit {inv_num} to {change}, "
        "then raise the note again with the same date (it takes a new number)"
    )


def _buyer_gstin_filing_error(gstin: str | None) -> str | None:
    problem = gstin_problem(gstin)
    if problem is None:
        return None
    return (
        f"Invalid GSTIN '{gstin.strip().upper()}': {problem}. "
        "Correct the customer's GSTIN on the ledger, then save this invoice again"
    )


def _note_filing_errors(cn: CreditNote, invoices_by_id: dict[int, Invoice], company_pos: str) -> list[tuple[str, str]]:
    """What stops an outward credit note being filed, as (field, message)."""
    errors: list[tuple[str, str]] = []
    cn_num = cn.credit_note_number or f"CN-{cn.id}"
    if not is_gstr1_document_number(cn_num):
        errors.append(("Credit Note Number", f"GSTR-1 needs a number of {GSTR1_DOCUMENT_NUMBER_RULE}"))

    # Only its number reaches the file, so nothing else on it can block one.
    if _is_zero_value_note(cn) or _note_deadline_warnings(cn, invoices_by_id):
        return errors

    for item in cn.items:
        hsn_error = _validate_hsn(_note_item_hsn(item))
        if hsn_error:
            errors.append((
                f"HSN (item #{item.id})",
                f"{hsn_error}, which Table 12 needs. {_note_line_fix(cn_num, item, invoices_by_id, 'correct the HSN')}",
            ))
        if not is_gst_rate_slab(item.gst_rate):
            errors.append((
                f"GST Rate (item #{item.id})",
                f"{float(item.gst_rate or 0):g}% is not a GST rate. "
                f"{_note_line_fix(cn_num, item, invoices_by_id, 'correct the rate')}",
            ))

    originals = {item.invoice_id: invoices_by_id.get(item.invoice_id) for item in cn.items if item.invoice_id}
    for original in originals.values():
        ctin = ((original.ledger_gst if original else None) or "").strip().upper()
        problem = gstin_problem(ctin)
        if problem:
            errors.append((
                "GSTIN",
                f"Invoice {original.invoice_number} has an invalid buyer GSTIN '{ctin}': {problem}. "
                f"Cancel credit note {cn_num}, correct the customer's GSTIN on the ledger, "
                "save the original invoice again, then raise the note again with the same date "
                "(it takes a new number)",
            ))

    without_state = [inv for inv in originals.values() if inv and needs_place_of_supply(inv)]
    if without_state:
        errors.append((
            "Place of Supply",
            f"Invoice {without_state[0].invoice_number} has no place of supply, and its buyer's GSTIN starts "
            "with a code that isn't a state. Cancel this note, edit the invoice to choose one, and raise the "
            "note again with the same date",
        ))
        return errors

    _, _, pos = _note_section(cn, invoices_by_id, company_pos)
    heads_error = _tax_heads_error(
        float(cn.igst_amount or 0), float(cn.cgst_amount or 0), float(cn.sgst_amount or 0), pos, company_pos,
    )
    if heads_error:
        errors.append(("Place of Supply", heads_error))
    return errors


def _strip_empty(value):
    """Drop blanks at every level, which the portal rejects. Zero is a value."""
    if isinstance(value, list):
        stripped = [s for s in (_strip_empty(v) for v in value) if s is not None]
        return stripped or None
    if isinstance(value, dict):
        stripped = {k: s for k, s in ((k, _strip_empty(v)) for k, v in value.items()) if s is not None}
        return stripped or None
    return None if value is None or value == "" else value


def _hsn_desc(value: str | None, hsn: str) -> str:
    """A Table 12 description: single line, at most 30 characters."""
    # Item descriptions are free text and routinely hold newlines and serial
    # number lists, both of which the portal rejects or silently truncates.
    text = " ".join((value or "").split())
    return text[:HSN_DESC_LIMIT].strip() or hsn


def _joined_hsns(codes) -> str:
    """The distinct HSN/SAC codes of a document, in first-seen order, comma-separated."""
    return ", ".join(dict.fromkeys(code.strip() for code in codes if code and code.strip()))


def _doc_number_sort_key(number: str) -> tuple[list[int | str], str]:
    """Natural sort key for a document number: digit runs compare as integers."""
    # A counter can outgrow its zero padding (INV-999 -> INV-1000), so a plain
    # text sort would put INV-1000 before INV-999. re.split with a capture group
    # alternates text and digit parts, so the parts line up between numbers.
    parts = [int(p) if p.isdigit() else p.casefold() for p in re.split(r"(\d+)", number)]
    return parts, number


def _doc_range(numbers: list[str], num: int = 1, cancelled: frozenset[str] = frozenset()) -> dict | None:
    """A Table 13 (documents issued) row: first and last number in issue order."""
    nums = sorted((n for n in numbers if n), key=_doc_number_sort_key)
    if not nums:
        return None
    cancel = sum(1 for n in nums if n in cancelled)
    return {
        "num": num,
        "from": nums[0],
        "to": nums[-1],
        "totnum": len(nums),
        "cancel": cancel,
        "net_issue": len(nums) - cancel,
    }


def _counter_position(number: list[str], other: list[str]) -> int | None:
    """Which digit run differs between two split numbers, if they differ in exactly one."""
    if len(number) != len(other):
        return None
    differing = [i for i, (a, b) in enumerate(zip(number, other)) if a != b]
    if len(differing) == 1 and number[differing[0]].isdigit() and other[differing[0]].isdigit():
        return differing[0]
    return None


def _doc_ranges(numbers: list[str], cancelled: frozenset[str] = frozenset()) -> list[dict]:
    """Table 13 rows, one per number series, so a range never spans two of them."""
    # Two numbers share a series when one run of digits, the counter, is all that
    # differs. Which run that is depends on the format: a suffix can hold a year.
    series: list[dict] = []
    for number in sorted((n for n in numbers if n), key=_doc_number_sort_key):
        parts = re.split(r"(\d+)", number)
        for group in series:
            position = _counter_position(group["first"], parts)
            if position is not None and group["counter"] in (None, position):
                group["counter"] = position
                group["numbers"].append(number)
                break
        else:
            series.append({"first": parts, "counter": None, "numbers": [number]})
    return [
        _doc_range(group["numbers"], num, cancelled)
        for num, group in enumerate(series, start=1)
    ]


def _validate_hsn(hsn: str | None) -> str | None:
    """Validate HSN/SAC code. Returns error message or None."""
    if not hsn or not hsn.strip():
        return "Missing HSN"
    hsn = hsn.strip()
    if not HSN_SAC_REGEX.fullmatch(hsn):
        if hsn.isdigit():
            return f"HSN {hsn} has {len(hsn)} digits — GST accepts 4, 6 or 8 only"
        return f"Invalid HSN: {hsn}"
    return None


def _round_amount(value: float) -> float:
    """Two decimals, without the -0.0 that rounding a tiny negative leaves behind."""
    return round(value, 2) + 0.0


def _b2cs_rows(
    sales: list[Invoice],
    credit_notes: list[CreditNote],
    invoices_by_id: dict[int, Invoice],
    company_pos: str,
) -> list[dict]:
    """Table 7 rows by (POS, rate, supply type), net of the notes that reduce them.

    A row can go negative when a period's notes outweigh its sales, and one they
    exactly cancel has nothing to report.
    """
    by_key: dict[tuple[str, float, str], dict] = {}

    def add(pos: str, rate: float, txval: float, iamt: float, camt: float, samt: float) -> None:
        sply_ty = "INTER" if is_interstate_pos(pos, company_pos) else "INTRA"
        agg = by_key.setdefault((pos, rate, sply_ty), {"txval": 0.0, "iamt": 0.0, "camt": 0.0, "samt": 0.0})
        agg["txval"] += txval
        agg["iamt"] += iamt
        agg["camt"] += camt
        agg["samt"] += samt

    for inv in sales:
        if gstr1_section(inv, company_pos) != "B2CS":
            continue
        for item in inv.items:
            add(
                invoice_filing_pos(inv, company_pos),
                float(item.gst_rate or 0),
                float(item.taxable_amount or 0),
                float(item.igst_amount or 0),
                float(item.cgst_amount or 0),
                float(item.sgst_amount or 0),
            )

    for cn in credit_notes:
        section, _, pos = _note_section(cn, invoices_by_id, company_pos)
        if section != "B2CS":
            continue
        for item in cn.items or []:
            iamt, camt, samt = _note_item_heads(cn, item)
            add(pos, float(item.gst_rate or 0), -float(item.taxable_amount or 0), -iamt, -camt, -samt)

    rows: list[dict] = []
    for (pos, rate, sply_ty), data in by_key.items():
        row = {
            "sply_ty": sply_ty,
            "pos": pos,
            "typ": "OE",  # OE = supplies other than through an e-commerce operator
            "rt": rate,
            "txval": _round_amount(data["txval"]),
            "iamt": _round_amount(data["iamt"]),
            "camt": _round_amount(data["camt"]),
            "samt": _round_amount(data["samt"]),
            "csamt": 0.0,
        }
        if any(row[amount] for amount in ("txval", "iamt", "camt", "samt")):
            rows.append(row)
    return rows


def _hsn_off_gst_list(hsn: str | None) -> str | None:
    """A well-formed code GSTN's master doesn't have, for the validate step only.

    Our copy of the master can lag GSTN's, so this must not reach the export
    checks: skipping validation is the way past a code that is newer than our copy.
    """
    code = (hsn or "").strip()
    if _validate_hsn(code) or is_known_hsn_sac(code):
        return None
    return f"HSN {code} is not on GST's HSN/SAC list — the portal rejects it"


def _hsn_section(
    db: Session,
    sales: list[Invoice],
    credit_notes: list[CreditNote],
    invoices_by_id: dict[int, Invoice],
    to_date: date,
) -> dict[str, list[dict]]:
    """Table 12, by (HSN, rate, UQC), net of credit notes whichever period the invoice fell in."""
    # The unit lives on the product master, not on the invoice line.
    product_ids = {item.product_id for inv in sales for item in inv.items if item.product_id}
    product_ids |= {item.product_id for cn in credit_notes for item in cn.items if item.product_id}
    units_by_product: dict[int, str] = {}
    names_by_product: dict[int, str] = {}
    if product_ids:
        for pid, unit, name in db.query(Product.id, Product.unit, Product.name).filter(Product.id.in_(product_ids)).all():
            units_by_product[pid] = unit
            names_by_product[pid] = name or ""

    b2b_map: dict[tuple[str, float, str], dict] = {}
    b2c_map: dict[tuple[str, float, str], dict] = {}

    def row_for(target: dict, hsn: str, rate: float, product_id: int | None) -> dict:
        uqc = hsn_uqc(hsn, units_by_product.get(product_id))
        return target.setdefault((hsn, rate, uqc), {"qty": 0.0, "txval": 0.0, "iamt": 0.0, "camt": 0.0, "samt": 0.0, "desc": ""})

    for inv in sales:
        target = b2b_map if (inv.ledger_gst and inv.ledger_gst.strip()) else b2c_map
        for item in inv.items:
            agg = row_for(target, (item.hsn_sac or "").strip(), float(item.gst_rate or 0), item.product_id)
            agg["qty"] += float(item.quantity or 0)
            agg["txval"] += float(item.taxable_amount or 0)
            agg["iamt"] += float(item.igst_amount or 0)
            agg["camt"] += float(item.cgst_amount or 0)
            agg["samt"] += float(item.sgst_amount or 0)
            # Carry the first non-empty item description as the HSN desc; a
            # line with none falls back to its product's name (not the HSN).
            if not agg["desc"]:
                agg["desc"] = (item.description or "").strip() or names_by_product.get(item.product_id, "").strip()

    for cn in credit_notes:
        for item in cn.items:
            # A return against a zero-value invoice: the sale isn't here, so
            # neither is taking its quantity back.
            if not float(item.taxable_amount or 0) and not float(item.tax_amount or 0):
                continue
            original = invoices_by_id.get(item.invoice_id)
            target = b2b_map if (original and original.ledger_gst and original.ledger_gst.strip()) else b2c_map
            agg = row_for(target, _note_item_hsn(item), float(item.gst_rate or 0), item.product_id)
            iamt, camt, samt = _note_item_heads(cn, item)
            agg["qty"] -= _note_item_qty(cn, item)
            agg["txval"] -= float(item.taxable_amount or 0)
            agg["iamt"] -= iamt
            agg["camt"] -= camt
            agg["samt"] -= samt
            if not agg["desc"]:
                original_line = (item.invoice_item.description or "").strip() if item.invoice_item else ""
                agg["desc"] = original_line or names_by_product.get(item.product_id, "").strip()

    def rows_of(hsn_map: dict[tuple[str, float, str], dict]) -> list[dict]:
        rows: list[dict] = []
        for (hsn, rate, uqc), data in sorted(hsn_map.items()):
            is_service = hsn.startswith("99")
            row = {
                "hsn_sc": hsn,
                # Either hsn_sc or desc must be present (RET191194).
                "desc": _hsn_desc(data.get("desc"), hsn),
                "num": len(rows) + 1,
                "uqc": uqc,
                "rt": rate,
                "qty": 0.0 if is_service else _round_amount(data["qty"]),
                "txval": _round_amount(data["txval"]),
                "iamt": _round_amount(data["iamt"]),
                "camt": _round_amount(data["camt"]),
                "samt": _round_amount(data["samt"]),
                "csamt": 0.0,
            }
            # Sold and fully returned in one period leaves nothing to report.
            if any(row[amount] for amount in ("qty", "txval", "iamt", "camt", "samt")):
                rows.append(row)
        return rows

    # Table 12 has been split into B2B and B2C lists since the May 2025 return.
    if (to_date.year, to_date.month) >= (2025, 5):
        return {"hsn_b2b": rows_of(b2b_map), "hsn_b2c": rows_of(b2c_map)}
    merged = {key: dict(data) for key, data in b2b_map.items()}
    for key, data in b2c_map.items():
        row = merged.get(key)
        if row is None:
            merged[key] = dict(data)
            continue
        for amount in ("qty", "txval", "iamt", "camt", "samt"):
            row[amount] += data[amount]
        row["desc"] = row["desc"] or data["desc"]
    return {"data": rows_of(merged)}


def _negative_row_warnings(b2cs_rows: list[dict], hsn_section: dict[str, list[dict]]) -> list[Gstr1ValidationError]:
    """A warning for each row in the file that a period's credit notes took below zero."""
    advice = "Credit notes outweigh this period's sales there, and the portal may refuse a negative row. Check it before filing."
    warnings: list[Gstr1ValidationError] = []
    for row in b2cs_rows:
        if min(row["txval"], row["iamt"], row["camt"], row["samt"]) < 0:
            warnings.append(Gstr1ValidationError(
                invoice_number="", field="B2CS", severity="warning",
                message=f"The row for state {row['pos']} at {row['rt']:g}% is negative (taxable {row['txval']:.2f}). {advice}",
            ))
    for rows in hsn_section.values():
        for row in rows:
            if min(row["qty"], row["txval"], row["iamt"], row["camt"], row["samt"]) < 0:
                warnings.append(Gstr1ValidationError(
                    invoice_number="", field="HSN summary", severity="warning",
                    message=(
                        f"The row for HSN {row['hsn_sc']} at {row['rt']:g}% is negative "
                        f"(quantity {row['qty']:g}, taxable {row['txval']:.2f}). {advice}"
                    ),
                ))
    return warnings


def _zero_rate_sales(sales: list[Invoice]) -> tuple[int, float]:
    """How many invoices have lines at 0%, and the taxable value of those lines."""
    count = 0
    value = 0.0
    for inv in sales:
        lines = [item for item in inv.items if float(item.gst_rate or 0) == 0]
        if lines:
            count += 1
            value += sum(float(item.taxable_amount or 0) for item in lines)
    return count, round(value, 2)


def _company_gstin_error(company_gstin: str | None) -> str | None:
    """The company-level prerequisite shared by validation and JSON export."""
    if not company_gstin or not company_gstin.strip():
        return "Company GSTIN is required to generate GSTR-1 export. Please set your company GSTIN in Settings."
    if not GSTIN_REGEX.fullmatch(company_gstin.strip().upper()):
        return f"Company GSTIN '{company_gstin}' is invalid. Please set a valid 15-character GSTIN in Settings."
    if _derive_place_of_supply(company_gstin) == "00":
        return "Cannot determine Place of Supply from company GSTIN. Please set a valid company GSTIN in Settings."
    return None


def _validate_gstr1_export(
    db: Session,
    company_gstin: str | None,
    invoices: list[Invoice],
    credit_notes: list[CreditNote] = (),
    invoices_by_id: dict[int, Invoice] | None = None,
) -> list[str]:
    """Validate GSTR-1 data before JSON/CSV export.

    Returns a list of error messages. If empty, validation passed.
    """
    errors: list[str] = []

    company_error = _company_gstin_error(company_gstin)
    if company_error:
        errors.append(company_error)
    company_pos = _derive_place_of_supply(company_gstin)

    # Check each invoice
    seen_numbers: set[str] = set()
    for inv in invoices:
        if inv.voucher_type != "sales":
            continue

        inv_num = inv.invoice_number or f"INV-{inv.id}"
        ctin = (inv.ledger_gst or "").strip().upper()

        # Check for duplicate invoice numbers
        if inv_num in seen_numbers:
            errors.append(f"Invoice {inv_num}: Duplicate invoice number detected.")
        else:
            seen_numbers.add(inv_num)

        if not is_gstr1_document_number(inv_num):
            errors.append(f"Invoice {inv_num}: GSTR-1 needs a number of {GSTR1_DOCUMENT_NUMBER_RULE}.")

        # Only its number reaches the file, so nothing else on it can block one.
        if _is_zero_value_invoice(inv):
            continue

        # Match the state-code and check-digit checks used by GSTR-3B.
        gstin_error = _buyer_gstin_filing_error(ctin)
        if gstin_error:
            errors.append(f"Invoice {inv_num}: {gstin_error}.")

        # Check for HSN codes. A malformed code is as fatal as a missing one —
        # the portal drops the whole HSN summary over a single bad row.
        missing_hsn = [item for item in inv.items if not item.hsn_sac or not item.hsn_sac.strip()]
        if missing_hsn:
            item_ids = ", ".join(str(item.id) for item in missing_hsn)
            errors.append(f"Invoice {inv_num}: Missing HSN/SAC code for item(s) #{item_ids}.")
        for item in inv.items:
            hsn = (item.hsn_sac or "").strip()
            if hsn and not HSN_SAC_REGEX.fullmatch(hsn):
                errors.append(
                    f"Invoice {inv_num}: HSN/SAC '{hsn}' on item #{item.id} is not a valid "
                    f"4, 6 or 8 digit code."
                )
            if not is_gst_rate_slab(item.gst_rate):
                errors.append(
                    f"Invoice {inv_num}: {float(item.gst_rate or 0):g}% on item #{item.id} is not a GST rate."
                )

        for _, message in _invoice_filing_errors(inv, company_gstin, company_pos):
            errors.append(f"Invoice {inv_num}: {message}.")

    for cn in credit_notes:
        cn_num = cn.credit_note_number or f"CN-{cn.id}"
        for _, message in _note_filing_errors(cn, invoices_by_id or {}, company_pos):
            errors.append(f"Credit note {cn_num}: {message}.")

    return errors


def _gstr1_invoice_query(db: Session, from_date: date, to_date: date, company_id: int | None):
    """Return active invoices in the date range with items eagerly loaded."""
    period_start = datetime.combine(from_date, time.min)
    period_end = datetime.combine(to_date, time.max)
    query = (
        db.query(Invoice)
        .options(joinedload(Invoice.items))
        .filter(Invoice.status == "active")
        .filter(Invoice.invoice_date >= period_start)
        .filter(Invoice.invoice_date <= period_end)
    )
    if company_id is not None:
        query = query.filter(company_scope(Invoice.company_id, company_id))
    return query.order_by(Invoice.invoice_date.asc()).all()


def _gstr1_cancelled_credit_note_numbers(
    db: Session, from_date: date, to_date: date, company_id: int | None
) -> list[str]:
    """Numbers of the credit notes on our sales cancelled in the range, which Table 13 still counts."""
    return [
        cn.credit_note_number
        for cn in _gstr1_credit_notes(db, from_date, to_date, company_id, status="cancelled")
        if cn.credit_note_number
    ]


def _gstr1_cancelled_numbers(db: Session, from_date: date, to_date: date, company_id: int | None) -> list[str]:
    """Numbers of the sales invoices cancelled in the range, which Table 13 still counts."""
    query = (
        db.query(Invoice.invoice_number)
        .filter(Invoice.status == "cancelled")
        .filter(Invoice.voucher_type == "sales")
        .filter(Invoice.invoice_date >= datetime.combine(from_date, time.min))
        .filter(Invoice.invoice_date <= datetime.combine(to_date, time.max))
    )
    if company_id is not None:
        query = query.filter(company_scope(Invoice.company_id, company_id))
    return [number for (number,) in query.all() if number]


def _table13_cancelled(numbers: list[str]) -> list[str]:
    """The cancelled numbers Table 13 reports. GSTR-1 can't take the others, so the
    export leaves them out (validate warns about each), and the summary must too."""
    return [number for number in numbers if is_gstr1_document_number(number)]


@router.get("/tax-ledger/gstr1/validate", response_model=Gstr1ValidationResult)
def gstr1_validate(
    from_date: date = Query(...),
    to_date: date = Query(...),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Validate GSTR-1 data for the given period."""
    company_id = getattr(active_company, "id", None)
    if from_date > to_date:
        raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    invoices = _gstr1_invoice_query(db, from_date, to_date, company_id)
    # GSTR-1 reports outward supplies only. Purchase invoices are reported
    # through the inward-supply workflow and must not block this filing.
    invoices = [inv for inv in invoices if inv.voucher_type == "sales"]
    errors: list[Gstr1ValidationError] = []
    seen_numbers: dict[str, list[int]] = {}
    company_gstin = active_company.gst if active_company else None
    company_pos = _derive_place_of_supply(company_gstin)

    # Not about any one document, so it has no number to show against it.
    company_error = _company_gstin_error(company_gstin)
    if company_error:
        errors.append(Gstr1ValidationError(
            invoice_number="", field="Company GSTIN", message=company_error, severity="error",
        ))
    period_error = _gstr1_period_error(from_date, to_date)
    if period_error:
        errors.append(Gstr1ValidationError(invoice_number="", field="Period", message=period_error, severity="error"))

    for inv in invoices:
        inv_num = inv.invoice_number or f"INV-{inv.id}"

        # Track for duplicates
        seen_numbers.setdefault(inv_num, []).append(inv.id)

        if not is_gstr1_document_number(inv_num):
            errors.append(Gstr1ValidationError(
                invoice_number=inv_num, field="Invoice Number",
                message=f"GSTR-1 needs a number of {GSTR1_DOCUMENT_NUMBER_RULE}",
                severity="error",
            ))

        # Only its number reaches the file, so nothing else on it can block one.
        if _is_zero_value_invoice(inv):
            errors.append(Gstr1ValidationError(
                invoice_number=inv_num, field="Taxable Value",
                message="Zero value, so it's counted in Table 13 (documents issued) and left out of every other table",
                severity="warning",
            ))
            continue

        # GSTIN validation. A missing buyer GSTIN is a legitimate B2C supply
        # (filed under B2CS/B2CL), so it is a warning — not a blocking error.
        # A present-but-invalid GSTIN is a real error that must be fixed.
        ledger_gst = (inv.ledger_gst or "").strip().upper()
        gstin_error = _buyer_gstin_filing_error(ledger_gst)
        if not ledger_gst:
            errors.append(Gstr1ValidationError(
                invoice_number=inv_num, field="GSTIN",
                message="No GSTIN — will be filed as B2C (B2CS/B2CL)", severity="warning",
            ))
        elif gstin_error:
            errors.append(Gstr1ValidationError(
                invoice_number=inv_num, field="GSTIN",
                message=gstin_error, severity="error",
            ))

        # HSN checks
        for item in inv.items:
            hsn_err = _validate_hsn(item.hsn_sac)
            if hsn_err:
                errors.append(Gstr1ValidationError(
                    invoice_number=inv_num,
                    field=f"HSN (item #{item.id})",
                    message=hsn_err,
                    severity="error",
                ))

            off_list = _hsn_off_gst_list(item.hsn_sac)
            if off_list:
                errors.append(Gstr1ValidationError(
                    invoice_number=inv_num,
                    field=f"HSN (item #{item.id})",
                    # The line keeps its own copy of the code, so fixing the product isn't enough.
                    message=f"{off_list}. Correct it on the product, then save this invoice again",
                    severity="error",
                ))

            # Table 12 takes the rate verbatim and accepts only the GST slabs,
            # so a rate like 17.99 gets the whole HSN summary rejected.
            if not is_gst_rate_slab(item.gst_rate):
                errors.append(Gstr1ValidationError(
                    invoice_number=inv_num,
                    field=f"GST Rate (item #{item.id})",
                    message=f"{float(item.gst_rate or 0):g}% is not a GST slab — the portal rejects the HSN summary",
                    severity="error",
                ))

        for field, message in _invoice_filing_errors(inv, company_gstin, company_pos):
            errors.append(Gstr1ValidationError(invoice_number=inv_num, field=field, message=message, severity="error"))

        # Place of supply (derived from company GST)
        pos = _derive_place_of_supply(inv.company_gst)
        if pos == "00":
            errors.append(Gstr1ValidationError(
                invoice_number=inv_num, field="Place of Supply",
                message="Cannot determine Place of Supply from company GSTIN",
                severity="warning",
            ))

    # Duplicate invoice numbers
    for num, ids in seen_numbers.items():
        if len(ids) > 1:
            errors.append(Gstr1ValidationError(
                invoice_number=num, field="Invoice Number",
                message=f"Duplicate invoice number: {num}", severity="error",
            ))

    credit_notes = _gstr1_credit_notes(db, from_date, to_date, company_id, include_expired=True)
    invoices_by_id = _note_invoices(db, credit_notes, company_id)
    for cn in credit_notes:
        cn_num = cn.credit_note_number or f"CN-{cn.id}"
        deadline_warnings = _note_deadline_warnings(cn, invoices_by_id)
        for message in deadline_warnings:
            errors.append(Gstr1ValidationError(
                invoice_number=cn_num, field="Section 34 deadline", message=message, severity="warning",
            ))
        for field, message in _note_filing_errors(cn, invoices_by_id, company_pos):
            errors.append(Gstr1ValidationError(invoice_number=cn_num, field=field, message=message, severity="error"))
        if not _is_zero_value_note(cn) and not deadline_warnings:
            for item in cn.items:
                off_list = _hsn_off_gst_list(_note_item_hsn(item))
                if off_list:
                    errors.append(Gstr1ValidationError(
                        invoice_number=cn_num,
                        field=f"HSN (item #{item.id})",
                        message=f"{off_list}. {_note_line_fix(cn_num, item, invoices_by_id, 'correct the HSN')}",
                        severity="error",
                    ))

    # Cancelled, so it cannot be fixed and files nothing, but Table 13 cannot take it.
    for number in _gstr1_cancelled_numbers(db, from_date, to_date, company_id):
        if not is_gstr1_document_number(number):
            errors.append(Gstr1ValidationError(
                invoice_number=number, field="Invoice Number",
                message=f"Cancelled, and left out of Table 13: GSTR-1 needs a number of {GSTR1_DOCUMENT_NUMBER_RULE}",
                severity="warning",
            ))
    for number in _gstr1_cancelled_credit_note_numbers(db, from_date, to_date, company_id):
        if not is_gstr1_document_number(number):
            errors.append(Gstr1ValidationError(
                invoice_number=number, field="Credit Note Number",
                message=f"Cancelled, and left out of Table 13: GSTR-1 needs a number of {GSTR1_DOCUMENT_NUMBER_RULE}",
                severity="warning",
            ))

    filed_sales = _filed_sales(invoices)
    zero_rate_count, zero_rate_value = _zero_rate_sales(filed_sales)
    if zero_rate_count:
        errors.append(Gstr1ValidationError(
            invoice_number="", field="0% sales", severity="warning",
            message=(
                f"{zero_rate_count} invoice(s) have {zero_rate_value:,.2f} of sales at 0%. The file reports them "
                "at rate 0 in B2B, B2CL or B2CS, as taxable supplies. If any are nil-rated, exempt or non-GST "
                "(Table 8), or zero-rated (Table 6), this file doesn't include those tables, so check with your "
                "accountant and correct them on the portal."
            ),
        ))

    credit_notes = [cn for cn in credit_notes if not _note_deadline_warnings(cn, invoices_by_id)]
    errors.extend(_negative_row_warnings(
        _b2cs_rows(filed_sales, credit_notes, invoices_by_id, company_pos),
        _hsn_section(db, filed_sales, credit_notes, invoices_by_id, to_date),
    ))

    invalid_set = {e.invoice_number for e in errors if e.severity == "error"} & seen_numbers.keys()
    return Gstr1ValidationResult(
        status="invalid" if any(e.severity == "error" for e in errors) else "valid",
        errors=errors,
        total_invoices=len(invoices),
        valid_invoices=len(invoices) - len(invalid_set),
        invalid_invoices=len(invalid_set),
    )


@router.get("/tax-ledger/gstr1/summary", response_model=Gstr1Summary)
def gstr1_summary(
    from_date: date = Query(...),
    to_date: date = Query(...),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """GSTR-1 filing summary."""
    company_id = getattr(active_company, "id", None)
    if from_date > to_date:
        raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    invoices = _gstr1_invoice_query(db, from_date, to_date, company_id)
    company_gstin = active_company.gst if active_company else None
    company_pos = _derive_place_of_supply(company_gstin)

    b2b = Gstr1CategorySummary()
    b2cl = Gstr1CategorySummary()
    b2cs = Gstr1CategorySummary()
    nil_rated = Gstr1CategorySummary()
    exempt = Gstr1CategorySummary()

    issued_credit_notes = _gstr1_credit_notes(db, from_date, to_date, company_id, include_expired=True)
    invoices_by_id = _note_invoices(db, issued_credit_notes, company_id)
    credit_notes = [cn for cn in issued_credit_notes if not _note_deadline_warnings(cn, invoices_by_id)]

    cn_summary = Gstr1CategorySummary()
    # Kept so the response shape stays stable; no document here raises a
    # liability, so the debit note bucket always stays empty.
    dn_summary = Gstr1CategorySummary()

    for inv in invoices:
        taxable = float(inv.taxable_amount or 0)
        cgst = float(inv.cgst_amount or 0)
        sgst = float(inv.sgst_amount or 0)
        igst = float(inv.igst_amount or 0)

        if inv.voucher_type != "sales" or _is_zero_value_invoice(inv):
            continue

        section = gstr1_section(inv, company_pos)
        if section == "B2B":
            b2b.invoice_count += 1
            b2b.taxable_value += taxable
            b2b.cgst += cgst
            b2b.sgst += sgst
            b2b.igst += igst
            b2b.total_tax += cgst + sgst + igst
        elif section == "B2CL":
            b2cl.invoice_count += 1
            b2cl.taxable_value += taxable
            b2cl.cgst += cgst
            b2cl.sgst += sgst
            b2cl.igst += igst
            b2cl.total_tax += cgst + sgst + igst
        elif taxable > 0:
            if cgst + sgst + igst == 0:
                nil_rated.invoice_count += 1
                nil_rated.taxable_value += taxable
            else:
                b2cs.invoice_count += 1
                b2cs.taxable_value += taxable
                b2cs.cgst += cgst
                b2cs.sgst += sgst
                b2cs.igst += igst
                b2cs.total_tax += cgst + sgst + igst

    for cn in credit_notes:
        cn_taxable = float(cn.taxable_amount or 0)
        cn_cgst = float(cn.cgst_amount or 0)
        cn_sgst = float(cn.sgst_amount or 0)
        cn_igst = float(cn.igst_amount or 0)
        # Discount and adjustment notes are credit notes too — every one of them
        # lowers the liability, so they all belong in the credit note bucket.
        cn_summary.invoice_count += 1
        cn_summary.taxable_value += cn_taxable
        cn_summary.cgst += cn_cgst
        cn_summary.sgst += cn_sgst
        cn_summary.igst += cn_igst
        cn_summary.total_tax += cn_cgst + cn_sgst + cn_igst

    # Use the exported Table 12 rows so units, rates and buyer categories agree.
    filed_sales = _filed_sales(invoices)
    hsn_section = _hsn_section(db, filed_sales, credit_notes, invoices_by_id, to_date)
    hsn_items: list[Gstr1HsnSummaryItem] = []
    for section, rows in hsn_section.items():
        category = {"hsn_b2b": "B2B", "hsn_b2c": "B2C", "data": None}[section]
        for row in rows:
            hsn_items.append(Gstr1HsnSummaryItem(
                hsn_code=row["hsn_sc"],
                description=row["desc"],
                uqc=row["uqc"],
                gst_rate=row["rt"],
                category=category,
                quantity=row["qty"],
                taxable_value=row["txval"],
                cgst=row["camt"],
                sgst=row["samt"],
                igst=row["iamt"],
                total_tax=_round_amount(row["camt"] + row["samt"] + row["iamt"]),
            ))

    total_sales = sum(1 for inv in invoices if inv.voucher_type == "sales")
    zero_rate_invoices, zero_rate_value = _zero_rate_sales(filed_sales)
    doc_summary = Gstr1DocSummary(
        total_invoices=total_sales,
        total_credit_notes=len(issued_credit_notes),
        total_debit_notes=0,
        cancelled_invoices=len(_table13_cancelled(_gstr1_cancelled_numbers(db, from_date, to_date, company_id))),
        cancelled_credit_notes=len(
            _table13_cancelled(_gstr1_cancelled_credit_note_numbers(db, from_date, to_date, company_id))
        ),
    )

    return Gstr1Summary(
        from_date=from_date,
        to_date=to_date,
        gstin=company_gstin,
        b2b=b2b,
        b2cl=b2cl,
        b2cs=b2cs,
        credit_notes=cn_summary,
        debit_notes=dn_summary,
        nil_rated=nil_rated,
        exempt=exempt,
        zero_rate_invoices=zero_rate_invoices,
        zero_rate_value=zero_rate_value,
        hsn_summary=hsn_items,
        doc_summary=doc_summary,
    )


@router.get("/tax-ledger/gstr1/export-json")
def gstr1_export_json(
    from_date: date = Query(...),
    to_date: date = Query(...),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Export GSTR-1 data in GSTN-compatible JSON format."""
    company_id = getattr(active_company, "id", None)
    if from_date > to_date:
        raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    period_error = _gstr1_period_error(from_date, to_date)
    if period_error:
        raise HTTPException(status_code=400, detail=period_error)

    invoices = _gstr1_invoice_query(db, from_date, to_date, company_id)
    credit_notes = _gstr1_credit_notes(db, from_date, to_date, company_id, include_expired=True)
    company_gstin = (active_company.gst or "").strip().upper() if active_company else ""

    # Validate before export
    invoices_by_id = _note_invoices(db, credit_notes, company_id)
    validation_errors = _validate_gstr1_export(db, company_gstin, invoices, credit_notes, invoices_by_id)
    if validation_errors:
        raise HTTPException(
            status_code=400,
            detail="GSTR-1 validation failed: " + "; ".join(validation_errors),
        )

    issued_credit_notes = credit_notes
    credit_notes = [cn for cn in credit_notes if not _note_deadline_warnings(cn, invoices_by_id)]
    company_pos = _derive_place_of_supply(company_gstin)
    # Filing period is MMYYYY per the GSTN schema. A quarterly return is filed
    # for the last month of its quarter.
    fp = f"{to_date.month:02d}{to_date.year}"

    def _igst_only(itms: list[dict]) -> list[dict]:
        """Item rows for a table that is interstate by definition."""
        return [
            {
                "num": itm["num"],
                "itm_det": {k: v for k, v in itm["itm_det"].items() if k not in ("camt", "samt")},
            }
            for itm in itms
        ]

    def _nested_items(records) -> list[dict]:
        """Build the nested itm_det item list used by B2B/B2CL/CDNR sections.

        Items with the same GST rate are consolidated into a single entry
        per GST portal validation rules (error RET191117).
        """
        by_rate: dict[float, dict] = {}
        for item in records:
            rate = float(item.gst_rate or 0)
            if rate not in by_rate:
                by_rate[rate] = {
                    "rt": rate,
                    "txval": 0.0,
                    "iamt": 0.0,
                    "camt": 0.0,
                    "samt": 0.0,
                    "csamt": 0.0,
                }
            by_rate[rate]["txval"] += float(item.taxable_amount or 0)
            by_rate[rate]["iamt"] += float(item.igst_amount or 0)
            by_rate[rate]["camt"] += float(item.cgst_amount or 0)
            by_rate[rate]["samt"] += float(item.sgst_amount or 0)

        itms: list[dict] = []
        for i, rate in enumerate(sorted(by_rate.keys()), start=1):
            det = by_rate[rate]
            itms.append({
                "num": i,
                "itm_det": {
                    "rt": det["rt"],
                    "txval": round(det["txval"], 2),
                    "iamt": round(det["iamt"], 2),
                    "camt": round(det["camt"], 2),
                    "samt": round(det["samt"], 2),
                    "csamt": round(det["csamt"], 2),
                },
            })
        return itms

    # A zero-value invoice reaches Table 13 and no other table.
    filed_sales = _filed_sales(invoices)

    # B2B (Table 4): grouped by customer GSTIN.
    b2b_by_ctin: dict[str, list[dict]] = {}
    for inv in filed_sales:
        if gstr1_section(inv, company_pos) != "B2B":
            continue
        ctin = inv.ledger_gst.strip().upper()
        b2b_by_ctin.setdefault(ctin, []).append({
            "inum": inv.invoice_number or f"INV-{inv.id}",
            "idt": inv.invoice_date.strftime("%d-%m-%Y") if inv.invoice_date else "",
            "val": round(float(inv.total_amount or 0), 2),
            "pos": invoice_filing_pos(inv, company_pos),
            "rchrg": "N",
            "inv_typ": "R",
            "itms": _nested_items(inv.items),
        })
    b2b_section = [{"ctin": ctin, "inv": invs} for ctin, invs in b2b_by_ctin.items()]

    # B2CL (Table 5): large interstate invoices to unregistered buyers, by POS.
    # Interstate means IGST only, so the file has no CGST/SGST here.
    b2cl_by_pos: dict[str, list[dict]] = {}
    for inv in filed_sales:
        if gstr1_section(inv, company_pos) != "B2CL":
            continue
        b2cl_by_pos.setdefault(invoice_filing_pos(inv, company_pos), []).append({
            "inum": inv.invoice_number or f"INV-{inv.id}",
            "idt": inv.invoice_date.strftime("%d-%m-%Y") if inv.invoice_date else "",
            "val": round(float(inv.total_amount or 0), 2),
            "itms": _igst_only(_nested_items(inv.items)),
        })
    b2cl_section = [{"pos": pos, "inv": invs} for pos, invs in b2cl_by_pos.items()]

    # Credit notes — registered (CDNR, Table 9B), unregistered with a B2CL invoice
    # (CDNUR), and the rest, which reduce their B2CS row.
    cdnr_by_ctin: dict[str, list[dict]] = {}
    cdnur_section: list[dict] = []
    for cn in credit_notes:
        items = cn.items or []
        # Every credit note reduces the supplier's liability, whatever the reason
        # was — return, discount or adjustment — so Table 9B always reports "C".
        # Nothing in this system issues a debit note ("D"), which would instead
        # raise the liability.
        ntty = "C"
        section, ctin, pos = _note_section(cn, invoices_by_id, company_pos)
        nt_num = cn.credit_note_number or f"CN-{cn.id}"
        nt_dt = cn.credit_note_date.strftime("%d-%m-%Y") if cn.credit_note_date else ""
        val = round(float(cn.total_amount or 0), 2)

        # Netted into its row by _b2cs_rows, or nothing to credit at all.
        if section == "B2CS" or _is_zero_value_note(cn):
            continue
        if not float(cn.total_amount or 0):  # Like a zero-value invoice: Table 13 only.
            continue

        # Consolidate items by GST rate to avoid RET191117.
        cn_by_rate: dict[float, dict] = {}
        for item in items:
            rate = float(item.gst_rate or 0)
            if rate not in cn_by_rate:
                cn_by_rate[rate] = {"rt": rate, "txval": 0.0, "iamt": 0.0, "camt": 0.0, "samt": 0.0}
            iamt, camt, samt = _note_item_heads(cn, item)
            cn_by_rate[rate]["txval"] += float(item.taxable_amount or 0)
            cn_by_rate[rate]["iamt"] += iamt
            cn_by_rate[rate]["camt"] += camt
            cn_by_rate[rate]["samt"] += samt

        itms: list[dict] = []
        for i, rate in enumerate(sorted(cn_by_rate.keys()), start=1):
            det = cn_by_rate[rate]
            itms.append({
                "num": i,
                "itm_det": {
                    "rt": det["rt"],
                    "txval": round(det["txval"], 2),
                    "iamt": round(det["iamt"], 2),
                    "camt": round(det["camt"], 2),
                    "samt": round(det["samt"], 2),
                    "csamt": 0.0,
                },
            })
        if section == "CDNR":
            cdnr_by_ctin.setdefault(ctin, []).append({
                "nt_num": nt_num,
                "nt_dt": nt_dt,
                "ntty": ntty,
                "pos": pos,
                "rchrg": "N",
                "inv_typ": "R",
                "val": val,
                "itms": itms,
            })
        else:
            cdnur_section.append({
                "typ": "B2CL",
                "nt_num": nt_num,
                "nt_dt": nt_dt,
                "ntty": ntty,
                "pos": pos,
                "val": val,
                "itms": _igst_only(itms),
            })
    cdnr_section = [{"ctin": ctin, "nt": nts} for ctin, nts in cdnr_by_ctin.items()]

    # B2CS (Table 7) and the HSN summary (Table 12), both net of credit notes.
    b2cs_section = _b2cs_rows(filed_sales, credit_notes, invoices_by_id, company_pos)
    hsn_section = _hsn_section(db, filed_sales, credit_notes, invoices_by_id, to_date)

    # Documents issued (Table 13): nature-of-document code + issued range.
    doc_det: list[dict] = []
    # Table 13 reports the invoice document series, irrespective of whether the
    # recipient is registered. Splitting one sales series into B2B and B2C
    # subsets creates overlapping ranges and incorrect document counts whenever
    # the two kinds of invoice are interleaved.
    inv_numbers = [
        inv.invoice_number or f"INV-{inv.id}"
        for inv in invoices
        if inv.voucher_type == "sales"
    ]
    # A cancelled invoice keeps its number, so it still counts as issued; only
    # net_issue leaves it out.
    cancelled_numbers = _table13_cancelled(_gstr1_cancelled_numbers(db, from_date, to_date, company_id))
    inv_ranges = _doc_ranges(inv_numbers + cancelled_numbers, frozenset(cancelled_numbers))
    if inv_ranges:  # 1 = Invoices for outward supply
        doc_det.append({"doc_num": 1, "docs": inv_ranges})
    # One credit note series covers every reason, so it is reported whole under
    # nature 5. Splitting it by credit_note_type reported part of the series as
    # a debit note series that was never issued. `credit_notes` is already
    # filtered to outward, so notes received from suppliers — which number out
    # of their own DN series — never reach this range. Like a cancelled invoice,
    # a cancelled note keeps its number and counts as issued (#800).
    cancelled_note_numbers = _table13_cancelled(
        _gstr1_cancelled_credit_note_numbers(db, from_date, to_date, company_id)
    )
    cn_ranges = _doc_ranges(
        [cn.credit_note_number or f"CN-{cn.id}" for cn in issued_credit_notes] + cancelled_note_numbers,
        frozenset(cancelled_note_numbers),
    )
    if cn_ranges:  # 5 = Credit Note
        doc_det.append({"doc_num": 5, "docs": cn_ranges})

    result: dict = _strip_empty({
        "gstin": company_gstin,
        "fp": fp,
        "b2b": b2b_section,
        "b2cl": b2cl_section,
        "b2cs": b2cs_section,
        "cdnr": cdnr_section,
        "cdnur": cdnur_section,
        "hsn": hsn_section,
        "doc_issue": {"doc_det": doc_det},
    })

    import json as _json
    json_bytes = _json.dumps(result, indent=2, default=str).encode("utf-8")
    filename = f"gstr1_{from_date}_{to_date}.json"

    from fastapi.responses import Response
    return Response(
        content=json_bytes,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/tax-ledger/gstr1/export-csv")
def gstr1_export_csv(
    from_date: date = Query(...),
    to_date: date = Query(...),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Export GSTR-1 data as CSV for review and reconciliation."""
    company_id = getattr(active_company, "id", None)
    if from_date > to_date:
        raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    invoices = _gstr1_invoice_query(db, from_date, to_date, company_id)
    company_gstin = (active_company.gst or "").strip().upper() if active_company else ""

    # Validate company GSTIN
    if not company_gstin:
        raise HTTPException(
            status_code=400,
            detail="Company GSTIN is required to generate GSTR-1 CSV. Please set your company GSTIN in Settings.",
        )

    company_pos = _derive_place_of_supply(company_gstin)

    csv_buffer = StringIO(newline="")
    writer = csv.writer(csv_buffer)
    writer.writerow([
        "Section", "Date", "Invoice Number", "Party Name", "GSTIN (Customer)",
        "HSN/SAC", "Taxable Value", "CGST", "SGST", "IGST",
        "Total Invoice Value", "Place of Supply",
    ])

    for inv in invoices:
        if inv.voucher_type != "sales":
            continue
        gstin = inv.ledger_gst.strip().upper() if inv.ledger_gst else ""
        section = gstr1_section(inv, company_pos)
        pos = invoice_filing_pos(inv, company_pos)

        hsns = _joined_hsns(item.hsn_sac for item in inv.items)
        writer.writerow([
            "Table 13 only (zero value)" if _is_zero_value_invoice(inv) else section,
            inv.invoice_date.date().isoformat() if inv.invoice_date else "",
            inv.invoice_number or f"INV-{inv.id}",
            inv.ledger_name or "",
            gstin,
            hsns,
            f"{float(inv.taxable_amount or 0):.2f}",
            f"{float(inv.cgst_amount or 0):.2f}",
            f"{float(inv.sgst_amount or 0):.2f}",
            f"{float(inv.igst_amount or 0):.2f}",
            f"{float(inv.total_amount or 0):.2f}",
            pos,
        ])

    # Notes are negative, so a column adds up to what the return files.
    credit_notes = _gstr1_credit_notes(db, from_date, to_date, company_id)
    invoices_by_id = _note_invoices(db, credit_notes, company_id)
    for cn in credit_notes:
        section, ctin, pos = _note_section(cn, invoices_by_id, company_pos)
        original = next((invoices_by_id[i.invoice_id] for i in cn.items if i.invoice_id in invoices_by_id), None)
        writer.writerow([
            "B2CS (credit note)" if section == "B2CS" else section,
            cn.credit_note_date.date().isoformat() if cn.credit_note_date else "",
            cn.credit_note_number or f"CN-{cn.id}",
            (original.ledger_name if original else "") or "",
            ctin,
            _joined_hsns(_note_item_hsn(item) for item in cn.items),
            f"{_round_amount(-float(cn.taxable_amount or 0)):.2f}",
            f"{_round_amount(-float(cn.cgst_amount or 0)):.2f}",
            f"{_round_amount(-float(cn.sgst_amount or 0)):.2f}",
            f"{_round_amount(-float(cn.igst_amount or 0)):.2f}",
            f"{_round_amount(-float(cn.total_amount or 0)):.2f}",
            pos,
        ])

    csv_bytes = csv_buffer.getvalue().encode("utf-8-sig")
    filename = f"gstr1_{from_date}_{to_date}.csv"

    return StreamingResponse(
        BytesIO(csv_bytes),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/tax-ledger/gstr1/export-pdf")
def gstr1_export_pdf(
    from_date: date = Query(...),
    to_date: date = Query(...),
    paper: ReportPaper | None = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    """Export GSTR-1 summary as PDF."""
    company_id = getattr(active_company, "id", None)
    if from_date > to_date:
        raise HTTPException(status_code=400, detail="from_date must be before or equal to to_date")

    # Reuse summary logic inline
    company = active_company if company_id is not None else legacy_default_company(db)
    currency = company.currency_code if company and company.currency_code else "INR"
    resolved_paper = resolve_paper(paper, company, report=True)

    invoices = _gstr1_invoice_query(db, from_date, to_date, company_id)
    company_pos = _derive_place_of_supply(company.gst if company else None)
    sales = _filed_sales(invoices)

    def _invoice_tax(inv: Invoice) -> float:
        return float(inv.cgst_amount or 0) + float(inv.sgst_amount or 0) + float(inv.igst_amount or 0)

    b2b_invoices = [inv for inv in sales if gstr1_section(inv, company_pos) == "B2B"]
    b2cl_invoices = [inv for inv in sales if gstr1_section(inv, company_pos) == "B2CL"]
    b2cs_all = [inv for inv in sales if gstr1_section(inv, company_pos) == "B2CS"]
    b2cs_invoices = [inv for inv in b2cs_all if _invoice_tax(inv) > 0]
    nil_rated_count = len(b2cs_all) - len(b2cs_invoices)
    credit_notes = _gstr1_credit_notes(db, from_date, to_date, company_id)

    a5_style = f"<style>{_A5_PLAIN_REPORT_CSS}{_A5_GSTR1_CSS}</style>" if resolved_paper == "a5" else ""
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
    {page_css(resolved_paper) if resolved_paper == "a5" else ""}
    body {{ font-family: Arial, sans-serif; font-size: 11px; margin: 24px; }}
    h1 {{ font-size: 18px; margin-bottom: 4px; }}
    h2 {{ font-size: 14px; margin-top: 20px; }}
    .meta {{ color: #555; margin-bottom: 16px; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 16px; }}
    th, td {{ border: 1px solid #ccc; padding: 5px 8px; font-size: 10px; }}
    th {{ background: #f5f5f5; text-align: left; }}
    .right {{ text-align: right; }}
</style>
{a5_style}</head><body>
<h1>GSTR-1 Filing Report</h1>
<p class="meta">
    {_e(company.name if company else '')} &mdash;
    {from_date} to {to_date}
</p>
<h2>Filing Summary</h2>
<table>
    <thead><tr>
        <th>Category</th><th>Invoices</th><th>Taxable Value</th>
        <th>CGST</th><th>SGST</th><th>IGST</th><th>Total Tax</th>
    </tr></thead>
    <tbody>
        <tr><td class="category">B2B (with GSTIN)</td><td>{len(b2b_invoices)}</td>
            <td class="right">₹{sum(float(inv.taxable_amount or 0) for inv in b2b_invoices):,.2f}</td>
            <td class="right">₹{sum(float(inv.cgst_amount or 0) for inv in b2b_invoices):,.2f}</td>
            <td class="right">₹{sum(float(inv.sgst_amount or 0) for inv in b2b_invoices):,.2f}</td>
            <td class="right">₹{sum(float(inv.igst_amount or 0) for inv in b2b_invoices):,.2f}</td>
            <td class="right">₹{sum(_invoice_tax(inv) for inv in b2b_invoices):,.2f}</td>
        </tr>
        <tr><td class="category">B2CL (large interstate, no GSTIN)</td><td>{len(b2cl_invoices)}</td>
            <td class="right">₹{sum(float(inv.taxable_amount or 0) for inv in b2cl_invoices):,.2f}</td>
            <td colspan="4" class="right">-</td>
        </tr>
        <tr><td class="category">B2CS (other sales, no GSTIN, before credit notes)</td><td>{len(b2cs_invoices)}</td>
            <td class="right">₹{sum(float(inv.taxable_amount or 0) for inv in b2cs_invoices):,.2f}</td>
            <td colspan="4" class="right">-</td>
        </tr>
        <tr><td class="category">B2C sales with no tax (filed in B2CS at rate 0)</td><td>{nil_rated_count}</td>
            <td colspan="5" class="right">-</td>
        </tr>
        <tr><td class="category">Credit notes</td><td>{len(credit_notes)}</td>
            <td class="right">₹{sum(float(cn.taxable_amount or 0) for cn in credit_notes):,.2f}</td>
            <td colspan="4" class="right">-</td>
        </tr>
    </tbody>
</table>
<p style="font-size: 9px; color: #888;">Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
</body></html>"""

    pdf_bytes = render_pdf(html, resolved_paper)
    buf = BytesIO(pdf_bytes)
    filename = f"gstr1_{from_date}_{to_date}.pdf"

    return StreamingResponse(
        buf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
