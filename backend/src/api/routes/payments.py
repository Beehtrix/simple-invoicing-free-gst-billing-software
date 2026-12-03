from decimal import Decimal
from html import escape

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session, joinedload

from src.api.deps import get_active_company, get_current_user, require_company_role
from src.core.analytics import distinct_id_for, track
from src.db.session import get_db
from src.services.gst_tax_service import india_now, money, to_india_naive
from src.models.buyer import Buyer as Ledger
from src.models.company_account import CompanyAccount
from src.models.company import CompanyProfile
from src.models.financial_year import FinancialYear
from src.models.payment import Payment, PaymentInvoiceAllocation
from src.models.user import User, UserRole
from src.schemas.payment import PaymentCreate, PaymentOut, PaymentUpdate
from src.services.series import generate_next_number
from src.services.financial_year import get_active_fy, get_fy_for_date, require_financial_year_for_date
from src.services.invoice_payments import sync_payment_allocations
from src.services.pdf_paper import Paper, page_css, resolve_paper
from src.services.pdf_templates.builders import _fmt_inr
from src.services.share_documents import get_payment as get_shared_payment, render_receipt_pdf
from src.services.company_access import company_scope

router = APIRouter()


def _get_active_account(db: Session, account_id: int, company_id: int | None) -> CompanyAccount:
    query = db.query(CompanyAccount).filter(
        CompanyAccount.id == account_id,
        CompanyAccount.is_active.is_(True),
    )
    if company_id is not None:
        query = query.filter(company_scope(CompanyAccount.company_id, company_id))
    account = query.first()
    if not account:
        raise HTTPException(status_code=404, detail="Account not found")
    return account


def _to_payment_out(payment: Payment) -> PaymentOut:
    result = PaymentOut.model_validate(payment)
    if payment.account is not None:
        result.account_display_name = payment.account.display_name
        result.account_type = payment.account.account_type
    result.invoice_allocations = [
        {
            "id": allocation.id,
            "invoice_id": allocation.invoice_id,
            "invoice_number": allocation.invoice.invoice_number if allocation.invoice else None,
            "invoice_date": allocation.invoice.invoice_date if allocation.invoice else None,
            "due_date": allocation.invoice.due_date if allocation.invoice else None,
            "allocated_amount": float(allocation.allocated_amount or 0),
            "tds_amount": float(allocation.tds_amount or 0),
            "tds_section_id": allocation.tds_section_id,
            "tds_section_ref": allocation.tds_section_ref,
            "tds_rate": float(allocation.tds_rate) if allocation.tds_rate is not None else None,
            "tds_base_amount": float(allocation.tds_base_amount) if allocation.tds_base_amount is not None else None,
            "tds_certificate_received": bool(allocation.tds_certificate_received),
        }
        for allocation in payment.invoice_allocations
    ]
    return result


def _find_existing_opening_balance(
    db: Session,
    ledger_id: int,
    company_id: int | None,
    exclude_payment_id: int | None = None,
) -> Payment | None:
    query = db.query(Payment).filter(
        Payment.ledger_id == ledger_id,
        Payment.voucher_type == "opening_balance",
        Payment.status == "active",
    )
    if company_id is not None:
      query = query.filter(company_scope(Payment.company_id, company_id))
    if exclude_payment_id is not None:
        query = query.filter(Payment.id != exclude_payment_id)
    return query.first()


def _ensure_single_opening_balance(
    db: Session,
    ledger_id: int | None,
    voucher_type: str,
    company_id: int | None,
    exclude_payment_id: int | None = None,
) -> None:
    if voucher_type != "opening_balance":
        return

    if ledger_id is None:
        raise HTTPException(status_code=400, detail="opening_balance requires ledger_id")

    existing = _find_existing_opening_balance(
        db,
        ledger_id,
        company_id,
        exclude_payment_id=exclude_payment_id,
    )
    if existing:
        raise HTTPException(status_code=409, detail="Opening balance already exists for this ledger")


@router.post("", response_model=PaymentOut, include_in_schema=False)
@router.post("/", response_model=PaymentOut)
def create_payment(
    payload: PaymentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_company_role(UserRole.admin, UserRole.manager)),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    _ensure_single_opening_balance(db, payload.ledger_id, payload.voucher_type, company_id)

    if payload.ledger_id is not None:
        # A deleted ledger (#1050) takes no new receipts or payments.
        ledger_query = db.query(Ledger).filter(Ledger.id == payload.ledger_id, Ledger.deleted_at.is_(None))
        if company_id is not None:
          ledger_query = ledger_query.filter(company_scope(Ledger.company_id, company_id))
        ledger = ledger_query.first()
        if not ledger:
            raise HTTPException(status_code=404, detail="Ledger not found")
    elif payload.account_id is None:
        raise HTTPException(status_code=400, detail="Either ledger_id or account_id is required")

    selected_account = None
    if payload.account_id is not None:
      selected_account = _get_active_account(db, payload.account_id, company_id)

    # One value feeds the FY check, the number series and the stored date: the
    # India wall-clock time, so an offset-bearing date cannot land in one day
    # for the check and another in the database (#1316).
    payment_date = to_india_naive(payload.date) if payload.date else india_now()
    payment_day = payment_date.date()

    active_fy = get_active_fy(db, company_id=company_id)
    fy_for_payment = active_fy
    if payment_day is not None:
        dated_fy = get_fy_for_date(db, payment_day, company_id=company_id)
        if dated_fy is not None:
            fy_for_payment = dated_fy
    fy_id = fy_for_payment.id if fy_for_payment else None

    payment_number = None
    if payload.voucher_type != "opening_balance":
      number_args = [
        db,
        "payment",
        fy_id,
        payment_day,
        active_fy.id if active_fy else None,
      ]
      number_kwargs = {"company_id": company_id} if company_id is not None else {}
      payment_number = generate_next_number(*number_args, **number_kwargs)

    payment = Payment(
        ledger_id=payload.ledger_id,
        company_id=company_id,
        voucher_type=payload.voucher_type,
        amount=payload.amount,
        account_id=selected_account.id if selected_account else None,
        date=payment_date,
        mode=payload.mode.strip() if payload.mode else None,
        reference=payload.reference.strip() if payload.reference else None,
        notes=payload.notes.strip() if payload.notes else None,
        payment_number=payment_number,
        financial_year_id=fy_id,
        created_by=current_user.id,
    )
    db.add(payment)
    db.flush()
    sync_payment_allocations(
      db,
      payment=payment,
      invoice_allocations=payload.invoice_allocations,
      company_id=company_id,
    )
    db.commit()
    db.refresh(payment)

    warnings: list[str] = []
    if active_fy:
        pdate = payment_day
        if not (active_fy.start_date <= pdate <= active_fy.end_date):
            warnings.append("invoice_date_outside_fy")

    result = _to_payment_out(payment)
    result.warnings = warnings

    # One endpoint, two events, because that is how the funnels were already
    # built: money coming in was `payment_recorded` and money going out was
    # `payment_voucher_created` back when each had its own screen. voucher_type
    # is the same distinction the two screens encoded. An opening balance is
    # neither -- it is a ledger's starting position, not a transaction -- and
    # stays uncounted, as it always was.
    event = {
        "receipt": "payment_recorded",
        "payment": "payment_voucher_created",
    }.get(payment.voucher_type)
    if event:
        track(
            event,
            distinct_id_for(current_user),
            {
                "payment_id": payment.id,
                "voucher_type": payment.voucher_type,
                "amount": float(payment.amount or 0),
                "mode": payment.mode or None,
                "has_account": payment.account_id is not None,
                "allocated_invoice_count": len(payload.invoice_allocations or []),
                "outside_active_fy": bool(warnings),
            },
        )

    return result


@router.get("", response_model=list[PaymentOut], include_in_schema=False)
@router.get("/", response_model=list[PaymentOut])
def list_payments(
    ledger_id: int | None = Query(None),
    include_cancelled: bool = Query(False),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    query = db.query(Payment).options(
        joinedload(Payment.account),
        joinedload(Payment.invoice_allocations).joinedload(PaymentInvoiceAllocation.invoice),
    )
    if company_id is not None:
      query = query.filter(company_scope(Payment.company_id, company_id))
    if ledger_id is not None:
        query = query.filter(Payment.ledger_id == ledger_id)
    if not include_cancelled:
        query = query.filter(Payment.status == "active")
    return [_to_payment_out(payment) for payment in query.order_by(Payment.date.desc()).all()]


@router.get("/{payment_id}", response_model=PaymentOut)
def get_payment(
    payment_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    filter_args = [Payment.id == payment_id]
    if company_id is not None:
      filter_args.append(company_scope(Payment.company_id, company_id))
    payment = (
        db.query(Payment)
        .options(
            joinedload(Payment.account),
            joinedload(Payment.invoice_allocations).joinedload(PaymentInvoiceAllocation.invoice),
        )
        .filter(*filter_args)
        .first()
    )
    if not payment:
        raise HTTPException(status_code=404, detail="Payment not found")
    return _to_payment_out(payment)


@router.put("/{payment_id}", response_model=PaymentOut)
def update_payment(
    payment_id: int,
    payload: PaymentUpdate,
    db: Session = Depends(get_db),
    _: User = Depends(require_company_role(UserRole.admin, UserRole.manager)),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    payment_filters = [Payment.id == payment_id, Payment.status == "active"]
    if company_id is not None:
      payment_filters.append(company_scope(Payment.company_id, company_id))
    payment = (
        db.query(Payment)
        .options(joinedload(Payment.invoice_allocations))
      .filter(*payment_filters)
        .first()
    )
    if not payment:
        raise HTTPException(status_code=404, detail="Payment not found")

    next_ledger_id = payment.ledger_id
    _ensure_single_opening_balance(
        db,
        next_ledger_id,
        payload.voucher_type,
        company_id,
        exclude_payment_id=payment.id,
    )

    # A missing invoice_allocations field means "leave the existing rows
    # alone", not "remove them all": PaymentUpdate defaults it to None, while
    # an explicitly sent empty list still clears them, as before. Kept rows
    # must still be consistent with the edit, so validate them before
    # mutating anything: a voucher type change would point them at the wrong
    # kind of invoice, and a smaller amount must still cover their total.
    kept_allocations = list(payment.invoice_allocations or [])
    if payload.invoice_allocations is None and kept_allocations:
        if payload.voucher_type != payment.voucher_type:
            raise HTTPException(
                status_code=400,
                detail="Changing the voucher type would invalidate the existing invoice allocations",
            )
        kept_total = sum(
            (Decimal(str(allocation.allocated_amount or 0)) for allocation in kept_allocations),
            Decimal("0.00"),
        )
        if kept_total > money(Decimal(str(payload.amount or 0))):
            raise HTTPException(
                status_code=400,
                detail="Allocated total cannot exceed the receipt/payment amount",
            )

    if payload.account_id is not None and payload.account_id != payment.account_id:
        _get_active_account(db, payload.account_id, company_id)

    # The payment's financial year and number series are fixed at creation
    # and are not regenerated on edit, so a date change that would move the
    # payment into a different financial year is blocked instead of leaving
    # it filed under the old year (same rule as invoice date edits). So is a
    # numbered voucher's date that no financial year covers (#1132); an
    # opening balance has no number and may sit before the first year.
    if payload.date is not None and getattr(payment, "financial_year_id", None) is not None:
        new_day = to_india_naive(payload.date).date()
        current_day = payment.date.date() if payment.date else None
        date_fy = get_fy_for_date(db, new_day, company_id=company_id) if new_day != current_day else None
        if (
            date_fy is None
            and new_day != current_day
            and payload.voucher_type != "opening_balance"
        ):
            require_financial_year_for_date(db, new_day, company_id=company_id)
        if date_fy is not None and date_fy.id != payment.financial_year_id:
            current_fy = (
                db.query(FinancialYear)
                .filter(FinancialYear.id == payment.financial_year_id)
                .first()
            )
            current_label = current_fy.label if current_fy else f"id {payment.financial_year_id}"
            kind = "receipt" if payment.voucher_type == "receipt" else "payment"
            raise HTTPException(
                status_code=400,
                detail=(
                    f"This date is in {date_fy.label}, but the {kind} belongs to "
                    f"{current_label}. Cancel it and record a new one in "
                    f"{date_fy.label} instead."
                ),
            )

    payment.voucher_type = payload.voucher_type
    payment.amount = payload.amount
    payment.account_id = payload.account_id
    if payload.date is not None:
        payment.date = to_india_naive(payload.date)
    payment.mode = payload.mode.strip() if payload.mode else None
    payment.reference = payload.reference.strip() if payload.reference else None
    payment.notes = payload.notes.strip() if payload.notes else None
    if payload.invoice_allocations is not None:
        sync_payment_allocations(
          db,
          payment=payment,
          invoice_allocations=payload.invoice_allocations,
          exclude_payment_id=payment.id,
          company_id=company_id,
        )
    db.commit()
    db.refresh(payment)
    result = _to_payment_out(payment)
    return result


@router.delete("/{payment_id}")
def delete_payment(
    payment_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_company_role(UserRole.admin, UserRole.manager)),
    active_company: CompanyProfile = Depends(get_active_company),
):
    company_id = getattr(active_company, "id", None)
    query = db.query(Payment).filter(Payment.id == payment_id, Payment.status == "active")
    if company_id is not None:
      query = query.filter(company_scope(Payment.company_id, company_id))
    payment = query.first()
    if not payment:
        raise HTTPException(status_code=404, detail="Payment not found")
    payment.status = "cancelled"
    db.commit()
    return {"message": "Payment cancelled"}


# ---------------------------------------------------------------------------
# Receipt / Payment voucher PDF
# ---------------------------------------------------------------------------

# The receipt is a short page; on A5 it only needs smaller type and tighter boxes.
_RECEIPT_A5_CSS = """
  body { font-size: 9px; }
  .header { padding-bottom: 8px; margin-bottom: 8px; gap: 8px; }
  .header h3 { font-size: 13px; }
  .party-box { padding: 6px 8px; margin-bottom: 8px; }
  .details-table td { padding: 3px 6px; }
  .allocations-table th, .allocations-table td { padding: 3px 2px; }
  .allocations-table tbody td:first-child { white-space: nowrap; }
  .amount-big { font-size: 20px; }
"""


def _re(text: str | None) -> str:
    return escape(str(text or ""))


def _fmt_amt(value: float, currency_code: str | None = None) -> str:
    """Format a currency value with the appropriate symbol.

    INR uses Indian (lakh/crore) digit grouping via the shared ``_fmt_inr``
    helper (see issue #819); other currencies keep Western (thousands)
    grouping, with the minus sign printed in front of the symbol.
    """
    code = currency_code or "INR"
    try:
        if code == "INR":
            return _fmt_inr(value, "INR")
        symbol = "\u20ac" if code == "EUR" else "\u00a3" if code == "GBP" else "$"
        neg = value < 0
        formatted = f"{symbol}{abs(value):,.2f}"
        return f"-{formatted}" if neg else formatted
    except Exception:
        return f"{value:,.2f}"


def _build_receipt_html(
  payment: Payment,
  company: CompanyProfile | None,
  allocation_status_by_invoice_id: dict[int, str] | None = None,
  paper: str = "a4",
) -> str:
    """The receipt or payment voucher, for A4 or A5 ``paper``."""
    page_rule = page_css("a5" if paper == "a5" else "a4", a4_margin="12mm 14mm")
    paper_css = _RECEIPT_A5_CSS if paper == "a5" else ""
    ledger = payment.ledger
    account = payment.account

    currency = (company.currency_code or "INR") if company else "INR"
    voucher_label = "Receipt" if payment.voucher_type == "receipt" else "Payment"
    voucher_number = _re(payment.payment_number) if payment.payment_number else f"#{payment.id}"
    dt = payment.date
    date_str = dt.strftime("%d %b %Y") if dt else "N/A"
    time_str = dt.strftime("%H:%M") if dt else ""

    company_name = _re(company.name) if company else "Company"
    company_address = _re(company.address) if company else ""
    company_gst = _re(company.gst) if company else ""
    company_phone = _re(company.phone_number) if company else ""
    company_email = _re(company.email) if company else ""

    ledger_name = _re(ledger.name) if ledger else "Unknown"
    ledger_address = _re(ledger.address) if ledger else ""
    ledger_phone = _re(ledger.phone_number) if ledger else ""
    ledger_gst = _re(ledger.gst) if ledger else ""

    amount_fmt = _fmt_amt(float(payment.amount), currency)
    mode_label = _re((payment.mode or "").title()) or "—"
    reference = _re(payment.reference) if payment.reference else "—"
    notes = _re(payment.notes) if payment.notes else ""

    account_name = _re(account.display_name) if account else "Unallocated"
    account_type = _re(account.account_type) if account else ""
    account_bank = _re(account.bank_name) if account and account.bank_name else ""

    party_label = "Received from" if payment.voucher_type == "receipt" else "Paid to"

    # Company detail line
    company_details_parts = []
    if company_gst:
        company_details_parts.append(f"GSTIN: {company_gst}")
    if company_phone:
        company_details_parts.append(f"Ph: {company_phone}")
    if company_email:
        company_details_parts.append(f"Email: {company_email}")
    company_details = " &middot; ".join(company_details_parts)

    # Ledger detail line
    ledger_details_parts = []
    if ledger_gst:
        ledger_details_parts.append(f"GSTIN: {ledger_gst}")
    if ledger_phone:
        ledger_details_parts.append(f"Ph: {ledger_phone}")
    ledger_details = " &middot; ".join(ledger_details_parts)

    account_html = f"""
    <tr>
      <td class="label">Account</td>
      <td>{account_name}{f' <span class="chip">{account_type}</span>' if account_type else ''}{f'<br><span class="sub">{account_bank}</span>' if account_bank else ''}</td>
    </tr>"""

    notes_html = f"""
    <tr>
      <td class="label">Notes</td>
      <td>{notes}</td>
    </tr>""" if notes else ""

    allocation_status_by_invoice_id = allocation_status_by_invoice_id or {}

    allocation_rows = []
    total_allocated_amount = 0.0
    total_tds_amount = 0.0
    has_tds = any(float(getattr(a, "tds_amount", 0) or 0) > 0 for a in payment.invoice_allocations)
    cash_label = "Received" if payment.voucher_type == "receipt" else "Paid to supplier"
    for allocation in payment.invoice_allocations:
        amount = float(allocation.allocated_amount or 0)
        total_allocated_amount += amount
        tds_amount = float(getattr(allocation, "tds_amount", 0) or 0)
        total_tds_amount += tds_amount
        tds_cell = ""
        if has_tds:
            tds_text = ""
            if tds_amount > 0:
                section = f'<br><span class="sub">s.{_re(allocation.tds_section_ref)}</span>' if allocation.tds_section_ref else ""
                tds_text = f"{_fmt_amt(tds_amount, currency)}{section}"
            tds_cell = f'<td class="amount-cell">{tds_text}</td>'
        invoice = allocation.invoice
        invoice_number = _re(invoice.invoice_number) if invoice and invoice.invoice_number else f"#{allocation.invoice_id}"
        invoice_date = invoice.invoice_date.strftime("%d %b %Y") if invoice and invoice.invoice_date else "-"
        due_date = invoice.due_date.strftime("%d %b %Y") if invoice and invoice.due_date else "-"
        payment_status = "N/A"
        if invoice and invoice.id in allocation_status_by_invoice_id:
          payment_status = allocation_status_by_invoice_id[invoice.id].title()
        allocation_rows.append(
            f"""
            <tr>
              <td>{invoice_number}</td>
              <td>{invoice_date}</td>
              <td>{due_date}</td>
              <td>{_re(payment_status)}</td>
              <td class="amount-cell">{_fmt_amt(amount, currency)}</td>{tds_cell}
            </tr>"""
        )

    allocation_section_html = ""
    if allocation_rows:
        allocation_section_html = f"""
  <section class="allocations-section">
    <p class="allocations-title">Allocated Invoices</p>
    <table class="allocations-table">
      <thead>
        <tr>
          <th>Invoice</th>
          <th>Invoice Date</th>
          <th>Due Date</th>
          <th>Status</th>
          <th class="amount-cell">{cash_label if has_tds else 'Allocated'}</th>{'<th class="amount-cell">TDS deducted</th>' if has_tds else ''}
        </tr>
      </thead>
      <tbody>
        {''.join(allocation_rows)}
      </tbody>
      <tfoot>
        <tr>
          <td colspan="4">Total Allocated</td>
          <td class="amount-cell">{_fmt_amt(total_allocated_amount, currency)}</td>{f'<td class="amount-cell">{_fmt_amt(total_tds_amount, currency)}</td>' if has_tds else ''}
        </tr>
      </tfoot>
    </table>
  </section>"""

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  {page_rule}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    font-size: 10px;
    color: #1f2937;
    line-height: 1.5;
  }}
  .sheet {{
    width: 100%;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    padding-bottom: 12px;
    border-bottom: 2px solid #e5e7eb;
    margin-bottom: 14px;
  }}
  .header h3 {{
    font-size: 14px;
    font-weight: 700;
    margin-bottom: 2px;
  }}
  .header p {{
    font-size: 8.5px;
    color: #6b7280;
    margin-bottom: 1px;
  }}
  .meta {{
    text-align: right;
  }}
  .badge {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 4px;
    font-size: 9px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #fff;
    background: {"#16a34a" if payment.voucher_type == "receipt" else "#2563eb"};
    margin-bottom: 6px;
  }}
  .meta h2 {{
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 2px;
  }}
  .meta p {{
    font-size: 8.5px;
    color: #6b7280;
  }}
  .party-box {{
    background: #f9fafb;
    border: 1px solid #e5e7eb;
    border-radius: 6px;
    padding: 10px 12px;
    margin-bottom: 14px;
  }}
  .party-box .eyebrow {{
    font-size: 7.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #6b7280;
    margin-bottom: 2px;
  }}
  .party-box h4 {{
    font-size: 11px;
    font-weight: 600;
    margin-bottom: 2px;
    color: #111827;
  }}
  .party-box p {{
    font-size: 8.5px;
    color: #4b5563;
    margin-bottom: 1px;
  }}
  .details-table {{
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 14px;
    font-size: 9px;
  }}
  .details-table td {{
    padding: 5px 8px;
    border-bottom: 1px solid #f3f4f6;
    vertical-align: top;
  }}
  .details-table td.label {{
    width: 28%;
    font-weight: 600;
    color: #6b7280;
    text-transform: uppercase;
    font-size: 8px;
    letter-spacing: 0.05em;
  }}
  .amount-block {{
    border-top: 2px solid #e5e7eb;
    padding-top: 12px;
    text-align: right;
  }}
  .amount-big {{
    font-size: 26px;
    font-weight: 700;
    color: {"#16a34a" if payment.voucher_type == "receipt" else "#2563eb"};
  }}
  .amount-label {{
    font-size: 8.5px;
    color: #9ca3af;
    margin-top: 2px;
  }}
  .chip {{
    display: inline-block;
    padding: 1px 6px;
    background: #eff6ff;
    color: #1a56db;
    border-radius: 4px;
    font-size: 8px;
    font-weight: 600;
    margin-left: 4px;
  }}
  .sub {{
    font-size: 8px;
    color: #9ca3af;
  }}
  .allocations-section {{
    margin: 4px 0 14px;
  }}
  .allocations-title {{
    font-size: 8px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #6b7280;
    margin-bottom: 6px;
  }}
  .allocations-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8px;
  }}
  .allocations-table th,
  .allocations-table td {{
    padding: 5px 6px;
    border-bottom: 1px solid #f3f4f6;
    text-align: left;
  }}
  .allocations-table th {{
    color: #6b7280;
    text-transform: uppercase;
    font-size: 7.5px;
    letter-spacing: 0.05em;
  }}
  .allocations-table tfoot td {{
    font-weight: 600;
    border-top: 1px solid #d1d5db;
    border-bottom: 0;
  }}
  .amount-cell {{
    text-align: right !important;
    white-space: nowrap;
  }}
  .footer {{
    margin-top: 14px;
    border-top: 1px solid #e5e7eb;
    padding-top: 8px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
  }}
  .footer p {{
    font-size: 8px;
    color: #9ca3af;
  }}
  .sig-line {{
    width: 120px;
    border-top: 1px solid #d1d5db;
    padding-top: 4px;
    font-size: 8px;
    color: #6b7280;
    text-align: center;
  }}
{paper_css}</style>
</head>
<body>
<div class="sheet">
  <header class="header">
    <div>
      <h3>{company_name}</h3>
      <p>{company_address}</p>
      <p>{company_details}</p>
    </div>
    <div class="meta">
      <span class="badge">{voucher_label}</span>
      <h2>{voucher_number}</h2>
      <p>Date: {date_str}{f' {time_str}' if time_str else ''}</p>
    </div>
  </header>

  <section class="party-box">
    <p class="eyebrow">{party_label}</p>
    <h4>{ledger_name}</h4>
    <p>{ledger_address}</p>
    <p>{ledger_details}</p>
  </section>

  <table class="details-table">
    <tr>
      <td class="label">Mode</td>
      <td>{mode_label}</td>
    </tr>
    <tr>
      <td class="label">Reference</td>
      <td>{reference}</td>
    </tr>
    {account_html}
    {notes_html}
  </table>

  {allocation_section_html}

  <section class="amount-block">
    <p class="amount-label">{voucher_label} Amount</p>
    <p class="amount-big">{amount_fmt}</p>
  </section>

  <footer class="footer">
    <p>Generated by {company_name} &middot; {date_str}</p>
    <div class="sig-line">Authorised Signatory</div>
  </footer>
</div>
</body>
</html>"""
    return html


@router.get("/{payment_id}/pdf")
def download_payment_pdf(
    payment_id: int,
    paper: Paper | None = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
  active_company: CompanyProfile = Depends(get_active_company),
):
    # The rendering itself lives in src/services/share_documents so that the owner's
    # copy and the copy a customer downloads from a public share link are
    # byte-for-byte the same document. Do not inline it back here.
    company_id = active_company.id
    payment = get_shared_payment(db, company_id, payment_id)
    if not payment:
        raise HTTPException(status_code=404, detail="Payment not found")

    buf = render_receipt_pdf(db, company_id, payment_id, paper=resolve_paper(paper, active_company))

    filename = f"receipt_{payment.payment_number or payment_id}.pdf"
    return StreamingResponse(
        buf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )
