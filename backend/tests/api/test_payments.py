from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app_main import app
from src.api.deps import get_current_user
from src.api.routes.payments import _build_receipt_html, create_payment, update_payment
from src.models.buyer import Buyer as Ledger
from src.models.company import CompanyProfile
from src.models.financial_year import FinancialYear
from src.models.invoice import Invoice
from src.models.payment import Payment, PaymentInvoiceAllocation
from src.models.user import User, UserRole
from src.schemas.payment import PaymentCreate, PaymentUpdate


def _build_db(ledger):
    db = MagicMock()
    db.query().filter().first.return_value = ledger
    return db


def test_create_payment_uses_payment_series_and_target_fy_for_backdated_entries():
    ledger = Ledger()
    ledger.id = 7
    payload = PaymentCreate(
        ledger_id=7,
        voucher_type="receipt",
        amount=1250,
        date=datetime(2031, 10, 15, 9, 30),
        mode="bank",
    )
    db = _build_db(ledger)
    active_fy = SimpleNamespace(id=20, start_date=date(2032, 4, 1), end_date=date(2033, 3, 31))
    dated_fy = SimpleNamespace(id=19)
    current_user = SimpleNamespace(id=5)

    with patch("src.api.routes.payments.get_active_fy", return_value=active_fy), patch(
        "src.api.routes.payments.get_fy_for_date", return_value=dated_fy
    ), patch(
        "src.api.routes.payments.generate_next_number", return_value="PAY-2031-001/S"
    ) as generate_mock, patch(
        "src.api.routes.payments.PaymentOut.model_validate",
        return_value=SimpleNamespace(warnings=[]),
    ):
        result = create_payment(payload, db=db, current_user=current_user)

    generate_mock.assert_called_once_with(
        db,
        "payment",
        19,
        date(2031, 10, 15),
        20,
    )
    payment = db.add.call_args.args[0]
    assert payment.financial_year_id == 19
    assert payment.payment_number == "PAY-2031-001/S"
    assert result.warnings == ["invoice_date_outside_fy"]


def test_create_payment_uses_active_fy_when_payment_date_is_within_active_year():
    ledger = Ledger()
    ledger.id = 8
    payload = PaymentCreate(
        ledger_id=8,
        voucher_type="payment",
        amount=500,
        date=datetime(2032, 10, 15, 12, 0),
    )
    db = _build_db(ledger)
    active_fy = SimpleNamespace(id=20, start_date=date(2032, 4, 1), end_date=date(2033, 3, 31))
    current_user = SimpleNamespace(id=6)

    with patch("src.api.routes.payments.get_active_fy", return_value=active_fy), patch(
        "src.api.routes.payments.get_fy_for_date", return_value=active_fy
    ), patch(
        "src.api.routes.payments.generate_next_number", return_value="PAY-2032-001"
    ) as generate_mock, patch(
        "src.api.routes.payments.PaymentOut.model_validate",
        return_value=SimpleNamespace(warnings=[]),
    ):
        result = create_payment(payload, db=db, current_user=current_user)

    generate_mock.assert_called_once_with(
        db,
        "payment",
        20,
        date(2032, 10, 15),
        20,
    )
    assert result.warnings == []


def test_create_payment_rejects_duplicate_opening_balance_for_same_ledger():
    ledger = Ledger()
    ledger.id = 9
    payload = PaymentCreate(
        ledger_id=9,
        voucher_type="opening_balance",
        amount=1000,
        date=datetime(2032, 4, 1, 0, 0),
    )
    db = _build_db(ledger)
    current_user = SimpleNamespace(id=7)

    with patch(
        "src.api.routes.payments._find_existing_opening_balance",
        return_value=SimpleNamespace(id=99),
    ):
        try:
            create_payment(payload, db=db, current_user=current_user)
            assert False, "Expected HTTPException for duplicate opening balance"
        except HTTPException as exc:
            assert exc.status_code == 409
            assert exc.detail == "Opening balance already exists for this ledger"


def test_update_payment_rejects_duplicate_opening_balance_for_same_ledger():
    existing_payment = SimpleNamespace(
        id=12,
        ledger_id=11,
        voucher_type="receipt",
        amount=250,
        date=datetime(2032, 4, 2, 10, 0),
        mode=None,
        reference=None,
        notes=None,
    )
    payload = PaymentUpdate(
        voucher_type="opening_balance",
        amount=500,
        date=datetime(2032, 4, 3, 11, 0),
        mode="cash",
        reference="ref",
        notes="note",
    )

    db = MagicMock()
    db.query().filter().first.return_value = existing_payment

    with patch(
        "src.api.routes.payments._find_existing_opening_balance",
        return_value=SimpleNamespace(id=77),
    ):
        try:
            update_payment(12, payload, db=db, _=SimpleNamespace(id=1))
            assert False, "Expected HTTPException for duplicate opening balance"
        except HTTPException as exc:
            assert exc.status_code == 409
            assert exc.detail == "Opening balance already exists for this ledger"


def test_create_opening_balance_skips_payment_series_number_generation():
    ledger = Ledger()
    ledger.id = 10
    payload = PaymentCreate(
        ledger_id=10,
        voucher_type="opening_balance",
        amount=100,
        date=datetime(2032, 4, 1, 12, 0),
    )
    db = _build_db(ledger)
    active_fy = SimpleNamespace(id=20, start_date=date(2032, 4, 1), end_date=date(2033, 3, 31))
    current_user = SimpleNamespace(id=8)

    with patch("src.api.routes.payments.get_active_fy", return_value=active_fy), patch(
        "src.api.routes.payments.get_fy_for_date", return_value=active_fy
    ), patch(
        "src.api.routes.payments._find_existing_opening_balance",
        return_value=None,
    ), patch(
        "src.api.routes.payments.generate_next_number"
    ) as generate_mock, patch(
        "src.api.routes.payments.PaymentOut.model_validate",
        return_value=SimpleNamespace(warnings=[]),
    ):
        result = create_payment(payload, db=db, current_user=current_user)

    generate_mock.assert_not_called()
    payment = db.add.call_args.args[0]
    assert payment.payment_number is None
    assert result.warnings == []


def test_create_payment_allows_account_only_entry_without_ledger():
    payload = PaymentCreate(
        ledger_id=None,
        voucher_type="payment",
        amount=300,
        account_id=21,
        date=datetime(2032, 6, 1, 9, 0),
        mode="cash",
        notes="Cash withdrawal",
    )
    db = MagicMock()
    db.query().filter().first.return_value = SimpleNamespace(id=21)
    active_fy = SimpleNamespace(id=20, start_date=date(2032, 4, 1), end_date=date(2033, 3, 31))
    current_user = SimpleNamespace(id=9)

    with patch("src.api.routes.payments.get_active_fy", return_value=active_fy), patch(
        "src.api.routes.payments.get_fy_for_date", return_value=active_fy
    ), patch(
        "src.api.routes.payments.generate_next_number", return_value="PAY-2032-025"
    ) as generate_mock, patch(
        "src.api.routes.payments.PaymentOut.model_validate",
        return_value=SimpleNamespace(warnings=[]),
    ):
        result = create_payment(payload, db=db, current_user=current_user)

    generate_mock.assert_called_once_with(
        db,
        "payment",
        20,
        date(2032, 6, 1),
        20,
    )
    payment = db.add.call_args.args[0]
    assert payment.ledger_id is None
    assert payment.account_id == 21
    assert payment.notes == "Cash withdrawal"
    assert result.warnings == []


def test_receipt_html_includes_invoice_allocations_section_when_present():
    invoice = SimpleNamespace(
        id=41,
        invoice_number="INV-0041",
        invoice_date=datetime(2032, 6, 1, 0, 0),
        due_date=datetime(2032, 6, 15, 0, 0),
    )
    payment = SimpleNamespace(
        id=12,
        voucher_type="receipt",
        payment_number="PAY-0012",
        date=datetime(2032, 6, 10, 11, 30),
        amount=500,
        mode="bank",
        reference="TXN-123",
        notes="Part payment",
        ledger=SimpleNamespace(name="Acme Retail", address="Mumbai", phone_number="9999999999", gst="27ABCDE1234F1Z0"),
        account=SimpleNamespace(display_name="HDFC Current", account_type="bank", bank_name="HDFC"),
        invoice_allocations=[SimpleNamespace(invoice_id=41, allocated_amount=120, invoice=invoice)],
    )
    company = SimpleNamespace(
        name="Respawn Pvt Ltd",
        address="Bengaluru",
        gst="29ABCDE1234F1ZW",
        phone_number="8888888888",
        email="billing@example.com",
        currency_code="INR",
    )

    html = _build_receipt_html(payment, company, {41: "partial"})

    assert "Allocated Invoices" in html
    assert "INV-0041" in html
    assert "Partial" in html
    assert "Total Allocated" in html


def test_receipt_html_hides_invoice_allocations_section_when_absent():
    payment = SimpleNamespace(
        id=14,
        voucher_type="receipt",
        payment_number="PAY-0014",
        date=datetime(2032, 6, 12, 10, 0),
        amount=700,
        mode="cash",
        reference=None,
        notes=None,
        ledger=SimpleNamespace(name="Walk-in", address="", phone_number="", gst=""),
        account=None,
        invoice_allocations=[],
    )
    company = SimpleNamespace(
        name="Respawn Pvt Ltd",
        address="Bengaluru",
        gst="",
        phone_number="",
        email="",
        currency_code="INR",
    )

    html = _build_receipt_html(payment, company, {})

    assert "Allocated Invoices" not in html

def _update_payment_db(existing_payment):
    db = MagicMock()
    db.query.return_value.options.return_value.filter.return_value.first.return_value = existing_payment
    return db


def _allocated_payment(amount=200):
    return SimpleNamespace(
        id=12,
        ledger_id=11,
        voucher_type="receipt",
        amount=amount,
        account_id=None,
        date=datetime(2032, 4, 2, 10, 0),
        mode="upi",
        reference="REF-42",
        notes=None,
        status="active",
        invoice_allocations=[
            SimpleNamespace(invoice_id=21, allocated_amount=60),
            SimpleNamespace(invoice_id=22, allocated_amount=40),
        ],
    )


def _run_update(existing_payment, payload):
    db = _update_payment_db(existing_payment)
    with patch("src.api.routes.payments.sync_payment_allocations") as sync_mock, patch(
        "src.api.routes.payments._to_payment_out", return_value=SimpleNamespace(ok=True)
    ):
        result = update_payment(12, payload, db=db, _=SimpleNamespace(id=1))
    return db, sync_mock, result


def test_update_payment_without_allocations_keeps_existing_allocations():
    existing_payment = _allocated_payment()
    payload = PaymentUpdate(
        voucher_type="receipt",
        amount=200,
        date=datetime(2032, 4, 3, 11, 0),
    )
    assert payload.invoice_allocations is None

    _, sync_mock, _ = _run_update(existing_payment, payload)

    sync_mock.assert_not_called()
    assert existing_payment.invoice_allocations[0].allocated_amount == 60
    assert existing_payment.invoice_allocations[1].allocated_amount == 40
    assert existing_payment.amount == 200


def test_update_payment_without_allocations_keeps_allocations_when_amount_still_covers_them():
    existing_payment = _allocated_payment()
    payload = PaymentUpdate(voucher_type="receipt", amount=150)

    _, sync_mock, _ = _run_update(existing_payment, payload)

    sync_mock.assert_not_called()
    assert existing_payment.amount == 150


@pytest.mark.parametrize("voucher_type", ["receipt", "payment"])
@pytest.mark.parametrize("amount", [3.30, 3.295])
def test_update_payment_keeps_fractional_allocations_equal_to_payment(voucher_type, amount):
    existing_payment = _allocated_payment(amount=3.30)
    existing_payment.voucher_type = voucher_type
    existing_payment.invoice_allocations[0].allocated_amount = Decimal("1.10")
    existing_payment.invoice_allocations[1].allocated_amount = Decimal("2.20")
    payload = PaymentUpdate(voucher_type=voucher_type, amount=amount, notes="Corrected note")

    db, sync_mock, _ = _run_update(existing_payment, payload)

    db.commit.assert_called_once()
    sync_mock.assert_not_called()
    assert existing_payment.notes == "Corrected note"
    assert existing_payment.amount == amount


@pytest.mark.parametrize("voucher_type", ["receipt", "payment"])
@pytest.mark.parametrize("amount", [3.29, 3.294])
def test_update_payment_rejects_fractional_allocations_above_payment(voucher_type, amount):
    existing_payment = _allocated_payment(amount=3.30)
    existing_payment.voucher_type = voucher_type
    existing_payment.invoice_allocations[0].allocated_amount = Decimal("1.10")
    existing_payment.invoice_allocations[1].allocated_amount = Decimal("2.20")
    db = _update_payment_db(existing_payment)
    payload = PaymentUpdate(voucher_type=voucher_type, amount=amount, notes="Changed")

    with pytest.raises(HTTPException) as exc:
        update_payment(12, payload, db=db, _=SimpleNamespace(id=1))

    assert exc.value.status_code == 400
    assert "Allocated total" in exc.value.detail
    db.commit.assert_not_called()
    assert existing_payment.amount == 3.30
    assert existing_payment.notes is None


def test_update_payment_with_empty_allocations_still_clears_them():
    existing_payment = _allocated_payment()
    payload = PaymentUpdate(voucher_type="receipt", amount=200, invoice_allocations=[])

    _, sync_mock, _ = _run_update(existing_payment, payload)

    sync_mock.assert_called_once()
    assert sync_mock.call_args.kwargs["invoice_allocations"] == []


def test_update_payment_without_allocations_rejects_amount_below_allocated_total():
    existing_payment = _allocated_payment()
    payload = PaymentUpdate(voucher_type="receipt", amount=90)

    db = _update_payment_db(existing_payment)
    with patch("src.api.routes.payments.sync_payment_allocations") as sync_mock:
        try:
            update_payment(12, payload, db=db, _=SimpleNamespace(id=1))
            assert False, "Expected HTTPException for amount below allocated total"
        except HTTPException as exc:
            assert exc.status_code == 400
            assert "Allocated total" in exc.detail

    sync_mock.assert_not_called()
    assert existing_payment.amount == 200


def test_update_payment_without_allocations_rejects_voucher_type_change():
    existing_payment = _allocated_payment()
    payload = PaymentUpdate(voucher_type="payment", amount=200)

    db = _update_payment_db(existing_payment)
    with patch("src.api.routes.payments.sync_payment_allocations") as sync_mock:
        try:
            update_payment(12, payload, db=db, _=SimpleNamespace(id=1))
            assert False, "Expected HTTPException for voucher type change with allocations"
        except HTTPException as exc:
            assert exc.status_code == 400
            assert "invoice allocations" in exc.detail

    sync_mock.assert_not_called()
    assert existing_payment.voucher_type == "receipt"


@contextmanager
def as_role(role):
    """Swap the conftest admin override for another role."""
    previous = app.dependency_overrides.get(get_current_user)
    app.dependency_overrides[get_current_user] = lambda: User(
        id=1, email="test@example.com", role=role
    )
    try:
        yield
    finally:
        app.dependency_overrides[get_current_user] = previous


@pytest.fixture
def payment_with_allocation(db_session):
    company = CompanyProfile(id=1, name="Test Company", address="", currency_code="USD")
    db_session.add(company)
    db_session.flush()
    user = User(
        id=1,
        email="test@example.com",
        full_name="Test User",
        hashed_password="unused",
        role=UserRole.admin,
    )
    ledger = Ledger(
        id=1, company_id=company.id, name="Test Ledger", address="", phone_number=""
    )
    db_session.add_all([user, ledger])
    db_session.flush()
    invoice = Invoice(
        id=1,
        company_id=company.id,
        ledger_id=ledger.id,
        invoice_number="INV-001",
        voucher_type="sales",
        total_amount=500,
        created_by=user.id,
    )
    payment = Payment(
        id=1,
        company_id=company.id,
        ledger_id=ledger.id,
        voucher_type="receipt",
        amount=200,
        date=datetime(2032, 4, 2, 10, 0),
        mode="upi",
        reference="REF-42",
        notes="Original notes",
        created_by=user.id,
        status="active",
        invoice_allocations=[
            PaymentInvoiceAllocation(invoice=invoice, allocated_amount=60)
        ],
    )
    db_session.add(payment)
    db_session.commit()
    return payment


@pytest.mark.parametrize("method", ["put", "delete"])
def test_staff_cannot_change_payment(client, db_session, payment_with_allocation, method):
    payment_id = payment_with_allocation.id
    before_payment = db_session.query(Payment.__table__).filter(Payment.id == payment_id).one()
    before_allocations = (
        db_session.query(PaymentInvoiceAllocation.__table__)
        .filter(PaymentInvoiceAllocation.payment_id == payment_id)
        .order_by(PaymentInvoiceAllocation.id)
        .all()
    )
    payload = {
        "voucher_type": "receipt",
        "amount": 300,
        "date": "2032-04-03T11:00:00",
        "mode": "bank",
        "reference": "CHANGED",
        "notes": "Changed notes",
        "invoice_allocations": [],
    }

    with as_role(UserRole.staff):
        if method == "put":
            response = client.put(f"/api/payments/{payment_id}", json=payload)
        else:
            response = client.delete(f"/api/payments/{payment_id}")

    assert response.status_code == 403, response.text
    assert response.json() == {"detail": "Insufficient permissions"}
    db_session.expire_all()
    assert db_session.query(Payment.__table__).filter(Payment.id == payment_id).one() == before_payment
    allocations = (
        db_session.query(PaymentInvoiceAllocation.__table__)
        .filter(PaymentInvoiceAllocation.payment_id == payment_id)
        .order_by(PaymentInvoiceAllocation.id)
        .all()
    )
    assert allocations == before_allocations


@pytest.mark.parametrize("role", [UserRole.admin, UserRole.manager])
@pytest.mark.parametrize("clear_allocations", [False, True])
def test_admin_and_manager_can_update_payment(
    client, db_session, payment_with_allocation, role, clear_allocations
):
    payment_id = payment_with_allocation.id
    allocation_id = payment_with_allocation.invoice_allocations[0].id
    payload = {"voucher_type": "receipt", "amount": 300, "notes": "Updated notes"}
    if clear_allocations:
        payload["invoice_allocations"] = []

    with as_role(role):
        response = client.put(f"/api/payments/{payment_id}", json=payload)

    assert response.status_code == 200, response.text
    assert response.json()["amount"] == 300
    db_session.expire_all()
    payment = db_session.get(Payment, payment_id)
    assert payment.amount == 300
    assert payment.notes == "Updated notes"
    assert payment.status == "active"
    allocations = (
        db_session.query(PaymentInvoiceAllocation)
        .filter(PaymentInvoiceAllocation.payment_id == payment_id)
        .all()
    )
    if clear_allocations:
        assert allocations == []
        assert response.json()["invoice_allocations"] == []
    else:
        assert [(row.id, row.invoice_id, row.allocated_amount) for row in allocations] == [
            (allocation_id, 1, 60)
        ]
        assert response.json()["invoice_allocations"][0]["allocated_amount"] == 60


@pytest.mark.parametrize("role", [UserRole.admin, UserRole.manager])
def test_admin_and_manager_can_cancel_payment(client, db_session, payment_with_allocation, role):
    payment_id = payment_with_allocation.id
    allocation_id = payment_with_allocation.invoice_allocations[0].id

    with as_role(role):
        response = client.delete(f"/api/payments/{payment_id}")

    assert response.status_code == 200, response.text
    assert response.json() == {"message": "Payment cancelled"}
    db_session.expire_all()
    payment = db_session.get(Payment, payment_id)
    assert payment is not None
    assert payment.status == "cancelled"
    assert payment.amount == 200
    assert [row.id for row in payment.invoice_allocations] == [allocation_id]


@pytest.mark.parametrize("role", [UserRole.staff, UserRole.manager, UserRole.admin])
@pytest.mark.parametrize("suffix", ["", "/", "/{payment_id}", "/{payment_id}/pdf"])
def test_all_roles_can_read_payments(client, payment_with_allocation, role, suffix):
    payment_id = payment_with_allocation.id
    path = "/api/payments" + suffix.format(payment_id=payment_id)
    with as_role(role), patch(
        "src.api.routes.payments.render_receipt_pdf", return_value=BytesIO(b"%PDF-test")
    ):
        response = client.get(path)

    assert response.status_code == 200, response.text
    if suffix.endswith("/pdf"):
        assert response.headers["content-type"] == "application/pdf"
        assert response.content == b"%PDF-test"
    elif suffix in ("", "/"):
        assert [row["id"] for row in response.json()] == [payment_id]
    else:
        assert response.json()["id"] == payment_id


def _payment_ledger(client, name: str = "Pay NaN Ledger"):
    response = client.post(
        "/api/ledgers/",
        json={
            "name": name,
            "address": "123 Finance Street",
            "gst": "27ABCDE1234F1Z0",
            "opening_balance": None,
            "phone_number": "+91 9999999999",
            "email": "ledger@example.com",
            "website": "",
            "bank_name": "",
            "branch_name": "",
            "account_name": "",
            "account_number": "",
            "ifsc_code": "",
        },
    )
    assert response.status_code == 200, response.text
    return response.json()["id"]


def test_create_payment_rejects_nan_amount(client):
    ledger_id = _payment_ledger(client, "Pay NaN Create")
    response = client.post(
        "/api/payments/",
        content=(
            f'{{"ledger_id": {ledger_id}, "voucher_type": "receipt",'
            f' "amount": NaN, "mode": "cash"}}'
        ),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    listing = client.get("/api/payments/")
    assert listing.status_code == 200
    assert all(row.get("ledger_id") != ledger_id for row in listing.json())


def test_create_payment_rejects_infinity_amount(client):
    ledger_id = _payment_ledger(client, "Pay Inf Create")
    response = client.post(
        "/api/payments/",
        content=(
            f'{{"ledger_id": {ledger_id}, "voucher_type": "receipt",'
            f' "amount": Infinity, "mode": "cash"}}'
        ),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    listing = client.get("/api/payments/")
    assert listing.status_code == 200


def test_create_payment_rejects_overflow_amount(client):
    ledger_id = _payment_ledger(client, "Pay Overflow Create")
    response = client.post(
        "/api/payments/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "receipt",
            "amount": 100_000_000,
            "mode": "cash",
        },
    )
    assert response.status_code == 422
    listing = client.get("/api/payments/")
    assert listing.status_code == 200


def test_create_payment_accepts_max_numeric_amount(client):
    ledger_id = _payment_ledger(client, "Pay Max Amount")
    response = client.post(
        "/api/payments/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "receipt",
            "amount": 99_999_999.99,
            "mode": "cash",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["amount"] == 99_999_999.99


@pytest.mark.parametrize("amount", [99_999_999.995, 99_999_999.996])
def test_create_payment_rejects_amount_that_rounds_into_storage_overflow(client, amount):
    # PostgreSQL rounds NUMBER(10, 2) before checking overflow: these values
    # round to 100,000,000.00 and used to reach the database and return a 500.
    ledger_id = _payment_ledger(client, f"Pay Rounding Create {amount}")
    response = client.post(
        "/api/payments/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "receipt",
            "amount": amount,
            "mode": "cash",
        },
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"][0]["loc"] == ["body", "amount"]


@pytest.mark.parametrize("amount", [99_999_999.995, 99_999_999.996])
def test_update_payment_rejects_amount_that_rounds_into_storage_overflow(client, amount):
    ledger_id = _payment_ledger(client, f"Pay Rounding Update {amount}")
    created = client.post(
        "/api/payments/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "receipt",
            "amount": 100,
            "mode": "cash",
        },
    )
    assert created.status_code == 200, created.text
    payment_id = created.json()["id"]

    response = client.put(
        f"/api/payments/{payment_id}",
        json={"voucher_type": "receipt", "amount": amount, "mode": "cash"},
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"][0]["loc"] == ["body", "amount"]
    listing = client.get("/api/payments/")
    assert listing.status_code == 200
    row = next(row for row in listing.json() if row["id"] == payment_id)
    assert row["amount"] == 100


@pytest.mark.parametrize("amount", [-99_999_999.995, -99_999_999.996])
def test_create_opening_balance_rejects_negative_amount_that_rounds_into_storage_overflow(
    client, amount
):
    ledger_id = _payment_ledger(client, f"Pay Rounding Opening {amount}")
    response = client.post(
        "/api/payments/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "opening_balance",
            "amount": amount,
            "mode": "cash",
        },
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"][0]["loc"] == ["body", "amount"]


def test_create_opening_balance_accepts_largest_storable_negative_amount(client):
    ledger_id = _payment_ledger(client, "Pay Minus Max Amount")
    response = client.post(
        "/api/payments/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "opening_balance",
            "amount": -99_999_999.99,
            "mode": "cash",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["amount"] == -99_999_999.99


def test_create_payment_rejects_allocated_amount_that_rounds_into_storage_overflow(client):
    ledger_id = _payment_ledger(client, "Pay Rounding Alloc")
    product = client.post(
        "/api/products/",
        json={
            "sku": "PAYROUNDALLOC",
            "name": "Widget",
            "price": 100,
            "gst_rate": 0,
            "initial_quantity": 5,
        },
    )
    assert product.status_code == 200, product.text
    invoice = client.post(
        "/api/invoices/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "sales",
            "tax_inclusive": False,
            "apply_round_off": False,
            "items": [
                {"product_id": product.json()["id"], "quantity": 1, "unit_price": 100}
            ],
        },
    )
    assert invoice.status_code == 200, invoice.text

    response = client.post(
        "/api/payments/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "receipt",
            "amount": 50,
            "mode": "cash",
            "invoice_allocations": [
                {
                    "invoice_id": invoice.json()["id"],
                    "allocated_amount": 99_999_999.996,
                }
            ],
        },
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"][0]["loc"] == [
        "body",
        "invoice_allocations",
        0,
        "allocated_amount",
    ]


def test_create_opening_balance_accepts_negative_amount(client):
    ledger_id = _payment_ledger(client, "Pay Neg OB")
    response = client.post(
        "/api/payments/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "opening_balance",
            "amount": -250.5,
            "mode": "cash",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["amount"] == -250.5


def test_update_payment_rejects_nan_amount(client):
    ledger_id = _payment_ledger(client, "Pay NaN Update")
    created = client.post(
        "/api/payments/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "receipt",
            "amount": 100,
            "mode": "cash",
        },
    )
    assert created.status_code == 200, created.text
    payment_id = created.json()["id"]

    response = client.put(
        f"/api/payments/{payment_id}",
        content='{"voucher_type": "receipt", "amount": NaN, "mode": "cash"}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    listing = client.get("/api/payments/")
    assert listing.status_code == 200
    row = next(r for r in listing.json() if r["id"] == payment_id)
    assert row["amount"] == 100


def test_create_payment_rejects_nan_allocated_amount(client):
    ledger_id = _payment_ledger(client, "Pay NaN Alloc")
    # Minimal sales invoice so allocation references a real invoice_id.
    product = client.post(
        "/api/products/",
        json={
            "sku": "PAYNAN1",
            "name": "Widget",
            "price": 100,
            "gst_rate": 0,
            "initial_quantity": 5,
        },
    )
    assert product.status_code == 200, product.text
    product_id = product.json()["id"]
    invoice = client.post(
        "/api/invoices/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "sales",
            "tax_inclusive": False,
            "apply_round_off": False,
            "items": [
                {"product_id": product_id, "quantity": 1, "unit_price": 100}
            ],
        },
    )
    assert invoice.status_code == 200, invoice.text
    invoice_id = invoice.json()["id"]

    response = client.post(
        "/api/payments/",
        content=(
            f'{{"ledger_id": {ledger_id}, "voucher_type": "receipt",'
            f' "amount": 50, "mode": "cash",'
            f' "invoice_allocations": [{{"invoice_id": {invoice_id},'
            f' "allocated_amount": NaN}}]}}'
        ),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    listing = client.get("/api/payments/")
    assert listing.status_code == 200


@pytest.fixture
def payment_in_old_fy(db_session):
    """A receipt dated in FY 2025-26, with that year and its series number."""
    company = CompanyProfile(id=1, name="FY Company", address="", currency_code="INR")
    db_session.add(company)
    db_session.flush()
    user = User(
        id=1,
        email="test@example.com",
        full_name="Test User",
        hashed_password="hashed",
        role=UserRole.admin,
    )
    ledger = Ledger(id=1, company_id=company.id, name="FY Ledger", address="", phone_number="")
    fy_old = FinancialYear(
        id=1,
        company_id=company.id,
        label="FY 2025-26",
        start_date=date(2025, 4, 1),
        end_date=date(2026, 3, 31),
        is_active=True,
    )
    fy_new = FinancialYear(
        id=2,
        company_id=company.id,
        label="FY 2026-27",
        start_date=date(2026, 4, 1),
        end_date=date(2027, 3, 31),
        is_active=False,
    )
    payment = Payment(
        id=1,
        company_id=company.id,
        ledger_id=ledger.id,
        voucher_type="receipt",
        amount=200,
        date=datetime(2026, 3, 20, 10, 0),
        mode="cash",
        payment_number="REC-0001",
        financial_year_id=fy_old.id,
        created_by=user.id,
        status="active",
    )
    db_session.add_all([user, ledger, fy_old, fy_new, payment])
    db_session.commit()
    return payment


def test_update_payment_date_within_same_fy_works(client, db_session, payment_in_old_fy):
    response = client.put(
        f"/api/payments/{payment_in_old_fy.id}",
        json={
            "voucher_type": "receipt",
            "amount": 200,
            "date": "2026-03-25T10:00:00",
            "mode": "cash",
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["financial_year_id"] == 1
    assert body["payment_number"] == "REC-0001"
    assert body["date"].startswith("2026-03-25")


def test_update_payment_date_into_other_fy_is_blocked(client, db_session, payment_in_old_fy):
    response = client.put(
        f"/api/payments/{payment_in_old_fy.id}",
        json={
            "voucher_type": "receipt",
            "amount": 200,
            "date": "2026-04-05T10:00:00",
            "mode": "cash",
        },
    )

    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert "FY 2026-27" in detail
    assert "FY 2025-26" in detail

    db_session.expire_all()
    payment = db_session.get(Payment, payment_in_old_fy.id)
    assert payment.date == datetime(2026, 3, 20, 10, 0)
    assert payment.financial_year_id == 1
    assert payment.payment_number == "REC-0001"


def test_update_payment_without_date_still_works(client, db_session, payment_in_old_fy):
    response = client.put(
        f"/api/payments/{payment_in_old_fy.id}",
        json={"voucher_type": "receipt", "amount": 250, "mode": "bank"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["amount"] == 250
    assert response.json()["financial_year_id"] == 1


# ── Cancelling an invoice a receipt is allocated to (#792) ──────────────────


def _invoice_with_full_receipt(client, ledger_id):
    """A ₹236 sales invoice, fully paid by a single receipt allocated to it."""
    product = client.post(
        "/api/products/",
        json={
            "sku": f"SKU-{uuid4().hex[:8]}",
            "name": "Widget",
            "price": 236,
            "gst_rate": 0,
            "initial_quantity": 5,
        },
    )
    assert product.status_code == 200, product.text
    invoice = client.post(
        "/api/invoices/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "sales",
            "tax_inclusive": False,
            "apply_round_off": False,
            "items": [
                {"product_id": product.json()["id"], "quantity": 1, "unit_price": 236}
            ],
        },
    )
    assert invoice.status_code == 200, invoice.text
    invoice = invoice.json()

    receipt = client.post(
        "/api/payments/",
        json={
            "ledger_id": ledger_id,
            "voucher_type": "receipt",
            "amount": 236,
            "mode": "cash",
            "invoice_allocations": [
                {"invoice_id": invoice["id"], "allocated_amount": 236}
            ],
        },
    )
    assert receipt.status_code == 200, receipt.text
    return invoice, receipt.json()


def test_cancelling_invoice_with_allocated_receipt_is_refused(client):
    ledger_id = _payment_ledger(client, "Cancel Guard Ledger")
    invoice, receipt = _invoice_with_full_receipt(client, ledger_id)

    response = client.delete(f"/api/invoices/{invoice['id']}")

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == f"Remove this invoice from receipt {receipt['payment_number']} first"

    # The invoice is still active and the allocation untouched.
    invoice_after = client.get(f"/api/invoices/{invoice['id']}")
    assert invoice_after.json()["status"] == "active"
    receipt_after = client.get(f"/api/payments/{receipt['id']}")
    assert receipt_after.json()["invoice_allocations"][0]["allocated_amount"] == 236


def test_cancelling_invoice_after_allocation_removed_succeeds(client):
    ledger_id = _payment_ledger(client, "Cancel Guard Removed Ledger")
    invoice, receipt = _invoice_with_full_receipt(client, ledger_id)

    # Unallocate the receipt from the invoice first (as the UI would require).
    update = client.put(
        f"/api/payments/{receipt['id']}",
        json={
            "voucher_type": "receipt",
            "amount": 236,
            "mode": "cash",
            "invoice_allocations": [],
        },
    )
    assert update.status_code == 200, update.text

    response = client.delete(f"/api/invoices/{invoice['id']}")
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "cancelled"

    # The now-unallocated receipt can still be saved and reused elsewhere.
    resave = client.put(
        f"/api/payments/{receipt['id']}",
        json={"voucher_type": "receipt", "amount": 236, "mode": "cash"},
    )
    assert resave.status_code == 200, resave.text


def test_invoice_not_active_error_names_invoice_number_not_id(client, db_session):
    """Legacy data (cancelled before this guard existed) should still report a
    useful error — the invoice number, not the internal id — if a save is
    attempted against it."""
    ledger_id = _payment_ledger(client, "Legacy Cancelled Ledger")
    invoice, receipt = _invoice_with_full_receipt(client, ledger_id)

    stored_invoice = db_session.get(Invoice, invoice["id"])
    stored_invoice.status = "cancelled"
    db_session.commit()

    response = client.put(
        f"/api/payments/{receipt['id']}",
        json={
            "voucher_type": "receipt",
            "amount": 236,
            "mode": "cash",
            "invoice_allocations": [
                {"invoice_id": invoice["id"], "allocated_amount": 236}
            ],
        },
    )

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == f"Invoice {invoice['invoice_number']} is not active"


def test_update_existing_mismatched_payment_keeps_same_day_and_edits_amount(client, db_session, payment_in_old_fy):
    payment_in_old_fy.date = datetime(2026, 4, 5, 10, 0)
    db_session.commit()

    response = client.put(
        f"/api/payments/{payment_in_old_fy.id}",
        json={"voucher_type": "receipt", "amount": 250, "date": "2026-04-05T00:00:00", "mode": "cash"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["amount"] == 250
    assert response.json()["financial_year_id"] == 1
    assert response.json()["payment_number"] == "REC-0001"
    db_session.expire_all()
    payment = db_session.get(Payment, payment_in_old_fy.id)
    assert payment.amount == 250
    assert payment.financial_year_id == 1
    assert payment.date.date() == date(2026, 4, 5)


def test_payment_without_date_uses_indian_new_financial_year(client, db_session, monkeypatch, payment_in_old_fy):
    from datetime import timezone
    from src.services import gst_tax_service

    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            instant = datetime(2026, 3, 31, 20, tzinfo=timezone.utc)
            return instant.astimezone(tz) if tz else instant.replace(tzinfo=None)

    monkeypatch.setattr(gst_tax_service, "datetime", FrozenClock)
    ledger_id = payment_in_old_fy.ledger_id
    db_session.get(FinancialYear, 1).is_active = False
    db_session.get(FinancialYear, 2).is_active = True
    db_session.commit()
    response = client.post("/api/payments/", json={
        "ledger_id": ledger_id, "voucher_type": "receipt", "amount": 500,
    })
    assert response.status_code == 200, response.text
    payment = response.json()
    assert payment["date"] == "2026-04-01T01:30:00"
    assert payment["financial_year_id"] == 2
    assert payment["warnings"] == []
    assert db_session.get(Payment, payment["id"]).date == datetime(2026, 4, 1, 1, 30)


@pytest.mark.parametrize("amount", [0.004, 0.001, 0, -0.004])
@pytest.mark.parametrize("voucher_type", ["receipt", "payment"])
def test_payment_amount_that_rounds_to_zero_is_rejected_on_create_and_update(voucher_type, amount):
    with pytest.raises(ValueError, match="greater than 0"):
        PaymentCreate(ledger_id=1, voucher_type=voucher_type, amount=amount)
    with pytest.raises(ValueError, match="greater than 0"):
        PaymentUpdate(voucher_type=voucher_type, amount=amount)


@pytest.mark.parametrize("amount", [0.004, -0.004])
def test_opening_balance_that_rounds_to_zero_is_rejected(amount):
    with pytest.raises(ValueError, match="non-zero"):
        PaymentCreate(ledger_id=1, voucher_type="opening_balance", amount=amount)
    with pytest.raises(ValueError, match="non-zero"):
        PaymentUpdate(voucher_type="opening_balance", amount=amount)


@pytest.mark.parametrize("amount", [0.005, 0.01, 12.5])
def test_payment_amount_of_half_a_paisa_or_more_is_still_accepted(amount):
    assert PaymentCreate(ledger_id=1, voucher_type="receipt", amount=amount).amount == amount
    assert PaymentUpdate(voucher_type="payment", amount=amount).amount == amount


def test_posting_a_receipt_below_half_a_paisa_is_a_422(client):
    response = client.post("/api/payments/", json={"voucher_type": "receipt", "amount": 0.004})
    assert response.status_code == 422, response.text
    assert "greater than 0" in response.text


# ---------------------------------------------------------------------------
# #1316: a timezone-aware date is the India calendar date, in the check and the store
# ---------------------------------------------------------------------------

@pytest.fixture
def two_fys(client):
    from quotation_helpers import GST_MH, create_ledger, ok

    ok(client.put("/api/company/", json={
        "name": "Acme Traders", "address": "1 Market Road", "gst": GST_MH, "phone_number": "9876543210",
        "currency_code": "INR", "email": "hello@acme.example", "website": "", "bank_name": "",
        "branch_name": "", "account_name": "", "account_number": "", "ifsc_code": "",
    }))
    for label, start, active in (("2025-26", 2025, False), ("2026-27", 2026, True)):
        fy = ok(client.post("/api/financial-years/", json={
            "label": label,
            "start_date": f"{start}-04-01",
            "end_date": f"{start + 1}-03-31",
        }), 201)
        if active:
            ok(client.put(f"/api/financial-years/{fy['id']}/activate"))
    return SimpleNamespace(client=client, ledger=create_ledger(client)["id"])


def _post_receipt(s, when: str):
    """POST a receipt and return (response, tzinfo of the date handed to the database)."""
    from sqlalchemy import event

    seen = []

    def capture(_mapper, _connection, target):
        seen.append(target.date.tzinfo)

    event.listen(Payment, "before_insert", capture)
    try:
        response = s.client.post("/api/payments/", json={
            "ledger_id": s.ledger, "voucher_type": "receipt", "amount": 100, "date": when, "mode": "bank",
        })
    finally:
        event.remove(Payment, "before_insert", capture)
    return response, seen


@pytest.mark.parametrize(
    "when",
    [
        "2026-04-01T00:00:00+05:30",  # the issue: midnight IST on 1 April
        "2026-03-31T20:00:00-05:00",  # 01:00 UTC and 06:30 IST on 1 April
        "2026-03-31T19:00:00Z",  # 00:30 IST on 1 April
    ],
)
def test_an_aware_payment_date_is_the_india_calendar_date(two_fys, when):
    s = two_fys
    response, tzinfos = _post_receipt(s, when)

    assert response.status_code == 200, response.text
    # Stored as naive India wall-clock time, not an aware value the database
    # may convert to UTC (which moves a 00:00 IST payment to 18:30 the day before).
    assert tzinfos == [None]
    assert response.json()["date"].startswith("2026-04-01")

    fy_2026 = next(fy for fy in s.client.get("/api/financial-years/").json() if fy["label"].endswith("2026-27"))
    assert response.json()["financial_year_id"] == fy_2026["id"]

    book = s.client.get("/api/ledgers/day-book", params={"from_date": "2026-04-01", "to_date": "2026-04-01"}).json()
    assert [e["entry_type"] for e in book["entries"]] == ["payment"]
    march = s.client.get("/api/ledgers/day-book", params={"from_date": "2026-03-31", "to_date": "2026-03-31"}).json()
    assert march["entries"] == []

    statement = s.client.get(
        f"/api/ledgers/{s.ledger}/statement", params={"from_date": "2026-04-01", "to_date": "2027-03-31"}
    ).json()
    assert statement["opening_balance"] == 0


def test_an_aware_date_that_is_still_31_march_in_india_stays_in_the_old_year(two_fys):
    s = two_fys
    response, tzinfos = _post_receipt(s, "2026-03-31T23:59:00+05:30")

    assert response.status_code == 200, response.text
    assert tzinfos == [None]
    assert response.json()["date"].startswith("2026-03-31T23:59")
    fy_2025 = next(fy for fy in s.client.get("/api/financial-years/").json() if fy["label"].endswith("2025-26"))
    assert response.json()["financial_year_id"] == fy_2025["id"]


def test_editing_a_payment_to_an_aware_date_uses_the_india_calendar_date(two_fys):
    from sqlalchemy import event

    s = two_fys
    created, _ = _post_receipt(s, "2026-04-05T10:00:00")
    assert created.status_code == 200, created.text

    seen = []

    def capture(_mapper, _connection, target):
        seen.append(target.date.tzinfo)

    event.listen(Payment, "before_update", capture)
    try:
        # 01:00 UTC and 06:30 IST on 1 April, so still the 2026-27 year in India.
        response = s.client.put(f"/api/payments/{created.json()['id']}", json={
            "voucher_type": "receipt", "amount": 100, "mode": "bank", "date": "2026-03-31T20:00:00-05:00",
        })
    finally:
        event.remove(Payment, "before_update", capture)

    assert response.status_code == 200, response.text
    assert seen == [None]
    assert response.json()["date"].startswith("2026-04-01T06:30")
    fy_2026 = next(fy for fy in s.client.get("/api/financial-years/").json() if fy["label"].endswith("2026-27"))
    assert response.json()["financial_year_id"] == fy_2026["id"]
