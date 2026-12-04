"""Cancelling and restoring a purchase leaves a written-off unit written off (#1353).

Cancel used to take the purchase's full quantity off stock while voiding only the
units still in stock, and restore revived every void unit linked to the purchase,
written-off ones included. Either way stock stopped matching the in-stock serials.
"""

from decimal import Decimal

from test_serials import (
    _create_invoice,
    _create_ledger,
    _create_product,
    _inventory_quantity,
    _product_put_payload,
    _serial_row,
    _stock_of,
    _update_invoice,
    assert_serial_invariant,
)

from src.models.product import Product
from src.models.product_serial import STATUS_IN_STOCK, STATUS_VOID


def _purchase_with_x2_written_off(client, db_session, sku):
    supplier = _create_ledger(client, name=f"{sku} Supplier")
    product = _create_product(client, db_session, sku=sku)
    _stock_of(client, supplier, product, ["Y1"])
    purchase = _create_invoice(client, supplier, "purchase", product, 2, ["X1", "X2"])
    response = client.post(
        "/api/inventory/adjust",
        json={"product_id": product, "quantity": -1, "serial_numbers": ["X2"], "note": "lost"},
    )
    assert response.status_code == 200, response.text
    assert _serial_row(db_session, "X2").status == STATUS_VOID
    assert assert_serial_invariant(db_session, product) == 2
    return product, purchase


def test_cancel_removes_only_the_units_still_in_stock(client, db_session):
    product, purchase = _purchase_with_x2_written_off(client, db_session, "SER-1353-CANCEL")

    response = client.delete(f"/api/invoices/{purchase['id']}")
    assert response.status_code == 200, response.text

    assert _inventory_quantity(db_session, product) == Decimal("1")
    assert assert_serial_invariant(db_session, product) == 1
    assert _serial_row(db_session, "Y1").status == STATUS_IN_STOCK
    assert _serial_row(db_session, "X1").status == STATUS_VOID
    assert _serial_row(db_session, "X2").status == STATUS_VOID


def test_restore_revives_only_the_units_the_cancel_voided(client, db_session):
    product, purchase = _purchase_with_x2_written_off(client, db_session, "SER-1353-RESTORE")
    assert client.delete(f"/api/invoices/{purchase['id']}").status_code == 200

    response = client.post(f"/api/invoices/{purchase['id']}/restore")
    assert response.status_code == 200, response.text

    assert _inventory_quantity(db_session, product) == Decimal("2")
    assert assert_serial_invariant(db_session, product) == 2
    assert _serial_row(db_session, "Y1").status == STATUS_IN_STOCK
    assert _serial_row(db_session, "X1").status == STATUS_IN_STOCK
    written_off = _serial_row(db_session, "X2")
    assert written_off.status == STATUS_VOID
    assert written_off.note == "lost"


def test_a_second_cancel_and_restore_still_holds_the_invariant(client, db_session):
    product, purchase = _purchase_with_x2_written_off(client, db_session, "SER-1353-TWICE")
    for _ in range(2):
        assert client.delete(f"/api/invoices/{purchase['id']}").status_code == 200
        assert assert_serial_invariant(db_session, product) == 1
        assert client.post(f"/api/invoices/{purchase['id']}/restore").status_code == 200
        assert assert_serial_invariant(db_session, product) == 2
    assert _serial_row(db_session, "X2").status == STATUS_VOID


def test_a_purchase_with_every_unit_in_stock_cancels_and_restores_as_before(client, db_session):
    supplier = _create_ledger(client, name="SER-1353-PLAIN Supplier")
    product = _create_product(client, db_session, sku="SER-1353-PLAIN")
    purchase = _create_invoice(client, supplier, "purchase", product, 2, ["P1", "P2"])

    assert client.delete(f"/api/invoices/{purchase['id']}").status_code == 200
    assert assert_serial_invariant(db_session, product) == 0
    assert client.post(f"/api/invoices/{purchase['id']}/restore").status_code == 200
    assert assert_serial_invariant(db_session, product) == 2


def _tracking_off(client, product):
    response = client.put(
        f"/api/products/{product}",
        json=_product_put_payload(track_serials=False, serial_numbers=None),
    )
    assert response.status_code == 200, response.text


def test_units_added_while_tracking_was_off_move_with_the_cancel(client, db_session):
    supplier = _create_ledger(client, name="SER-1353-UNTRACKED Supplier")
    product = _create_product(client, db_session, sku="SER-1353-UNTRACKED")
    purchase = _create_invoice(client, supplier, "purchase", product, 2, ["U1", "U2"])
    _tracking_off(client, product)
    _update_invoice(client, purchase["id"], supplier, "purchase", product, 3)
    assert _inventory_quantity(db_session, product) == Decimal("3")

    assert client.delete(f"/api/invoices/{purchase['id']}").status_code == 200
    assert _inventory_quantity(db_session, product) == Decimal("0")

    assert client.post(f"/api/invoices/{purchase['id']}/restore").status_code == 200
    assert _inventory_quantity(db_session, product) == Decimal("3")


def test_untracked_units_and_a_written_off_unit_together(client, db_session):
    supplier = _create_ledger(client, name="SER-1353-MIXED Supplier")
    product = _create_product(client, db_session, sku="SER-1353-MIXED")
    purchase = _create_invoice(client, supplier, "purchase", product, 2, ["M1", "M2"])
    response = client.post(
        "/api/inventory/adjust",
        json={"product_id": product, "quantity": -1, "serial_numbers": ["M2"], "note": "lost"},
    )
    assert response.status_code == 200, response.text
    _tracking_off(client, product)
    _update_invoice(client, purchase["id"], supplier, "purchase", product, 3)
    assert _inventory_quantity(db_session, product) == Decimal("2")

    assert client.delete(f"/api/invoices/{purchase['id']}").status_code == 200
    assert _inventory_quantity(db_session, product) == Decimal("0")
    assert client.post(f"/api/invoices/{purchase['id']}/restore").status_code == 200
    assert _inventory_quantity(db_session, product) == Decimal("2")


def test_a_purchase_saved_untracked_cancels_in_full_after_tracking_is_enabled(client, db_session):
    supplier = _create_ledger(client, name="SER-1353-LATE Supplier")
    product = _create_product(client, db_session, sku="SER-1353-LATE", track_serials=False)
    purchase = _create_invoice(client, supplier, "purchase", product, 3)
    db_session.query(Product).filter(Product.id == product).update({"track_serials": True})
    db_session.commit()

    assert client.delete(f"/api/invoices/{purchase['id']}").status_code == 200
    assert _inventory_quantity(db_session, product) == Decimal("0")
    assert client.post(f"/api/invoices/{purchase['id']}/restore").status_code == 200
    assert _inventory_quantity(db_session, product) == Decimal("3")


def test_quantity_edited_below_the_linked_rows_with_tracking_off(client, db_session):
    supplier = _create_ledger(client, name="SER-1353-EDITED Supplier")
    product = _create_product(client, db_session, sku="SER-1353-EDITED")
    purchase = _create_invoice(client, supplier, "purchase", product, 2, ["E1", "E2"])
    _tracking_off(client, product)
    _update_invoice(client, purchase["id"], supplier, "purchase", product, 1)
    assert _inventory_quantity(db_session, product) == Decimal("1")
    db_session.query(Product).filter(Product.id == product).update({"track_serials": True})
    db_session.commit()

    assert client.delete(f"/api/invoices/{purchase['id']}").status_code == 200
    assert _inventory_quantity(db_session, product) == Decimal("0")
    assert client.post(f"/api/invoices/{purchase['id']}/restore").status_code == 200
    assert _inventory_quantity(db_session, product) == Decimal("1")


def _purchase_edited_below_rows_then_tracking_back_on(client, db_session, sku):
    """Buy R1 and R2, edit the bill to 1 with tracking off, then re-enable tracking
    through the product save keeping R1, so ``keep_only`` voids R2."""
    supplier = _create_ledger(client, name=f"{sku} Supplier")
    product = _create_product(client, db_session, sku=sku)
    purchase = _create_invoice(client, supplier, "purchase", product, 2, ["R1", "R2"])
    _tracking_off(client, product)
    _update_invoice(client, purchase["id"], supplier, "purchase", product, 1)
    response = client.put(
        f"/api/products/{product}",
        json=_product_put_payload(track_serials=True, serial_numbers=["R1"]),
    )
    assert response.status_code == 200, response.text
    assert _inventory_quantity(db_session, product) == Decimal("1")
    assert assert_serial_invariant(db_session, product) == 1
    return product, purchase


def test_cancel_after_tracking_reenabled_below_the_linked_rows(client, db_session):
    product, purchase = _purchase_edited_below_rows_then_tracking_back_on(
        client, db_session, "SER-1353-REENABLE"
    )

    assert client.delete(f"/api/invoices/{purchase['id']}").status_code == 200
    assert _inventory_quantity(db_session, product) == Decimal("0")
    assert assert_serial_invariant(db_session, product) == 0

    assert client.post(f"/api/invoices/{purchase['id']}/restore").status_code == 200
    assert _inventory_quantity(db_session, product) == assert_serial_invariant(
        db_session, product
    )


def test_cancel_after_reenable_and_a_write_off_adds_no_stock(client, db_session):
    product, purchase = _purchase_edited_below_rows_then_tracking_back_on(
        client, db_session, "SER-1353-REENABLE-WO"
    )
    response = client.post(
        "/api/inventory/adjust",
        json={"product_id": product, "quantity": -1, "serial_numbers": ["R1"], "note": "lost"},
    )
    assert response.status_code == 200, response.text
    assert _inventory_quantity(db_session, product) == Decimal("0")
    assert assert_serial_invariant(db_session, product) == 0

    assert client.delete(f"/api/invoices/{purchase['id']}").status_code == 200
    assert _inventory_quantity(db_session, product) == Decimal("0")
    assert assert_serial_invariant(db_session, product) == 0

    assert client.post(f"/api/invoices/{purchase['id']}/restore").status_code == 200
    assert _inventory_quantity(db_session, product) == Decimal("0")
    assert assert_serial_invariant(db_session, product) == 0
