"""Remember which serial units cancelling a purchase voided (#1353).

Cancelling a purchase voids its in-stock units, and restoring it revived every
void unit linked to it, including one written off or returned to the supplier
before the cancel. product_serials.voided_by_cancel marks the units the cancel
voided, so restore revives exactly those.

Additive and safe on existing data. A purchase already cancelled has no record of
what its cancel voided, so the void units linked to a cancelled purchase are
marked: restoring it behaves as before. Running it again is harmless.
"""

from sqlalchemy import text


def up(conn) -> None:
    conn.execute(text(
        "ALTER TABLE product_serials "
        "ADD COLUMN IF NOT EXISTS voided_by_cancel BOOLEAN NOT NULL DEFAULT FALSE"
    ))
    conn.execute(text(
        "UPDATE product_serials SET voided_by_cancel = TRUE "
        "WHERE status = 'void' AND voided_by_cancel = FALSE AND purchase_invoice_id IN ("
        "SELECT id FROM invoices WHERE voucher_type = 'purchase' AND status = 'cancelled')"
    ))


def down(conn) -> None:
    conn.execute(text("ALTER TABLE product_serials DROP COLUMN IF EXISTS voided_by_cancel"))
