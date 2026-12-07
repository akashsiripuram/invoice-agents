"""A tiny SQLite store of processed invoices.

The Validator reads it to spot duplicates, the Categorizer reads it to learn
each vendor's category and spot unusual amounts or prices, the Communicator
writes email drafts to the outbox and approved invoices to the payment queue,
and the pipeline saves every processed invoice.
"""

import os
import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from models import Invoice

# INVOICES_DB lets tests and demos use a separate file and keep your real history.
DB_PATH = Path(os.getenv("INVOICES_DB", "invoices.db"))


def _add_missing_columns(conn: sqlite3.Connection, table: str, columns: list[str]) -> None:
    """Add TEXT columns that newer versions need to a database created earlier."""
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    for column in columns:
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS invoices (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            vendor_key     TEXT NOT NULL,
            vendor_name    TEXT NOT NULL,
            invoice_number TEXT NOT NULL,
            invoice_date   TEXT,
            total          REAL NOT NULL,
            status         TEXT NOT NULL,
            data_json      TEXT NOT NULL,
            created_at     TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    # Communicator: drafts and notes waiting for a human, and the payment queue.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS outbox (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            invoice_id     INTEGER NOT NULL REFERENCES invoices(id),
            action         TEXT NOT NULL,
            email_to       TEXT,
            subject        TEXT,
            body           TEXT,
            internal_note  TEXT,
            status         TEXT NOT NULL DEFAULT 'draft',
            created_at     TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS payments (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            invoice_id     INTEGER NOT NULL REFERENCES invoices(id),
            vendor_name    TEXT NOT NULL,
            invoice_number TEXT NOT NULL,
            amount         REAL NOT NULL,
            currency       TEXT NOT NULL,
            pay_on         TEXT NOT NULL,
            status         TEXT NOT NULL DEFAULT 'scheduled',
            created_at     TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    # Columns added in later versions.
    _add_missing_columns(conn, "invoices", [
        "category", "category_source",                   # Categorizer
        "action", "result_json",                         # Communicator's plan, all agents' output
        "decision", "decision_note", "decided_at",       # a person's decision (workflow.py)
    ])
    _add_missing_columns(conn, "payments", ["paid_on", "reference"])
    return conn


@contextmanager
def _db(db_path: Path = DB_PATH):
    """Open the database, commit (or roll back) the work, and always close it.

    `with sqlite3.connect(...)` alone commits but does NOT close the connection,
    which keeps the file locked on Windows.
    """
    conn = _connect(db_path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def vendor_key(invoice: Invoice) -> str:
    """Identify a vendor: GSTIN if present (unique), otherwise the normalized name."""
    if invoice.vendor_gstin:
        return "".join(invoice.vendor_gstin.split()).upper()  # "36 AABCB 1234 F1Z9" == "36AABCB1234F1Z9"
    return " ".join(invoice.vendor_name.lower().split())


def find_similar(invoice: Invoice, db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Return stored invoices from the same vendor (for duplicate checks)."""
    with _db(db_path) as conn:
        return conn.execute(
            "SELECT * FROM invoices WHERE vendor_key = ?", (vendor_key(invoice),)
        ).fetchall()


def vendor_history(invoice: Invoice, approved_only: bool = False, db_path: Path = DB_PATH) -> list[Invoice]:
    """Earlier invoices from the same vendor, oldest first.

    approved_only=True keeps only invoices that passed every check or that a
    person approved: the prices the business actually accepted.
    """
    accepted = " AND (status = 'passed' OR decision = 'approved')" if approved_only else ""
    with _db(db_path) as conn:
        rows = conn.execute(
            f"SELECT data_json FROM invoices WHERE vendor_key = ?{accepted} ORDER BY id",
            (vendor_key(invoice),),
        ).fetchall()
    return [Invoice.model_validate_json(row["data_json"]) for row in rows]


def known_category(invoice: Invoice, db_path: Path = DB_PATH) -> str | None:
    """The category this vendor got last time, if it was a real one."""
    with _db(db_path) as conn:
        row = conn.execute(
            """SELECT category FROM invoices
               WHERE vendor_key = ? AND category IS NOT NULL
                 AND category NOT IN ('Other', 'Uncategorized')
               ORDER BY id DESC LIMIT 1""",
            (vendor_key(invoice),),
        ).fetchone()
    return row["category"] if row else None


def save_invoice(
    invoice: Invoice,
    status: str,
    category: str | None = None,
    category_source: str | None = None,
    action: str | None = None,
    result_json: str | None = None,
    db_path: Path = DB_PATH,
) -> int:
    """Store the invoice and return its id."""
    with _db(db_path) as conn:
        cursor = conn.execute(
            """INSERT INTO invoices
               (vendor_key, vendor_name, invoice_number, invoice_date, total, status,
                data_json, category, category_source, action, result_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                vendor_key(invoice),
                invoice.vendor_name,
                invoice.invoice_number,
                invoice.invoice_date,
                invoice.total,
                status,
                invoice.model_dump_json(),
                category,
                category_source,
                action,
                result_json,
            ),
        )
        return cursor.lastrowid


def list_invoices(db_path: Path = DB_PATH) -> list[dict]:
    """Every processed invoice, newest first (used by the UI's History tab)."""
    with _db(db_path) as conn:
        rows = conn.execute(
            """SELECT created_at, vendor_name, invoice_number, invoice_date, total, category, status,
                      decision, decision_note
               FROM invoices ORDER BY id DESC"""
        ).fetchall()
    return [dict(row) for row in rows]


def save_outbox(invoice_id: int, plan, db_path: Path = DB_PATH) -> None:
    """Store an email draft and/or internal note from a CommunicationPlan."""
    with _db(db_path) as conn:
        conn.execute(
            """INSERT INTO outbox (invoice_id, action, email_to, subject, body, internal_note)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                invoice_id,
                plan.action,
                plan.email_to,
                plan.email.subject if plan.email else None,
                plan.email.body if plan.email else None,
                plan.internal_note,
            ),
        )


def queue_payment(invoice_id: int, invoice: Invoice, pay_on: str, db_path: Path = DB_PATH) -> None:
    with _db(db_path) as conn:
        conn.execute(
            """INSERT INTO payments (invoice_id, vendor_name, invoice_number, amount, currency, pay_on)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (invoice_id, invoice.vendor_name, invoice.invoice_number, invoice.total, invoice.currency, pay_on),
        )


def list_outbox(db_path: Path = DB_PATH) -> list[dict]:
    """Drafts and notes, newest first."""
    with _db(db_path) as conn:
        rows = conn.execute(
            """SELECT o.*, i.vendor_name, i.invoice_number
               FROM outbox o JOIN invoices i ON i.id = o.invoice_id
               ORDER BY o.id DESC"""
        ).fetchall()
    return [dict(row) for row in rows]


def payment_state(payment: dict, today: date) -> str:
    """scheduled -> due_today -> overdue, or paid once a person records the payment."""
    if payment["status"] == "paid":
        return "paid"
    pay_on = date.fromisoformat(payment["pay_on"])
    if pay_on < today:
        return "overdue"
    if pay_on == today:
        return "due_today"
    return "scheduled"


def list_payments(today: date | None = None, db_path: Path = DB_PATH) -> list[dict]:
    """All payments, soonest first, each with its current `state`."""
    today = today or date.today()
    with _db(db_path) as conn:
        rows = conn.execute("SELECT * FROM payments ORDER BY pay_on, id").fetchall()
    payments = [dict(row) for row in rows]
    for p in payments:
        p["state"] = payment_state(p, today)
    return payments


def has_payment(invoice_id: int, db_path: Path = DB_PATH) -> bool:
    with _db(db_path) as conn:
        return conn.execute("SELECT 1 FROM payments WHERE invoice_id = ?", (invoice_id,)).fetchone() is not None


def mark_paid(payment_id: int, paid_on: str, reference: str, db_path: Path = DB_PATH) -> None:
    """Record that a person paid this bill (reference = bank UTR or cheque number)."""
    with _db(db_path) as conn:
        conn.execute(
            "UPDATE payments SET status = 'paid', paid_on = ?, reference = ? WHERE id = ?",
            (paid_on, reference, payment_id),
        )


# ---------------------------------------------------------------------------
# A person's decisions (see workflow.py)
# ---------------------------------------------------------------------------


def get_invoice_row(invoice_id: int, db_path: Path = DB_PATH) -> dict | None:
    with _db(db_path) as conn:
        row = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
    return dict(row) if row else None


def pending_decisions(db_path: Path = DB_PATH) -> list[dict]:
    """Held invoices (escalated or waiting on the vendor) that nobody has decided on yet."""
    with _db(db_path) as conn:
        rows = conn.execute(
            """SELECT id, vendor_name, invoice_number, invoice_date, total, status, action, created_at
               FROM invoices
               WHERE decision IS NULL AND action IN ('escalate_internal', 'email_vendor')
               ORDER BY id"""
        ).fetchall()
    return [dict(row) for row in rows]


def set_decision(invoice_id: int, decision: str, note: str, db_path: Path = DB_PATH) -> None:
    with _db(db_path) as conn:
        conn.execute(
            """UPDATE invoices SET decision = ?, decision_note = ?, decided_at = CURRENT_TIMESTAMP
               WHERE id = ?""",
            (decision, note, invoice_id),
        )


def resolve_outbox(invoice_id: int, db_path: Path = DB_PATH) -> None:
    """Close the open drafts and notes for an invoice once a person has decided."""
    with _db(db_path) as conn:
        conn.execute("UPDATE outbox SET status = 'done' WHERE invoice_id = ? AND status = 'draft'", (invoice_id,))


def mark_outbox_done(outbox_id: int, db_path: Path = DB_PATH) -> None:
    """A person sent the email or handled the note."""
    with _db(db_path) as conn:
        conn.execute("UPDATE outbox SET status = 'done' WHERE id = ?", (outbox_id,))


def reset(db_path: Path = DB_PATH) -> None:
    """Delete every stored invoice, draft and payment (handy while testing)."""
    with _db(db_path) as conn:
        conn.execute("DELETE FROM outbox")
        conn.execute("DELETE FROM payments")
        conn.execute("DELETE FROM invoices")
