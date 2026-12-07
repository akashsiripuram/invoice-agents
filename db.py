"""A tiny SQLite store of processed invoices.

The Validator reads it to spot duplicates, the Categorizer reads it to learn
each vendor's category and spot unusual amounts or prices, the Communicator
writes email drafts to the outbox and approved invoices to the payment queue,
and the pipeline saves every processed invoice.
"""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from models import Invoice

# INVOICES_DB lets tests and demos use a separate file and keep your real history.
DB_PATH = Path(os.getenv("INVOICES_DB", "invoices.db"))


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
    # Columns added later (Categorizer). Add them to databases created earlier.
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(invoices)")}
    for column in ("category", "category_source"):
        if column not in existing:
            conn.execute(f"ALTER TABLE invoices ADD COLUMN {column} TEXT")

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
        return invoice.vendor_gstin.strip().upper()
    return " ".join(invoice.vendor_name.lower().split())


def find_similar(invoice: Invoice, db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Return stored invoices from the same vendor (for duplicate checks)."""
    with _db(db_path) as conn:
        return conn.execute(
            "SELECT * FROM invoices WHERE vendor_key = ?", (vendor_key(invoice),)
        ).fetchall()


def vendor_history(invoice: Invoice, db_path: Path = DB_PATH) -> list[Invoice]:
    """Earlier invoices from the same vendor, oldest first."""
    with _db(db_path) as conn:
        rows = conn.execute(
            "SELECT data_json FROM invoices WHERE vendor_key = ? ORDER BY id",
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
    db_path: Path = DB_PATH,
) -> int:
    """Store the invoice and return its id."""
    with _db(db_path) as conn:
        cursor = conn.execute(
            """INSERT INTO invoices
               (vendor_key, vendor_name, invoice_number, invoice_date, total, status,
                data_json, category, category_source)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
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
            ),
        )
        return cursor.lastrowid


def list_invoices(db_path: Path = DB_PATH) -> list[dict]:
    """Every processed invoice, newest first (used by the UI's History tab)."""
    with _db(db_path) as conn:
        rows = conn.execute(
            """SELECT created_at, vendor_name, invoice_number, invoice_date, total, category, status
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


def list_payments(db_path: Path = DB_PATH) -> list[dict]:
    """Scheduled payments, soonest first."""
    with _db(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM payments ORDER BY pay_on, id"
        ).fetchall()
    return [dict(row) for row in rows]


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
