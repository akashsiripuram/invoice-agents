"""A tiny SQLite store of processed invoices.

The Validator reads it to spot duplicates; the pipeline writes to it after
each invoice is processed. Later, the Communicator agent will use it too.
"""

import sqlite3
from pathlib import Path

from models import Invoice

DB_PATH = Path("invoices.db")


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
    return conn


def vendor_key(invoice: Invoice) -> str:
    """Identify a vendor: GSTIN if present (unique), otherwise the normalized name."""
    if invoice.vendor_gstin:
        return invoice.vendor_gstin.strip().upper()
    return " ".join(invoice.vendor_name.lower().split())


def find_similar(invoice: Invoice, db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Return stored invoices from the same vendor (for duplicate checks)."""
    with _connect(db_path) as conn:
        return conn.execute(
            "SELECT * FROM invoices WHERE vendor_key = ?", (vendor_key(invoice),)
        ).fetchall()


def save_invoice(invoice: Invoice, status: str, db_path: Path = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """INSERT INTO invoices
               (vendor_key, vendor_name, invoice_number, invoice_date, total, status, data_json)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                vendor_key(invoice),
                invoice.vendor_name,
                invoice.invoice_number,
                invoice.invoice_date,
                invoice.total,
                status,
                invoice.model_dump_json(),
            ),
        )


def list_invoices(db_path: Path = DB_PATH) -> list[dict]:
    """Every processed invoice, newest first (used by the UI's History tab)."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            """SELECT created_at, vendor_name, invoice_number, invoice_date, total, status
               FROM invoices ORDER BY id DESC"""
        ).fetchall()
    return [dict(row) for row in rows]


def reset(db_path: Path = DB_PATH) -> None:
    """Delete every stored invoice (handy while testing)."""
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM invoices")
