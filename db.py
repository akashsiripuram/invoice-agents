"""A tiny SQLite store of processed invoices.

The Validator reads it to spot duplicates, the Categorizer reads it to learn
each vendor's category and spot unusual amounts or prices, and the pipeline
writes to it after each invoice is processed.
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
    # Columns added later (Categorizer). Add them to databases created earlier.
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(invoices)")}
    for column in ("category", "category_source"):
        if column not in existing:
            conn.execute(f"ALTER TABLE invoices ADD COLUMN {column} TEXT")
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


def vendor_history(invoice: Invoice, db_path: Path = DB_PATH) -> list[Invoice]:
    """Earlier invoices from the same vendor, oldest first."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT data_json FROM invoices WHERE vendor_key = ? ORDER BY id",
            (vendor_key(invoice),),
        ).fetchall()
    return [Invoice.model_validate_json(row["data_json"]) for row in rows]


def known_category(invoice: Invoice, db_path: Path = DB_PATH) -> str | None:
    """The category this vendor got last time, if it was a real one."""
    with _connect(db_path) as conn:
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
) -> None:
    with _connect(db_path) as conn:
        conn.execute(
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


def list_invoices(db_path: Path = DB_PATH) -> list[dict]:
    """Every processed invoice, newest first (used by the UI's History tab)."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            """SELECT created_at, vendor_name, invoice_number, invoice_date, total, category, status
               FROM invoices ORDER BY id DESC"""
        ).fetchall()
    return [dict(row) for row in rows]


def reset(db_path: Path = DB_PATH) -> None:
    """Delete every stored invoice (handy while testing)."""
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM invoices")
