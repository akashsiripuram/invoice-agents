"""Tests for a person's decisions and payment tracking (offline, no API key)."""

import sqlite3
from datetime import date

import pytest

import db
import workflow
from models import Invoice, LineItem
from pipeline import process_invoice
from workflow import WorkflowError

TODAY = date(2026, 12, 7)
GSTIN = "36AABCB1234F1Z9"


def ganesh(number: str, bulb_price: float, date_: str = "2026-11-28") -> Invoice:
    """Hardware bills from one vendor; only the bulb price changes."""
    bulbs, boards = 50 * bulb_price, 4200
    subtotal = bulbs + boards
    tax = round(subtotal * 0.18, 2)
    return Invoice(
        vendor_name="Ganesh Hardware Stores", vendor_gstin=GSTIN, invoice_number=number,
        invoice_date=date_, due_date="2026-12-26", currency="INR",
        line_items=[LineItem(description="LED Bulb 9W", quantity=50, unit_price=bulb_price, amount=bulbs),
                    LineItem(description="Extension Board", quantity=10, unit_price=420, amount=boards)],
        subtotal=subtotal, tax_amount=tax, total=subtotal + tax,
    )


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


def run(inv, db_path):
    return process_invoice(inv, use_llm=False, db_path=db_path, today=TODAY)


def codes(result):
    return {a.code for a in result.category.anomalies}


def held_id(db_path) -> int:
    pending = db.pending_decisions(db_path=db_path)
    assert len(pending) == 1
    return pending[0]["id"]


# --- price increase: approver decides ----------------------------------------------


def test_price_increase_waits_for_a_decision(db_path):
    run(ganesh("G-1", 95), db_path)
    result = run(ganesh("G-2", 115), db_path)
    assert "PRICE_INCREASE" in codes(result)
    assert result.communication.action == "escalate_internal"
    assert db.pending_decisions(db_path=db_path)[0]["invoice_number"] == "G-2"


def test_approve_schedules_payment_and_new_price_becomes_normal(db_path):
    run(ganesh("G-1", 95), db_path)
    run(ganesh("G-2", 115), db_path)
    invoice_id = held_id(db_path)

    pay_on = workflow.approve(invoice_id, "Price increase agreed with vendor on 1 Dec", today=TODAY, db_path=db_path)

    assert pay_on == "2026-12-26"
    assert [p["invoice_number"] for p in db.list_payments(db_path=db_path)] == ["G-1", "G-2"]
    assert db.pending_decisions(db_path=db_path) == []
    row = db.get_invoice_row(invoice_id, db_path=db_path)
    assert row["decision"] == "approved" and "agreed" in row["decision_note"]  # audit trail
    assert all(o["status"] == "done" for o in db.list_outbox(db_path=db_path) if o["invoice_id"] == invoice_id)

    # The next bill at 115 is no longer unusual.
    assert "PRICE_INCREASE" not in codes(run(ganesh("G-3", 115, "2026-12-05"), db_path))


def test_query_vendor_drafts_email_and_wrong_price_stays_unusual(db_path):
    run(ganesh("G-1", 95), db_path)
    run(ganesh("G-2", 115), db_path)
    invoice_id = held_id(db_path)

    plan = workflow.query_vendor(invoice_id, "We never agreed this price", use_llm=False, db_path=db_path)

    assert plan.action == "email_vendor"
    assert "115.00 per unit" in plan.email.body  # the price change is now raised with the vendor
    assert db.list_payments(db_path=db_path)[-1]["invoice_number"] == "G-1"  # G-2 not paid
    drafts = [o for o in db.list_outbox(db_path=db_path) if o["invoice_id"] == invoice_id and o["status"] == "draft"]
    assert len(drafts) == 1 and drafts[0]["subject"]

    # The queried price never became "normal": the next bill at 115 is flagged again.
    assert "PRICE_INCREASE" in codes(run(ganesh("G-3", 115, "2026-12-05"), db_path))


def test_reject(db_path):
    run(ganesh("G-1", 95), db_path)
    run(ganesh("G-2", 115), db_path)
    invoice_id = held_id(db_path)
    workflow.reject(invoice_id, "Not our order", db_path=db_path)
    assert db.get_invoice_row(invoice_id, db_path=db_path)["decision"] == "rejected"
    assert len(db.list_payments(db_path=db_path)) == 1


def test_cannot_decide_twice(db_path):
    run(ganesh("G-1", 95), db_path)
    run(ganesh("G-2", 115), db_path)
    invoice_id = held_id(db_path)
    workflow.approve(invoice_id, "ok", today=TODAY, db_path=db_path)
    with pytest.raises(WorkflowError, match="already decided"):
        workflow.reject(invoice_id, "changed my mind", db_path=db_path)


def test_math_error_invoice_can_be_approved_too(db_path):
    """The approver may accept a small error (e.g. the vendor confirmed by phone)."""
    inv = ganesh("G-9", 95)
    inv.line_items[0].amount += 10  # math error
    result = run(inv, db_path)
    assert result.communication.action == "email_vendor"
    workflow.approve(held_id(db_path), "Vendor confirmed by phone; difference is ₹10", today=TODAY, db_path=db_path)
    assert db.list_payments(db_path=db_path)[0]["invoice_number"] == "G-9"


# --- payment tracking ----------------------------------------------------------------


def test_payment_state_follows_the_date():
    p = {"status": "scheduled", "pay_on": "2026-12-26"}
    assert db.payment_state(p, date(2026, 12, 20)) == "scheduled"
    assert db.payment_state(p, date(2026, 12, 26)) == "due_today"
    assert db.payment_state(p, date(2026, 12, 30)) == "overdue"
    assert db.payment_state({**p, "status": "paid"}, date(2026, 12, 30)) == "paid"


def test_record_payment(db_path):
    run(ganesh("G-1", 95), db_path)
    payment = db.list_payments(today=date(2026, 12, 30), db_path=db_path)[0]
    assert payment["state"] == "overdue"

    workflow.record_payment(payment["id"], " UTR123456789 ", paid_on=date(2026, 12, 30), db_path=db_path)

    payment = db.list_payments(today=date(2026, 12, 30), db_path=db_path)[0]
    assert payment["state"] == "paid"
    assert payment["reference"] == "UTR123456789" and payment["paid_on"] == "2026-12-30"


def test_payment_needs_a_reference(db_path):
    run(ganesh("G-1", 95), db_path)
    with pytest.raises(WorkflowError, match="bank reference"):
        workflow.record_payment(db.list_payments(db_path=db_path)[0]["id"], "  ", db_path=db_path)


# --- older databases -----------------------------------------------------------------


def test_old_database_gets_new_columns(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:  # the original table, before Categorizer/decisions
        conn.execute("""CREATE TABLE invoices (id INTEGER PRIMARY KEY AUTOINCREMENT, vendor_key TEXT NOT NULL,
                        vendor_name TEXT NOT NULL, invoice_number TEXT NOT NULL, invoice_date TEXT,
                        total REAL NOT NULL, status TEXT NOT NULL, data_json TEXT NOT NULL,
                        created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    conn.close()
    run(ganesh("G-1", 95), path)  # works on the old file
    row = db.get_invoice_row(1, db_path=path)
    assert {"category", "action", "decision", "result_json"} <= set(row)
