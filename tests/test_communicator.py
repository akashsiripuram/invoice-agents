"""Unit tests for the Communicator (offline, no API key).

The LLM is replaced with a fake where needed.
"""

from datetime import date

import pytest

import agents.communicator as communicator
import db
from agents.communicator import payment_date, plan_communication
from llm import LLMError
from models import (
    Anomaly, CategoryReport, EmailDraft, Invoice, LineItem, ReviewSummary, ValidationIssue, ValidationReport,
)
from pipeline import process_invoice

TODAY = date(2026, 12, 7)


def make_invoice(**overrides) -> Invoice:
    data = dict(
        vendor_name="CloudNest Software Solutions",
        vendor_gstin="29AAGCC5678K1ZZ",
        vendor_email="billing@cloudnest.example",
        invoice_number="CN-1",
        invoice_date="2026-12-01",
        due_date="2026-12-20",
        currency="INR",
        line_items=[LineItem(description="Team Plan", quantity=1, unit_price=1000, amount=1000)],
        subtotal=1000,
        tax_amount=180,
        total=1180,
    )
    data.update(overrides)
    return Invoice(**data)


def validation(*issues, review=None) -> ValidationReport:
    status = "failed" if any(i.severity == "error" for i in issues) else ("needs_review" if issues else "passed")
    return ValidationReport(invoice_number="CN-1", vendor_name="CloudNest", status=status,
                            issues=list(issues), review=review)


def issue(code, severity="error", message=None) -> ValidationIssue:
    return ValidationIssue(code=code, severity=severity, field="x", message=message or f"{code} problem")


def category(*anomalies) -> CategoryReport:
    return CategoryReport(category="Software & Subscriptions", source="llm", confidence="high", reason="r",
                          itc_status="eligible", itc_note="n", anomalies=list(anomalies))


def anomaly(code, severity="warning") -> Anomaly:
    return Anomaly(code=code, severity=severity, message=f"{code} found")


@pytest.fixture
def fake_llm(monkeypatch):
    calls = []

    def fake(system, content, output_format, label=""):
        calls.append(content)
        return EmailDraft(subject="Query on invoice CN-1", body="Dear CloudNest team, ... Accounts Payable Team")

    monkeypatch.setattr(communicator, "ask_structured", fake)
    return calls


def plan(inv, val, cat, use_llm=False):
    """Work out the final status the way the pipeline does, then plan."""
    final_status = val.status
    if final_status == "passed" and any(a.severity == "warning" for a in cat.anomalies):
        final_status = "needs_review"
    return plan_communication(inv, val, cat, final_status, use_llm=use_llm, today=TODAY)


# --- choosing the action -------------------------------------------------------


def test_clean_invoice_is_queued_on_due_date():
    p = plan(make_invoice(), validation(), category())
    assert p.action == "queue_payment"
    assert p.pay_on == "2026-12-20"
    assert p.email is None


def test_new_vendor_payment_gets_bank_check_note():
    p = plan(make_invoice(), validation(), category(anomaly("NEW_VENDOR", "info")))
    assert p.action == "queue_payment"
    assert "bank details" in p.internal_note


def test_duplicate_is_rejected_with_template_notice(fake_llm):
    p = plan(make_invoice(), validation(issue("DUPLICATE")), category(), use_llm=True)
    assert p.action == "reject_duplicate"
    assert p.email_source == "template"
    assert "CN-1" in p.email.subject
    assert fake_llm == []  # no LLM needed for a fixed notice


def test_math_error_emails_vendor_with_llm(fake_llm):
    review = ReviewSummary(recommended_action="ask_vendor", likely_cause="typo", explanation="e",
                           questions_for_vendor=["Should it be 1,500?"])
    p = plan(make_invoice(), validation(issue("LINE_MATH", message="3 x 500 = 1,500, not 1,800"), review=review),
             category(), use_llm=True)
    assert p.action == "email_vendor"
    assert p.email_source == "llm"
    assert p.email_to == "billing@cloudnest.example"
    assert "1,800" in fake_llm[0] and "Should it be 1,500?" in fake_llm[0]  # facts passed to the LLM


def test_template_email_when_llm_off():
    p = plan(make_invoice(), validation(issue("LINE_MATH", message="3 x 500 = 1,500, not 1,800")), category())
    assert p.email_source == "template"
    assert "1,800" in p.email.body
    assert p.email.body.startswith("Dear CloudNest Software Solutions team")


def test_template_email_when_llm_fails(monkeypatch):
    def broken(*args, **kwargs):
        raise LLMError("busy")

    monkeypatch.setattr(communicator, "ask_structured", broken)
    p = plan(make_invoice(), validation(issue("GSTIN_CHECKSUM")), category(), use_llm=True)
    assert p.action == "email_vendor"
    assert p.email_source == "template"


def test_price_increase_asks_approver_first():
    """Someone may have agreed the new price, so the approver decides before the vendor is asked."""
    p = plan(make_invoice(), validation(), category(anomaly("PRICE_INCREASE")))
    assert p.action == "escalate_internal"
    assert p.email is None
    assert "If the new price was agreed, approve" in p.internal_note


def test_amount_spike_escalates_internally():
    p = plan(make_invoice(), validation(), category(anomaly("AMOUNT_SPIKE")))
    assert p.action == "escalate_internal"
    assert "AMOUNT_SPIKE found" in p.internal_note
    assert p.email is None  # internal concern: nothing goes to the vendor


def test_vendor_email_plus_internal_note():
    p = plan(make_invoice(), validation(issue("LINE_MATH")), category(anomaly("LARGE_AMOUNT")))
    assert p.action == "email_vendor"
    assert "LARGE_AMOUNT found" in p.internal_note
    assert "LARGE_AMOUNT" not in p.email.body  # internal concerns stay internal


def test_extraction_note_escalates():
    p = plan(make_invoice(), validation(issue("EXTRACTION_NOTE", "warning")), category())
    assert p.action == "escalate_internal"


def test_missing_vendor_email_still_drafts():
    p = plan(make_invoice(vendor_email=None), validation(issue("LINE_MATH")), category())
    assert p.email_to is None
    assert p.email is not None


# --- payment dates -------------------------------------------------------------


def test_overdue_invoice_paid_today():
    assert payment_date(make_invoice(due_date="2026-11-01"), TODAY) == "2026-12-07"


def test_no_due_date_uses_30_day_terms():
    assert payment_date(make_invoice(due_date=None, invoice_date="2026-12-01"), TODAY) == "2026-12-31"


# --- full pipeline ---------------------------------------------------------------


def test_pipeline_fills_outbox_and_payment_queue(tmp_path):
    db_path = tmp_path / "test.db"
    clean = make_invoice(due_date="2027-01-15")
    process_invoice(clean, use_llm=False, db_path=db_path, today=TODAY)  # -> payment queue
    process_invoice(clean, use_llm=False, db_path=db_path, today=TODAY)  # duplicate -> outbox

    payments = db.list_payments(db_path=db_path)
    outbox = db.list_outbox(db_path)
    assert [p["invoice_number"] for p in payments] == ["CN-1"]
    assert payments[0]["pay_on"] == "2027-01-15"
    actions = [o["action"] for o in outbox]
    assert "reject_duplicate" in actions

    db.reset(db_path)
    assert db.list_payments(db_path=db_path) == [] and db.list_outbox(db_path) == []
