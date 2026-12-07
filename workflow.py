"""What a person does after the agents: decide on held invoices and record payments.

The agents never approve or pay anything on their own. When they hold an
invoice (escalated to an approver, or waiting on the vendor), a person picks
one of three decisions here, and the choice is recorded with a note
(an audit trail):

  approve        -> pay it after all (e.g. "price change was agreed")
  query_vendor   -> draft an email asking the vendor about the problems
  reject         -> don't pay (e.g. not our order)

Approved invoices also become the reference for future price checks: the
Categorizer only compares new invoices with prices the business accepted.
"""

from datetime import date
from pathlib import Path

import db
from agents.communicator import draft_vendor_email, payment_date, split_issues
from models import CommunicationPlan, PipelineResult


class WorkflowError(Exception):
    """The requested action doesn't fit the invoice's current state."""


def load_result(invoice_id: int, db_path: Path = db.DB_PATH) -> PipelineResult:
    row = db.get_invoice_row(invoice_id, db_path=db_path)
    if row is None or not row.get("result_json"):
        raise WorkflowError(f"Invoice {invoice_id} not found (or processed before decisions existed).")
    return PipelineResult.model_validate_json(row["result_json"])


def _check_pending(invoice_id: int, db_path: Path) -> dict:
    row = db.get_invoice_row(invoice_id, db_path=db_path)
    if row is None:
        raise WorkflowError(f"Invoice {invoice_id} not found.")
    if row["decision"]:
        raise WorkflowError(f"Invoice {row['invoice_number']} was already decided: {row['decision']}.")
    return row


def approve(invoice_id: int, note: str, today: date | None = None, db_path: Path = db.DB_PATH) -> str:
    """Approve a held invoice: schedule the payment and close its open drafts. Returns the pay date."""
    _check_pending(invoice_id, db_path)
    result = load_result(invoice_id, db_path)
    pay_on = payment_date(result.invoice, today or date.today())
    db.set_decision(invoice_id, "approved", note, db_path=db_path)
    if not db.has_payment(invoice_id, db_path=db_path):
        db.queue_payment(invoice_id, result.invoice, pay_on, db_path=db_path)
    db.resolve_outbox(invoice_id, db_path=db_path)
    return pay_on


def query_vendor(invoice_id: int, note: str, use_llm: bool = True, db_path: Path = db.DB_PATH) -> CommunicationPlan:
    """Ask the vendor about the problems, including price increases. Returns the drafted plan."""
    _check_pending(invoice_id, db_path)
    result = load_result(invoice_id, db_path)
    problems, _ = split_issues(result.validation, result.category, include_price_changes=True)
    if not problems:
        raise WorkflowError("There is nothing to ask the vendor about. Approve or reject it instead.")
    questions = result.validation.review.questions_for_vendor if result.validation.review else []
    email, source = draft_vendor_email(result.invoice, problems, questions, use_llm)
    plan = CommunicationPlan(
        action="email_vendor",
        summary="Approver queried the vendor. Payment on hold until they reply.",
        email_to=result.invoice.vendor_email,
        email=email,
        email_source=source,
    )
    db.resolve_outbox(invoice_id, db_path=db_path)  # the old note is answered by this decision
    db.save_outbox(invoice_id, plan, db_path=db_path)
    db.set_decision(invoice_id, "queried", note, db_path=db_path)
    return plan


def reject(invoice_id: int, note: str, db_path: Path = db.DB_PATH) -> None:
    """Don't pay this invoice."""
    _check_pending(invoice_id, db_path)
    db.set_decision(invoice_id, "rejected", note, db_path=db_path)
    db.resolve_outbox(invoice_id, db_path=db_path)


def record_payment(payment_id: int, reference: str, paid_on: date | None = None,
                   db_path: Path = db.DB_PATH) -> None:
    """A person paid the bill through the bank; record the bank reference (UTR)."""
    reference = reference.strip()
    if not reference:
        raise WorkflowError("Enter the bank reference (UTR or cheque number) so the payment can be traced.")
    db.mark_paid(payment_id, (paid_on or date.today()).isoformat(), reference, db_path=db_path)
