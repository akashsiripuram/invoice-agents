"""The pipeline: runs the agents in order and saves the result.

Both the command line (run_pipeline.py) and the web UI (app.py) call these
functions, so the agent flow is defined in exactly one place. Each time a
new agent is added, it gets one new line here.
"""

from datetime import date
from pathlib import Path

import db
from agents.categorizer import categorize_invoice
from agents.communicator import plan_communication
from agents.extractor import extract_invoice
from agents.validator import validate_invoice
from models import Invoice, PipelineResult


def process_invoice(
    invoice: Invoice, use_llm: bool = True, db_path: Path = db.DB_PATH, today: date | None = None
) -> PipelineResult:
    """Run every agent after extraction, then remember the invoice.

    `today` is only for tests, so date checks don't depend on when they run.
    """
    validation = validate_invoice(invoice, use_llm=use_llm, today=today, db_path=db_path)  # Agent 2
    category = categorize_invoice(invoice, use_llm=use_llm, db_path=db_path)  # Agent 3

    final_status = validation.status
    if final_status == "passed" and any(a.severity == "warning" for a in category.anomalies):
        final_status = "needs_review"

    plan = plan_communication(invoice, validation, category, final_status, use_llm=use_llm, today=today)  # Agent 4

    result = PipelineResult(
        invoice=invoice, validation=validation, category=category,
        communication=plan, final_status=final_status,
    )

    # Save last, so agents compare against earlier invoices, not this one.
    invoice_id = db.save_invoice(
        invoice, final_status, category.category, category.source,
        action=plan.action, result_json=result.model_dump_json(), db_path=db_path,
    )
    if plan.email or plan.internal_note:
        db.save_outbox(invoice_id, plan, db_path=db_path)
    if plan.action == "queue_payment":
        db.queue_payment(invoice_id, invoice, plan.pay_on, db_path=db_path)
    return result


def process_file(path: str | Path, use_llm: bool = True) -> PipelineResult:
    """Full pipeline for one file: extract, then process."""
    invoice = extract_invoice(path)  # Agent 1
    return process_invoice(invoice, use_llm=use_llm)
