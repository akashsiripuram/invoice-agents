"""The pipeline: runs the agents in order and saves the result.

Both the command line (run_pipeline.py) and the web UI (app.py) call these
functions, so the agent flow is defined in exactly one place. Each time a
new agent is added, it gets one new line here.
"""

from pathlib import Path

import db
from agents.extractor import extract_invoice
from agents.validator import validate_invoice
from models import Invoice, ValidationReport


def process_invoice(invoice: Invoice, use_llm: bool = True) -> ValidationReport:
    """Run every agent after extraction, then remember the invoice."""
    report = validate_invoice(invoice, use_llm=use_llm)  # Agent 2
    db.save_invoice(invoice, report.status)
    return report


def process_file(path: str | Path, use_llm: bool = True) -> tuple[Invoice, ValidationReport]:
    """Full pipeline for one file: extract, then process."""
    invoice = extract_invoice(path)  # Agent 1
    return invoice, process_invoice(invoice, use_llm=use_llm)
