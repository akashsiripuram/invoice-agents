"""Run the agent pipeline: Extractor -> Validator -> save.

Usage:
    python run_pipeline.py                  # every file in samples/
    python run_pipeline.py my_invoice.pdf   # specific files
    python run_pipeline.py --reset          # forget previously processed invoices first
    python run_pipeline.py --no-llm         # rule checks only (no LLM review)
    python run_pipeline.py --skip-extract   # re-validate saved output/*.json (no extraction calls)

Each run remembers processed invoices in invoices.db, so running the same
files twice will (correctly) flag them as duplicates. Use --reset to start fresh.
"""

import argparse
import sys
from pathlib import Path

import config
import db
from agents.extractor import extract_invoice
from llm import LLMAuthError, LLMConnectionError, LLMError, LLMRateLimitError
from models import Invoice, PipelineResult
from pipeline import process_invoice

SUPPORTED = {".pdf", ".txt", ".png", ".jpg", ".jpeg", ".webp", ".gif"}
OUTPUT_DIR = Path("output")
STATUS_ICON = {"passed": "PASSED", "needs_review": "NEEDS REVIEW", "failed": "FAILED"}


def load_invoices(args) -> list[tuple[str, Invoice]]:
    """Return (name, Invoice) pairs, either by extracting files or loading saved JSON."""
    if args.skip_extract:
        files = sorted(p for p in OUTPUT_DIR.glob("*.json") if not p.name.endswith(".report.json"))
        if not files:
            sys.exit("No saved invoices in output/. Run without --skip-extract first.")
        return [(p.stem, Invoice.model_validate_json(p.read_text(encoding="utf-8"))) for p in files]

    if args.files:
        files = [Path(f) for f in args.files]
    else:
        files = sorted(p for p in Path("samples").iterdir() if p.suffix.lower() in SUPPORTED)

    results = []
    for path in files:
        print(f"Extracting {path.name} ...")
        try:
            invoice = extract_invoice(path)
        except (LLMAuthError, LLMRateLimitError, LLMConnectionError):
            raise  # affects every file: handled in main()
        except LLMError as e:
            print(f"  FAILED: {e}")
            continue
        (OUTPUT_DIR / f"{path.stem}.json").write_text(invoice.model_dump_json(indent=2), encoding="utf-8")
        results.append((path.stem, invoice))
    return results


def print_report(name: str, result: PipelineResult) -> None:
    invoice, report, cat = result.invoice, result.validation, result.category
    print(f"\n=== {name} ===")
    print(f"  {invoice.vendor_name} | #{invoice.invoice_number} | {invoice.currency} {invoice.total:,.2f}")
    print(f"  Status: {STATUS_ICON[result.final_status]}")

    print("  Validation:")
    if not report.issues:
        print("    all checks passed")
    for issue in report.issues:
        print(f"    [{issue.severity.upper()}] {issue.code}: {issue.message}")
    if report.review:
        r = report.review
        print(f"    Recommended action: {r.recommended_action.upper()}")
        print(f"    Likely cause: {r.likely_cause}")
        print(f"    {r.explanation}")
        for q in r.questions_for_vendor:
            print(f"      ? {q}")

    print("  Category:")
    print(f"    {cat.category} (from {cat.source}, {cat.confidence} confidence): {cat.reason}")
    print(f"    GST credit: {cat.itc_status.upper()}: {cat.itc_note}")
    for a in cat.anomalies:
        print(f"    [{a.severity.upper()}] {a.code}: {a.message}")

    plan = result.communication
    print("  Next step:")
    print(f"    {plan.action.upper()}: {plan.summary}")
    if plan.email:
        print(f"    Email to {plan.email_to or '[vendor email not on invoice]'} ({plan.email_source}):")
        print(f"      Subject: {plan.email.subject}")
        for line in plan.email.body.splitlines():
            print(f"      | {line}")
    if plan.internal_note:
        for line in plan.internal_note.splitlines():
            print(f"    Note: {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Invoice agent pipeline")
    parser.add_argument("files", nargs="*", help="invoice files (default: samples/)")
    parser.add_argument("--reset", action="store_true", help="clear invoices.db before running")
    parser.add_argument("--no-llm", action="store_true", help="no LLM calls after extraction (rules and keywords only)")
    parser.add_argument("--skip-extract", action="store_true", help="reuse output/*.json")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"LLM: {config.LLM_PROVIDER} ({config.active_model()})")
    if args.reset:
        db.reset()
        print("Cleared processed-invoice history.")

    try:
        invoices = load_invoices(args)
        counts = {"passed": 0, "needs_review": 0, "failed": 0}
        for name, invoice in invoices:
            result = process_invoice(invoice, use_llm=not args.no_llm)
            (OUTPUT_DIR / f"{name}.report.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
            print_report(name, result)
            counts[result.final_status] += 1
    except (LLMAuthError, LLMRateLimitError, LLMConnectionError) as e:
        sys.exit(str(e))

    print(f"\nDone: {counts['passed']} passed, {counts['needs_review']} need review, {counts['failed']} failed.")


if __name__ == "__main__":
    main()
