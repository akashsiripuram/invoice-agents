"""Agent 2: the Validator.

Job: decide whether an extracted Invoice can be trusted.

It works in two layers, and the split is the main lesson of this agent:

1. Rule checks (plain Python). Math, tax rates, GSTIN format, dates and
   duplicates have exact right answers. Code is free, instant, and never
   "hallucinates", so the rules decide the status: passed / needs_review / failed.

2. LLM review (Claude), only when a rule flags something. Working out
   *why* the numbers are off and *what to do about it* takes judgment, so
   Claude reads the invoice plus the issues and recommends an action.
   Clean invoices never reach the LLM, which keeps cost down.
"""

import json
import re
from datetime import date
from pathlib import Path

import db
from llm import LLMError, ask_structured
from models import Invoice, ReviewSummary, ValidationIssue, ValidationReport

# Differences up to 1 unit (e.g. ₹1) are treated as rounding, not errors.
TOLERANCE = 1.0

# GST slabs. 12% and 28% were folded into 5% / 18% in the Sept 2025 reform,
# but older invoices still carry them, so they stay valid here.
GST_RATES = [0, 0.25, 3, 5, 12, 18, 28, 40]

# GSTIN: 2-digit state code, 10-char PAN, entity number, 'Z', checksum.
GSTIN_PATTERN = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
VALID_STATE_CODES = {f"{n:02d}" for n in range(1, 39)} | {"97", "99"}

MAX_AGE_DAYS = 180


# ---------------------------------------------------------------------------
# Layer 1: rule checks. Each function returns a list of issues (empty = OK).
# ---------------------------------------------------------------------------


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE


def check_math(inv: Invoice) -> list[ValidationIssue]:
    issues = []

    if not inv.line_items:
        issues.append(ValidationIssue(
            code="NO_LINE_ITEMS", severity="error", field="line_items",
            message="Invoice has no line items.",
        ))

    for i, item in enumerate(inv.line_items):
        expected = item.quantity * item.unit_price
        if not _close(expected, item.amount):
            issues.append(ValidationIssue(
                code="LINE_MATH", severity="error", field=f"line_items[{i}]",
                message=(
                    f"'{item.description}': {item.quantity:g} x {item.unit_price:,.2f} = "
                    f"{expected:,.2f}, but the invoice says {item.amount:,.2f}."
                ),
            ))
        if item.amount < 0:
            issues.append(ValidationIssue(
                code="NEGATIVE_AMOUNT", severity="warning", field=f"line_items[{i}]",
                message=f"'{item.description}' has a negative amount (discount or credit?).",
            ))

    line_sum = sum(item.amount for item in inv.line_items)
    if inv.line_items and not _close(line_sum, inv.subtotal):
        issues.append(ValidationIssue(
            code="SUBTOTAL_MISMATCH", severity="error", field="subtotal",
            message=f"Line items add up to {line_sum:,.2f}, but the subtotal is {inv.subtotal:,.2f}.",
        ))

    if not _close(inv.subtotal + inv.tax_amount, inv.total):
        issues.append(ValidationIssue(
            code="TOTAL_MISMATCH", severity="error", field="total",
            message=(
                f"Subtotal {inv.subtotal:,.2f} + tax {inv.tax_amount:,.2f} = "
                f"{inv.subtotal + inv.tax_amount:,.2f}, but the total is {inv.total:,.2f}."
            ),
        ))

    return issues


def check_tax(inv: Invoice) -> list[ValidationIssue]:
    issues = []

    if inv.tax_amount > 0 and not inv.vendor_gstin:
        issues.append(ValidationIssue(
            code="TAX_WITHOUT_GSTIN", severity="error", field="vendor_gstin",
            message="GST is charged but the vendor has no GSTIN. Input tax credit cannot be claimed.",
        ))

    if inv.tax_amount > 0 and inv.subtotal > 0:
        rate = inv.tax_amount / inv.subtotal * 100
        nearest = min(GST_RATES, key=lambda r: abs(r - rate))
        if abs(nearest - rate) > 0.1:
            issues.append(ValidationIssue(
                code="UNUSUAL_TAX_RATE", severity="warning", field="tax_amount",
                message=(
                    f"Effective tax rate is {rate:.2f}%, which is not a standard GST slab. "
                    "Could be mixed rates or a calculation error."
                ),
            ))

    return issues


def gstin_checksum(first14: str) -> str:
    """Compute the 15th (check) character of a GSTIN from its first 14 characters."""
    total = 0
    for i, ch in enumerate(first14):
        product = GSTIN_CHARS.index(ch) * (2 if i % 2 else 1)
        total += product // 36 + product % 36
    return GSTIN_CHARS[(36 - total % 36) % 36]


def check_gstin(inv: Invoice) -> list[ValidationIssue]:
    if not inv.vendor_gstin:
        return []

    # Some vendors print it in groups ("36 AABCB 1234 F1Z9"): same GSTIN.
    gstin = re.sub(r"\s", "", inv.vendor_gstin).upper()
    if not GSTIN_PATTERN.match(gstin):
        return [ValidationIssue(
            code="GSTIN_FORMAT", severity="error", field="vendor_gstin",
            message=f"'{inv.vendor_gstin}' is not a valid 15-character GSTIN format.",
        )]
    if gstin[:2] not in VALID_STATE_CODES:
        return [ValidationIssue(
            code="GSTIN_STATE", severity="error", field="vendor_gstin",
            message=f"GSTIN state code '{gstin[:2]}' does not exist.",
        )]
    if gstin_checksum(gstin[:14]) != gstin[14]:
        return [ValidationIssue(
            code="GSTIN_CHECKSUM", severity="error", field="vendor_gstin",
            message=f"GSTIN '{gstin}' fails its checksum: likely a typo or a fake number.",
        )]
    return []


def _parse_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None


def check_dates(inv: Invoice, today: date) -> list[ValidationIssue]:
    issues = []
    inv_date = _parse_date(inv.invoice_date)
    due = _parse_date(inv.due_date)

    if inv.invoice_date and inv_date is None:
        issues.append(ValidationIssue(
            code="DATE_FORMAT", severity="warning", field="invoice_date",
            message=f"Could not read invoice date '{inv.invoice_date}'.",
        ))
    elif inv_date is None:
        issues.append(ValidationIssue(
            code="MISSING_DATE", severity="warning", field="invoice_date",
            message="Invoice has no date.",
        ))
    else:
        if inv_date > today:
            issues.append(ValidationIssue(
                code="FUTURE_DATE", severity="error", field="invoice_date",
                message=f"Invoice is dated {inv_date}, which is in the future.",
            ))
        elif (today - inv_date).days > MAX_AGE_DAYS:
            issues.append(ValidationIssue(
                code="OLD_INVOICE", severity="warning", field="invoice_date",
                message=f"Invoice is more than {MAX_AGE_DAYS} days old ({inv_date}).",
            ))

    if inv_date and due and due < inv_date:
        issues.append(ValidationIssue(
            code="DUE_BEFORE_INVOICE", severity="error", field="due_date",
            message=f"Due date {due} is before the invoice date {inv_date}.",
        ))

    return issues


def check_duplicates(inv: Invoice, db_path: Path = db.DB_PATH) -> list[ValidationIssue]:
    issues = []
    number = inv.invoice_number.replace(" ", "").upper()

    for row in db.find_similar(inv, db_path):
        if row["invoice_number"].replace(" ", "").upper() == number:
            issues.append(ValidationIssue(
                code="DUPLICATE", severity="error", field="invoice_number",
                message=f"Invoice {inv.invoice_number} from this vendor was already processed.",
            ))
            break
        if _close(row["total"], inv.total) and row["invoice_date"] == inv.invoice_date:
            issues.append(ValidationIssue(
                code="POSSIBLE_DUPLICATE", severity="warning", field="invoice_number",
                message=(
                    f"Same vendor, date and total as invoice {row['invoice_number']}, "
                    "but a different number. Possibly re-issued."
                ),
            ))

    return issues


def check_extractor_notes(inv: Invoice) -> list[ValidationIssue]:
    if inv.notes:
        return [ValidationIssue(
            code="EXTRACTION_NOTE", severity="warning", field="notes",
            message=f"The Extractor reported: {inv.notes}",
        )]
    return []


def run_rules(inv: Invoice, today: date | None = None, db_path: Path = db.DB_PATH) -> list[ValidationIssue]:
    """Run every rule check and collect the issues."""
    today = today or date.today()
    return (
        check_math(inv)
        + check_tax(inv)
        + check_gstin(inv)
        + check_dates(inv, today)
        + check_duplicates(inv, db_path)
        + check_extractor_notes(inv)
    )


def decide_status(issues: list[ValidationIssue]) -> str:
    if any(i.severity == "error" for i in issues):
        return "failed"
    if issues:
        return "needs_review"
    return "passed"


# ---------------------------------------------------------------------------
# Layer 2: LLM review, only for invoices the rules flagged.
# ---------------------------------------------------------------------------

REVIEW_PROMPT = """You are an accounts-payable review agent.

Automated rule checks have already found problems with an invoice. The rules
are reliable: treat every issue they report as real. Your job is to explain it.

Given the extracted invoice and the list of issues:
- Work out the most likely cause (for example: a typo in one line, a missing
  line item, tax applied on the wrong base, a re-issued invoice).
- Recommend one action: approve (harmless, e.g. rounding or a clear extraction
  note), ask_vendor (needs a corrected invoice or clarification), or reject
  (duplicate or clearly invalid).
- If the vendor must be contacted, write short, specific questions that quote
  the exact numbers involved."""


def review_with_llm(inv: Invoice, issues: list[ValidationIssue]) -> ReviewSummary:
    payload = {
        "invoice": inv.model_dump(),
        "issues": [i.model_dump() for i in issues],
    }
    return ask_structured(
        REVIEW_PROMPT,
        json.dumps(payload, indent=2),
        ReviewSummary,
        label=f"for invoice {inv.invoice_number}",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def validate_invoice(
    inv: Invoice,
    use_llm: bool = True,
    today: date | None = None,
    db_path: Path = db.DB_PATH,
) -> ValidationReport:
    issues = run_rules(inv, today=today, db_path=db_path)
    report = ValidationReport(
        invoice_number=inv.invoice_number,
        vendor_name=inv.vendor_name,
        status=decide_status(issues),
        issues=issues,
    )

    if issues and use_llm:
        try:
            report.review = review_with_llm(inv, issues)
        except LLMError as e:
            # The rule results still stand; we just lose the explanation.
            print(f"  (LLM review skipped: {e})")

    return report
