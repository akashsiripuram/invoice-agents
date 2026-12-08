"""Load real invoices and their hand-written answers (evaluation/real/answers.csv).

Turns each row into a test case in the same shape as the generated dataset,
with two extras, because a person fills the sheet:

- an empty cell means "not filled in": that field is skipped when scoring;
- a "-" means "the bill doesn't have it": the right answer is nothing (null).

check_answers() reports every problem in the sheet at once, so it can be
fixed before any LLM requests are spent.
"""

import csv
import re
from datetime import date
from pathlib import Path

REAL_DIR = Path(__file__).resolve().parent / "real"
FILES_DIR = REAL_DIR / "files"
ANSWERS = REAL_DIR / "answers.csv"

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".txt"}
TEXT_FIELDS = ["vendor_name", "vendor_gstin", "vendor_email", "invoice_number", "currency"]
DATE_FIELDS = ["invoice_date", "due_date"]
MONEY_FIELDS = ["subtotal", "tax_amount", "total"]
KNOWN_CODES = {
    "LINE_MATH", "SUBTOTAL_MISMATCH", "TOTAL_MISMATCH", "NO_LINE_ITEMS", "TAX_WITHOUT_GSTIN",
    "UNUSUAL_TAX_RATE", "GSTIN_FORMAT", "GSTIN_STATE", "GSTIN_CHECKSUM", "FUTURE_DATE",
    "DUE_BEFORE_INVOICE", "NEGATIVE_AMOUNT",
}
NOT_ON_BILL = "-"


class AnswerSheetError(Exception):
    """The answer sheet has problems; the message lists all of them."""


def parse_money(text: str) -> float:
    """'1,250.00', '₹1250', 'Rs. 1,250/-' -> 1250.0"""
    cleaned = re.sub(r"(?i)rs\.?|inr|[₹$,\s]|/-", "", text)
    return float(cleaned)


def parse_line_items(text: str) -> list[dict]:
    """'Biryani | 2 | 450 | 900; Raita | 2 | 20 | 40' -> list of line items."""
    items = []
    for chunk in filter(None, (c.strip() for c in text.split(";"))):
        parts = [p.strip() for p in chunk.split("|")]
        if len(parts) != 4:
            raise ValueError(f"'{chunk}' needs 4 parts: description | qty | unit price | amount")
        desc, qty, price, amount = parts
        items.append({"description": desc, "quantity": float(qty),
                      "unit_price": parse_money(price), "amount": parse_money(amount)})
    return items


def _row_to_case(row: dict, line_no: int, problems: list[str]) -> dict | None:
    where = f"row {line_no}"
    file_name = (row.get("file") or "").strip()
    if not file_name:
        problems.append(f"{where}: 'file' is empty")
        return None
    where = f"row {line_no} ({file_name})"
    path = FILES_DIR / file_name
    if not path.exists():
        problems.append(f"{where}: file not found in evaluation/real/files/")
    elif path.suffix.lower() not in SUPPORTED:
        problems.append(f"{where}: unsupported file type {path.suffix}")

    expected, skip = {}, set()
    for field in TEXT_FIELDS + DATE_FIELDS + MONEY_FIELDS:
        value = (row.get(field) or "").strip()
        if value == "":
            skip.add(field)
            expected[field] = None
            continue
        if value == NOT_ON_BILL:
            expected[field] = None
            continue
        if field in DATE_FIELDS:
            try:
                date.fromisoformat(value)
            except ValueError:
                problems.append(f"{where}: {field} '{value}' must be YYYY-MM-DD, e.g. 2026-11-30")
        if field in MONEY_FIELDS:
            try:
                value = parse_money(value)
            except ValueError:
                problems.append(f"{where}: {field} '{value}' is not a number")
                continue
        expected[field] = value

    items_text = (row.get("line_items") or "").strip()
    check_items = bool(items_text) and items_text != NOT_ON_BILL
    try:
        expected["line_items"] = parse_line_items(items_text) if check_items else []
    except ValueError as e:
        problems.append(f"{where}: line_items: {e}")
        expected["line_items"], check_items = [], False

    errors_text = (row.get("expected_errors") or "").strip()
    codes = None  # not filled in: don't score error detection for this bill
    if errors_text:
        codes = [] if errors_text.lower() in ("none", NOT_ON_BILL) else \
            [c.strip().upper() for c in errors_text.split(";") if c.strip()]
        for code in codes:
            if code not in KNOWN_CODES:
                problems.append(f"{where}: unknown error code '{code}'")

    suffix = path.suffix.lower().lstrip(".")
    return {
        "id": Path(file_name).stem,
        "file": file_name,
        "format": "jpg" if suffix == "jpeg" else suffix,
        "layout": "real",
        "expected": expected,
        "expected_codes": codes,
        "skip_fields": sorted(skip),
        "check_items": check_items,
    }


def load_real_cases(answers: Path = ANSWERS) -> list[dict]:
    """Read the answer sheet. Raises AnswerSheetError listing every problem."""
    if not answers.exists():
        raise AnswerSheetError(
            f"No answer sheet at {answers}.\n"
            "Copy evaluation/real/answers_template.csv to answers.csv and fill it in "
            "(see evaluation/real/README.md)."
        )
    with answers.open(encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel's CSV files
        reader = csv.DictReader(f)
        missing = {"file", "total"} - set(reader.fieldnames or [])
        if missing:
            raise AnswerSheetError(f"answers.csv is missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    problems, cases, seen = [], [], set()
    for n, row in enumerate(rows, start=2):  # row 1 is the header
        if not any((v or "").strip() for v in row.values()):
            continue  # blank line
        case = _row_to_case(row, n, problems)
        if case is None:
            continue
        if case["id"] in seen:
            problems.append(f"row {n} ({case['file']}): this file is listed twice")
        seen.add(case["id"])
        cases.append(case)

    if not cases and not problems:
        problems.append("answers.csv has no invoices yet")
    if problems:
        raise AnswerSheetError("Fix these in answers.csv:\n" + "\n".join(f"  - {p}" for p in problems))
    return cases


def unlisted_files(cases: list[dict]) -> list[str]:
    """Files in files/ that have no row in the answer sheet yet."""
    listed = {c["file"] for c in cases}
    return sorted(p.name for p in FILES_DIR.iterdir()
                  if p.suffix.lower() in SUPPORTED and p.name not in listed)
