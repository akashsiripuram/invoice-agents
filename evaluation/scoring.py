"""Compare an extracted invoice with the correct answer, field by field.

Matching rules are deliberately fair but strict:
- Text fields ignore case, spaces and punctuation differences that don't
  change meaning (e.g. a GSTIN printed with spaces is still the same GSTIN).
- Vendor names and item descriptions allow small wording differences.
- Money must match to the paisa (within 0.01).
- Dates must match exactly (YYYY-MM-DD).
"""

import re
from difflib import SequenceMatcher

SCALAR_FIELDS = [
    "vendor_name", "vendor_gstin", "vendor_email", "invoice_number",
    "invoice_date", "due_date", "currency", "subtotal", "tax_amount", "total",
]
MONEY_FIELDS = {"subtotal", "tax_amount", "total"}
FUZZY_FIELDS = {"vendor_name"}
NAME_SIMILARITY = 0.85
DESCRIPTION_SIMILARITY = 0.75
MONEY_TOLERANCE = 0.01


def _norm(value) -> str:
    """Lowercase, drop spaces and common punctuation."""
    return re.sub(r"[\s.,\-_/#]", "", str(value).lower()) if value is not None else ""


def _similar(a: str, b: str) -> float:
    a, b = " ".join(str(a).lower().split()), " ".join(str(b).lower().split())
    return SequenceMatcher(None, a, b).ratio()


def field_matches(field: str, expected, predicted) -> bool:
    if expected is None or predicted is None:
        return expected is None and predicted in (None, "")
    if field in MONEY_FIELDS:
        try:
            return abs(float(expected) - float(predicted)) <= MONEY_TOLERANCE
        except (TypeError, ValueError):
            return False
    if field in FUZZY_FIELDS:
        return _similar(expected, predicted) >= NAME_SIMILARITY
    # Everything else: same characters once case, spaces and separators are ignored,
    # so "CN/INV/2026/912" == "CN INV 2026 912" and "33 AAPFS 2468 H1ZW" == "33AAPFS2468H1ZW".
    return _norm(expected) == _norm(predicted)


def _item_matches(exp: dict, pred: dict) -> bool:
    return (
        _similar(exp["description"], pred.get("description", "")) >= DESCRIPTION_SIMILARITY
        and abs(exp["quantity"] - pred.get("quantity", 0)) <= 1e-6
        and abs(exp["unit_price"] - pred.get("unit_price", 0)) <= MONEY_TOLERANCE
        and abs(exp["amount"] - pred.get("amount", 0)) <= MONEY_TOLERANCE
    )


def match_line_items(expected: list[dict], predicted: list[dict]) -> int:
    """How many expected line items were extracted correctly (each prediction used once)."""
    unused = list(predicted)
    matched = 0
    for exp in expected:
        for i, pred in enumerate(unused):
            if _item_matches(exp, pred):
                matched += 1
                del unused[i]
                break
    return matched


def score_case(expected: dict, predicted: dict, skip_fields=(), check_items: bool = True) -> dict:
    """Score one invoice. `predicted` is an Invoice as a dict.

    skip_fields: fields nobody filled in the answer sheet (not scored).
    check_items: False when the answer sheet has no line items for this bill.
    """
    fields = {
        f: field_matches(f, expected.get(f), predicted.get(f)) for f in SCALAR_FIELDS if f not in set(skip_fields)
    }
    exp_items = expected["line_items"] if check_items else []
    pred_items = predicted.get("line_items", [])
    matched = match_line_items(exp_items, pred_items)
    items_ok = (matched == len(exp_items) == len(pred_items)) if check_items else True
    return {
        "fields": fields,
        "items_checked": check_items,
        "items_expected": len(exp_items),
        "items_predicted": len(pred_items) if check_items else 0,
        "items_matched": matched,
        "perfect": all(fields.values()) and items_ok,
    }


# Validator codes we expect the pipeline to catch. Codes that depend on the
# Extractor's free-text notes, on earlier invoices, or on the day the
# evaluation runs (OLD_INVOICE) are left out.
DETECTION_IGNORE = {"EXTRACTION_NOTE", "DUPLICATE", "POSSIBLE_DUPLICATE", "MISSING_DATE", "DATE_FORMAT", "OLD_INVOICE"}


def score_detection(expected_codes: list[str] | None, predicted_codes: list[str]) -> dict | None:
    """None when the answer sheet doesn't say which errors to expect."""
    if expected_codes is None:
        return None
    exp = set(expected_codes) - DETECTION_IGNORE
    pred = set(predicted_codes) - DETECTION_IGNORE
    return {"caught": sorted(exp & pred), "missed": sorted(exp - pred), "false_alarms": sorted(pred - exp)}


def _checks(r: dict) -> tuple[int, int]:
    """(correct, total) checks for one scored case."""
    sc = r["score"]
    return sum(sc["fields"].values()) + sc["items_matched"], len(sc["fields"]) + sc["items_expected"]


def summarize(results: list[dict]) -> dict:
    """Combine per-case results into headline numbers."""
    scored = [r for r in results if r.get("score")]
    failed = [r["id"] for r in results if not r.get("score")]
    n = len(scored)

    per_field = {}
    for f in SCALAR_FIELDS:
        marks = [r["score"]["fields"][f] for r in scored if f in r["score"]["fields"]]
        per_field[f] = round(sum(marks) / len(marks), 3) if marks else None
    correct = sum(_checks(r)[0] for r in scored)
    total_checks = sum(_checks(r)[1] for r in scored)
    items_exp = sum(r["score"]["items_expected"] for r in scored)
    items_matched = sum(r["score"]["items_matched"] for r in scored)
    items_extra = sum(max(0, r["score"]["items_predicted"] - r["score"]["items_matched"]) for r in scored)

    detected = [r["detection"] for r in scored if r.get("detection") is not None]
    caught = sum(len(d["caught"]) for d in detected)
    missed = sum(len(d["missed"]) for d in detected)
    false_alarms = sum(len(d["false_alarms"]) for d in detected)
    latencies = [r["seconds"] for r in scored if r.get("seconds") is not None]

    by_format = {}
    for fmt in sorted({r["format"] for r in scored}):
        group = [r for r in scored if r["format"] == fmt]
        ok, total = sum(_checks(r)[0] for r in group), sum(_checks(r)[1] for r in group)
        by_format[fmt] = {"cases": len(group), "accuracy": round(ok / total, 3) if total else 0.0}

    return {
        "cases_scored": n,
        "cases_failed": failed,
        "field_accuracy": round(correct / total_checks, 3) if total_checks else 0.0,
        "per_field": per_field,
        "line_items": {"expected": items_exp, "matched": items_matched, "extra": items_extra,
                       "accuracy": round(items_matched / items_exp, 3) if items_exp else None},
        "perfect_documents": round(sum(r["score"]["perfect"] for r in scored) / n, 3) if n else 0.0,
        "error_detection": {
            "cases": len(detected), "caught": caught, "missed": missed, "false_alarms": false_alarms,
            "recall": round(caught / (caught + missed), 3) if caught + missed else None,
        },
        "by_format": by_format,
        "avg_seconds": round(sum(latencies) / len(latencies), 2) if latencies else None,
    }
