"""Unit tests for the Validator's rule checks.

These run offline: no API key, no cost. Run with:  python -m pytest
"""

from datetime import date

import pytest

import db
from agents.validator import gstin_checksum, validate_invoice
from models import Invoice, LineItem

TODAY = date(2026, 12, 6)


def make_invoice(**overrides) -> Invoice:
    """A clean, valid invoice; tests override one field to break it."""
    data = dict(
        vendor_name="BrightLeaf Office Supplies Pvt Ltd",
        vendor_gstin="36AABCB1234F1Z9",
        invoice_number="BL-2026-0412",
        invoice_date="2026-11-18",
        due_date="2026-12-18",
        currency="INR",
        line_items=[
            LineItem(description="A4 Paper", quantity=10, unit_price=280, amount=2800),
            LineItem(description="Pens", quantity=4, unit_price=450, amount=1800),
            LineItem(description="Stapler", quantity=2, unit_price=650, amount=1300),
        ],
        subtotal=5900,
        tax_amount=1062,
        total=6962,
        notes=None,
    )
    data.update(overrides)
    return Invoice(**data)


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


def codes(report):
    return {issue.code for issue in report.issues}


def check(inv, db_path):
    return validate_invoice(inv, use_llm=False, today=TODAY, db_path=db_path)


def test_clean_invoice_passes(db_path):
    report = check(make_invoice(), db_path)
    assert report.status == "passed"
    assert report.issues == []


def test_line_math_error(db_path):
    items = [LineItem(description="Storage", quantity=3, unit_price=500, amount=1800)]
    inv = make_invoice(line_items=items, subtotal=1800, tax_amount=324, total=2124)
    report = check(inv, db_path)
    assert "LINE_MATH" in codes(report)
    assert report.status == "failed"


def test_subtotal_mismatch(db_path):
    report = check(make_invoice(subtotal=6000, tax_amount=1080, total=7080), db_path)
    assert "SUBTOTAL_MISMATCH" in codes(report)


def test_total_mismatch(db_path):
    report = check(make_invoice(total=7000), db_path)
    assert "TOTAL_MISMATCH" in codes(report)


def test_rounding_is_tolerated(db_path):
    report = check(make_invoice(total=6962.60, tax_amount=1062.40), db_path)
    assert report.status == "passed"


def test_tax_without_gstin(db_path):
    report = check(make_invoice(vendor_gstin=None), db_path)
    assert "TAX_WITHOUT_GSTIN" in codes(report)


def test_no_tax_no_gstin_is_fine(db_path):
    report = check(make_invoice(vendor_gstin=None, tax_amount=0, total=5900), db_path)
    assert report.status == "passed"


def test_unusual_tax_rate_is_warning(db_path):
    report = check(make_invoice(tax_amount=900, total=6800), db_path)  # ~15.25%
    assert "UNUSUAL_TAX_RATE" in codes(report)
    assert report.status == "needs_review"


def test_gstin_checksum_known_valid():
    assert gstin_checksum("27AAPFU0939F1Z") == "V"
    assert gstin_checksum("33AAACI1681G1Z") == "W"


@pytest.mark.parametrize(
    "gstin, code",
    [
        ("36AABCB1234F1Z5", "GSTIN_CHECKSUM"),  # typo in last char
        ("36AABCB1234F1", "GSTIN_FORMAT"),  # too short
        ("45AABCB1234F1Z9", "GSTIN_STATE"),  # state 45 doesn't exist
    ],
)
def test_bad_gstin(db_path, gstin, code):
    report = check(make_invoice(vendor_gstin=gstin), db_path)
    assert code in codes(report)


def test_gstin_printed_in_groups_is_valid(db_path):
    report = check(make_invoice(vendor_gstin="36 AABCB 1234 F1Z9"), db_path)
    assert report.status == "passed"


def test_duplicate_found_when_gstin_spacing_differs(db_path):
    db.save_invoice(make_invoice(vendor_gstin="36 AABCB 1234 F1Z9"), "passed", db_path=db_path)
    report = check(make_invoice(), db_path)  # same vendor, GSTIN without spaces
    assert "DUPLICATE" in codes(report)


def test_future_date(db_path):
    report = check(make_invoice(invoice_date="2027-01-10", due_date="2027-02-10"), db_path)
    assert "FUTURE_DATE" in codes(report)


def test_due_before_invoice(db_path):
    report = check(make_invoice(due_date="2026-11-01"), db_path)
    assert "DUE_BEFORE_INVOICE" in codes(report)


def test_old_invoice_is_warning(db_path):
    report = check(make_invoice(invoice_date="2026-01-05", due_date="2026-02-05"), db_path)
    assert "OLD_INVOICE" in codes(report)


def test_exact_duplicate(db_path):
    inv = make_invoice()
    db.save_invoice(inv, "passed", db_path=db_path)
    report = check(make_invoice(invoice_number="bl-2026-0412"), db_path)  # case differs
    assert "DUPLICATE" in codes(report)
    assert report.status == "failed"


def test_possible_duplicate_with_new_number(db_path):
    db.save_invoice(make_invoice(), "passed", db_path=db_path)
    report = check(make_invoice(invoice_number="BL-2026-0412-R"), db_path)
    assert "POSSIBLE_DUPLICATE" in codes(report)


def test_extractor_notes_become_warning(db_path):
    report = check(make_invoice(notes="Last digit of total is smudged"), db_path)
    assert "EXTRACTION_NOTE" in codes(report)
    assert report.status == "needs_review"
