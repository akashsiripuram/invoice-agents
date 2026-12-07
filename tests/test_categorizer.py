"""Unit tests for the Categorizer and the full pipeline (offline, no API key).

The LLM is replaced with a fake where needed, so these run free and instantly.
"""

from datetime import date

import pytest

import agents.categorizer as categorizer
import db
from agents.categorizer import categorize_invoice, find_anomalies, itc_check
from llm import LLMError
from models import CategorySuggestion, Invoice, LineItem
from pipeline import process_invoice

TODAY = date(2026, 12, 7)


def make_invoice(**overrides) -> Invoice:
    data = dict(
        vendor_name="BrightLeaf Office Supplies Pvt Ltd",
        vendor_gstin="36AABCB1234F1Z9",
        invoice_number="BL-1",
        invoice_date="2026-11-18",
        due_date="2026-12-18",
        currency="INR",
        line_items=[
            LineItem(description="A4 Paper Ream", quantity=10, unit_price=280, amount=2800),
            LineItem(description="Ball Pens", quantity=4, unit_price=450, amount=1800),
        ],
        subtotal=4600,
        tax_amount=828,
        total=5428,
    )
    data.update(overrides)
    return Invoice(**data)


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace the LLM call; records calls and returns a fixed suggestion."""
    calls = []

    def fake(system, content, output_format, label=""):
        calls.append(content)
        return CategorySuggestion(category="Office Supplies", confidence="high", reason="Stationery items.")

    monkeypatch.setattr(categorizer, "ask_structured", fake)
    return calls


def codes(anomalies):
    return {a.code for a in anomalies}


# --- choosing the category -------------------------------------------------


def test_new_vendor_uses_llm(db_path, fake_llm):
    report = categorize_invoice(make_invoice(), db_path=db_path)
    assert report.category == "Office Supplies"
    assert report.source == "llm"
    assert len(fake_llm) == 1


def test_known_vendor_reuses_category_without_llm(db_path, fake_llm):
    db.save_invoice(make_invoice(), "passed", "Office Supplies", "llm", db_path=db_path)
    report = categorize_invoice(make_invoice(invoice_number="BL-2"), db_path=db_path)
    assert report.category == "Office Supplies"
    assert report.source == "vendor_history"
    assert fake_llm == []  # no LLM call needed


def test_keywords_when_llm_off(db_path):
    report = categorize_invoice(make_invoice(), use_llm=False, db_path=db_path)
    assert report.category == "Office Supplies"
    assert report.source == "keywords"


def test_keywords_when_llm_fails(db_path, monkeypatch):
    def broken(*args, **kwargs):
        raise LLMError("server busy")

    monkeypatch.setattr(categorizer, "ask_structured", broken)
    report = categorize_invoice(make_invoice(), db_path=db_path)
    assert report.source == "keywords"


def test_keywords_pick_largest_amount(db_path):
    items = [
        LineItem(description="Veg meals", quantity=25, unit_price=180, amount=4500),
        LineItem(description="Delivery charge", quantity=1, unit_price=300, amount=300),
    ]
    inv = make_invoice(line_items=items, subtotal=4800, tax_amount=0, total=4800)
    report = categorize_invoice(inv, use_llm=False, db_path=db_path)
    assert report.category == "Food & Catering"


def test_no_keyword_match_is_uncategorized(db_path):
    items = [LineItem(description="Item XJ-42", quantity=1, unit_price=100, amount=100)]
    inv = make_invoice(line_items=items, subtotal=100, tax_amount=0, total=100)
    report = categorize_invoice(inv, use_llm=False, db_path=db_path)
    assert report.category == "Uncategorized"
    assert report.source == "none"


# --- GST input tax credit ----------------------------------------------------


def test_itc_eligible():
    assert itc_check(make_invoice(), "Office Supplies")[0] == "eligible"


def test_itc_blocked_for_food():
    assert itc_check(make_invoice(), "Food & Catering")[0] == "blocked"


def test_itc_check_for_travel():
    assert itc_check(make_invoice(), "Travel")[0] == "check"


def test_itc_not_applicable_without_tax():
    assert itc_check(make_invoice(tax_amount=0, total=4600), "Office Supplies")[0] == "not_applicable"


def test_itc_blocked_without_gstin():
    assert itc_check(make_invoice(vendor_gstin=None), "Office Supplies")[0] == "blocked"


@pytest.mark.parametrize("bad_gstin", [
    "36AABCB1234F1Z5",  # wrong check digit (typo or fake)
    "36AABCB1234F1",    # too short
    "45AABCB1234F1Z9",  # state code 45 doesn't exist
])
def test_itc_blocked_with_invalid_gstin(bad_gstin):
    status, note = itc_check(make_invoice(vendor_gstin=bad_gstin), "Office Supplies")
    assert status == "blocked"
    assert "not valid" in note


def test_itc_eligible_with_gstin_printed_in_groups():
    """A valid GSTIN printed with spaces is still valid."""
    assert itc_check(make_invoice(vendor_gstin="36 AABCB 1234 F1Z9"), "Office Supplies")[0] == "eligible"


# --- anomalies ---------------------------------------------------------------


def test_new_vendor_is_info_only():
    anomalies = find_anomalies(make_invoice(), history=[])
    assert codes(anomalies) == {"NEW_VENDOR"}
    assert anomalies[0].severity == "info"


def test_amount_spike():
    past = [make_invoice(invoice_number="BL-0", total=5000)]
    assert "AMOUNT_SPIKE" in codes(find_anomalies(make_invoice(total=12000), past))


def test_normal_amount_no_spike():
    past = [make_invoice(invoice_number="BL-0", total=5000)]
    assert "AMOUNT_SPIKE" not in codes(find_anomalies(make_invoice(total=6000), past))


def test_price_increase():
    past = [make_invoice(invoice_number="BL-0")]
    items = [LineItem(description="a4 paper ream", quantity=10, unit_price=340, amount=3400)]  # case differs
    anomalies = find_anomalies(make_invoice(line_items=items), past)
    assert "PRICE_INCREASE" in codes(anomalies)


def test_small_price_change_ignored():
    past = [make_invoice(invoice_number="BL-0")]
    items = [LineItem(description="A4 Paper Ream", quantity=10, unit_price=300, amount=3000)]  # +7%
    assert "PRICE_INCREASE" not in codes(find_anomalies(make_invoice(line_items=items), past))


def test_duplicate_copy_is_not_compared_with_itself():
    past = [make_invoice()]  # same invoice number
    assert codes(find_anomalies(make_invoice(), past)) == set()


def test_stored_duplicates_counted_once():
    past = [make_invoice(invoice_number="BL-0", total=5000), make_invoice(invoice_number="BL-0", total=5000)]
    spike = next(a for a in find_anomalies(make_invoice(total=12000), past) if a.code == "AMOUNT_SPIKE")
    assert "from 1 earlier invoice" in spike.message


def test_large_amount():
    assert "LARGE_AMOUNT" in codes(find_anomalies(make_invoice(total=150000), history=[]))


# --- full pipeline -------------------------------------------------------------


def test_pipeline_flags_price_hike_for_review(db_path):
    first = make_invoice()
    process_invoice(first, use_llm=False, db_path=db_path, today=TODAY)

    items = [
        LineItem(description="A4 Paper Ream", quantity=30, unit_price=340, amount=10200),
        LineItem(description="Ball Pens", quantity=4, unit_price=450, amount=1800),
    ]
    second = make_invoice(invoice_number="BL-2", line_items=items, subtotal=12000, tax_amount=2160, total=14160)
    result = process_invoice(second, use_llm=False, db_path=db_path, today=TODAY)

    assert result.validation.status == "passed"  # the math is fine...
    assert {"AMOUNT_SPIKE", "PRICE_INCREASE"} <= codes(result.category.anomalies)
    assert result.final_status == "needs_review"  # ...but the Categorizer raised a flag
    assert result.category.source == "vendor_history"  # learned from the first invoice
