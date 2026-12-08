"""Tests for the real-invoice answer sheet and its scoring (offline)."""

from pathlib import Path

import pytest

import evaluation.run_eval as run_eval
from evaluation import real_dataset
from evaluation.real_dataset import AnswerSheetError, load_real_cases, parse_line_items, parse_money
from evaluation.scoring import score_case, summarize
from models import Invoice

HEADER = ("file,vendor_name,vendor_gstin,vendor_email,invoice_number,invoice_date,due_date,currency,"
          "subtotal,tax_amount,total,line_items,expected_errors,notes\n")


@pytest.fixture
def real_dir(tmp_path, monkeypatch):
    """A temporary evaluation/real folder with two invoice files."""
    files = tmp_path / "files"
    files.mkdir()
    (files / "biryani.jpg").write_bytes(b"fake image")
    (files / "kirana.txt").write_text("handwritten bill", encoding="utf-8")
    monkeypatch.setattr(real_dataset, "FILES_DIR", files)
    return tmp_path


def write_sheet(real_dir: Path, rows: str) -> Path:
    path = real_dir / "answers.csv"
    path.write_text(HEADER + rows, encoding="utf-8")
    return path


GOOD_ROWS = (
    'biryani.jpg,Spice Garden Restaurant,36 AABCS 1234 Q1Z5,-,4521,2026-11-30,-,INR,"1,250.00",62.50,'
    '₹1312.50,Chicken Biryani | 2 | 450 | 900; Double Ka Meetha | 2 | 175 | 350,none,night photo\n'
    "kirana.txt,Sri Lakshmi Kirana,-,-,88,2026-12-02,-,INR,,,640,,,handwritten\n"
)


# --- reading the sheet --------------------------------------------------------------


def test_parse_money_formats():
    assert parse_money("1,250.00") == 1250.0
    assert parse_money("₹1312.50") == 1312.5
    assert parse_money("Rs. 1,250/-") == 1250.0
    assert parse_money("INR 99") == 99.0


def test_parse_line_items():
    items = parse_line_items("Chicken Biryani | 2 | 450 | 900; Raita | 2 | Rs 20 | 40")
    assert items[1] == {"description": "Raita", "quantity": 2.0, "unit_price": 20.0, "amount": 40.0}


def test_load_good_sheet(real_dir):
    biryani, kirana = load_real_cases(write_sheet(real_dir, GOOD_ROWS))

    assert biryani["expected"]["total"] == 1312.5
    assert biryani["expected"]["due_date"] is None and "due_date" not in biryani["skip_fields"]  # "-": not on bill
    assert biryani["check_items"] and len(biryani["expected"]["line_items"]) == 2
    assert biryani["expected_codes"] == []  # "none": bill is correct
    assert biryani["format"] == "jpg"

    assert set(kirana["skip_fields"]) == {"subtotal", "tax_amount"}  # empty cells: not scored
    assert not kirana["check_items"]
    assert kirana["expected_codes"] is None  # not filled in: detection not scored


def test_every_problem_reported_at_once(real_dir):
    rows = (
        "missing.jpg,A,,,1,30-11-2026,,INR,,,abc,,LINE_MATH;WRONG_CODE,\n"
        "biryani.jpg,B,,,2,2026-11-30,,INR,,,100,Item | 2 | 50,,\n"
        "biryani.jpg,B,,,2,2026-11-30,,INR,,,100,,,\n"
    )
    with pytest.raises(AnswerSheetError) as err:
        load_real_cases(write_sheet(real_dir, rows))
    message = str(err.value)
    for expected in ["file not found", "must be YYYY-MM-DD", "'abc' is not a number",
                     "unknown error code 'WRONG_CODE'", "needs 4 parts", "listed twice"]:
        assert expected in message


def test_excel_bom_and_blank_lines(real_dir):
    path = real_dir / "answers.csv"
    path.write_text("﻿" + HEADER + GOOD_ROWS + ",,,,,,,,,,,,,\n", encoding="utf-8")
    assert len(load_real_cases(path)) == 2


def test_missing_sheet_explains_what_to_do(tmp_path):
    with pytest.raises(AnswerSheetError, match="answers_template.csv"):
        load_real_cases(tmp_path / "answers.csv")


def test_unlisted_files(real_dir):
    cases = load_real_cases(write_sheet(real_dir, GOOD_ROWS.splitlines(keepends=True)[0]))
    assert real_dataset.unlisted_files(cases) == ["kirana.txt"]


# --- scoring with partial answers ----------------------------------------------------


def test_skipped_fields_are_not_scored(real_dir):
    kirana = load_real_cases(write_sheet(real_dir, GOOD_ROWS))[1]
    pred = {**kirana["expected"], "subtotal": 999.0, "line_items": [{"description": "x", "quantity": 1,
                                                                      "unit_price": 640, "amount": 640}]}
    score = score_case(kirana["expected"], pred, kirana["skip_fields"], kirana["check_items"])
    assert "subtotal" not in score["fields"]  # wrong, but nobody filled it in
    assert score["perfect"]  # line items weren't given, so extra items don't count


def test_summary_counts_only_checked_fields(real_dir):
    cases = load_real_cases(write_sheet(real_dir, GOOD_ROWS))
    results = []
    for c in cases:
        pred = dict(c["expected"])
        results.append({"id": c["id"], "format": c["format"], "score": score_case(
            c["expected"], pred, c["skip_fields"], c["check_items"]), "detection": None})
    summary = summarize(results)
    assert summary["field_accuracy"] == 1.0
    assert summary["per_field"]["subtotal"] == 1.0  # only the biryani bill checked it
    assert summary["error_detection"]["recall"] is None  # no expected errors to catch


# --- the runner on a real set, with a fake Extractor ----------------------------------


def test_runner_on_real_set(real_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "RESULTS_DIR", tmp_path / "results")
    cases = load_real_cases(write_sheet(real_dir, GOOD_ROWS))
    by_file = {c["file"]: c["expected"] for c in cases}

    def fake_extract(path):
        exp = dict(by_file[Path(path).name])
        if Path(path).name == "kirana.txt":
            exp["invoice_number"] = "38"  # a misread 8
        # Fill what the sheet left empty, as the Extractor always returns every field.
        exp["subtotal"] = exp["subtotal"] if exp["subtotal"] is not None else exp["total"]
        exp["tax_amount"] = exp["tax_amount"] or 0
        exp["line_items"] = exp["line_items"] or [
            {"description": "goods", "quantity": 1, "unit_price": exp["total"], "amount": exp["total"]}]
        return Invoice(**exp)

    monkeypatch.setattr(run_eval, "extract_invoice", fake_extract)
    run_eval.extract_all(cases, fresh=False, delay=0, dataset="real")
    results = run_eval.score_all(cases, dataset="real")
    summary = summarize(results)
    report = run_eval.write_report(cases, results, summary, dataset="real")

    assert (tmp_path / "results" / "real").exists()  # kept apart from the generated set
    assert summary["per_field"]["invoice_number"] == 0.5
    assert "invoice_number: expected `88`, got `38`" in report
    assert "real invoices" in report
