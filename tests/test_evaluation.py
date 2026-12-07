"""Tests for the evaluation: the dataset, the scorer and the runner (offline)."""

import json
from pathlib import Path

import pytest

import evaluation.run_eval as run_eval
from agents.validator import validate_invoice
from evaluation.run_eval import DATASET_DIR, EVAL_TODAY, load_truth
from evaluation.scoring import DETECTION_IGNORE, field_matches, score_case, score_detection, summarize
from llm import LLMRateLimitError
from models import Invoice

TRUTH = load_truth()


# --- the dataset itself ----------------------------------------------------------


def test_dataset_has_varied_cases():
    assert len(TRUTH) >= 20
    assert {c["format"] for c in TRUTH} == {"txt", "png", "pdf"}
    assert len({c["layout"] for c in TRUTH}) >= 5
    assert sum(1 for c in TRUTH if c["expected_codes"]) >= 8  # plenty of planted errors


@pytest.mark.parametrize("case", TRUTH, ids=[c["id"] for c in TRUTH])
def test_truth_is_valid_and_planted_errors_are_detectable(case, tmp_path):
    """The correct answer must be a valid Invoice, and running the Validator on it
    must find exactly the planted errors: otherwise the case or the Validator is wrong."""
    assert (DATASET_DIR / case["file"]).exists()
    invoice = Invoice(**case["expected"])
    report = validate_invoice(invoice, use_llm=False, today=EVAL_TODAY, db_path=tmp_path / "t.db")
    found = {i.code for i in report.issues} - DETECTION_IGNORE
    assert found == set(case["expected_codes"])


# --- the scorer -------------------------------------------------------------------


def test_perfect_prediction_scores_perfect():
    expected = TRUTH[0]["expected"]
    score = score_case(expected, json.loads(json.dumps(expected)))
    assert score["perfect"]
    assert score["items_matched"] == len(expected["line_items"])


def test_gstin_with_spaces_matches():
    assert field_matches("vendor_gstin", "33AAPFS2468H1ZW", "33 AAPFS 2468 H1ZW")


def test_small_name_difference_matches_but_different_name_does_not():
    assert field_matches("vendor_name", "BrightLeaf Office Supplies Pvt Ltd", "Brightleaf Office Supplies Pvt. Ltd.")
    assert not field_matches("vendor_name", "BrightLeaf Office Supplies Pvt Ltd", "CloudNest Software Solutions")


def test_money_must_match_to_the_paisa():
    assert field_matches("total", 6962.0, 6962.004)
    assert not field_matches("total", 6962.0, 6962.5)


def test_null_expected():
    assert field_matches("due_date", None, None)
    assert field_matches("vendor_email", None, "")
    assert not field_matches("due_date", None, "2026-12-01")


def test_wrong_and_missing_items_are_counted():
    expected = TRUTH[0]["expected"]
    pred = json.loads(json.dumps(expected))
    pred["total"] = 1.0
    pred["line_items"] = pred["line_items"][:-1]  # one item missed
    score = score_case(expected, pred)
    assert not score["fields"]["total"]
    assert score["items_matched"] == len(expected["line_items"]) - 1
    assert not score["perfect"]


def test_detection_scoring():
    result = score_detection(["LINE_MATH"], ["LINE_MATH", "TOTAL_MISMATCH", "EXTRACTION_NOTE"])
    assert result == {"caught": ["LINE_MATH"], "missed": [], "false_alarms": ["TOTAL_MISMATCH"]}


# --- the runner, with a fake Extractor --------------------------------------------


@pytest.fixture
def isolated_results(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "RESULTS_DIR", tmp_path / "results")
    return tmp_path / "results"


def test_runner_with_perfect_extractor(isolated_results, monkeypatch):
    by_file = {c["file"]: c["expected"] for c in TRUTH}
    monkeypatch.setattr(run_eval, "extract_invoice", lambda path: Invoice(**by_file[Path(path).name]))

    run_eval.extract_all(TRUTH, fresh=False, delay=0)
    results = run_eval.score_all(TRUTH)
    summary = summarize(results)

    assert summary["cases_scored"] == len(TRUTH)
    assert summary["field_accuracy"] == 1.0
    assert summary["perfect_documents"] == 1.0
    assert summary["error_detection"]["recall"] == 1.0
    assert summary["error_detection"]["false_alarms"] == 0
    report = run_eval.write_report(TRUTH, results, summary)
    assert "100.0%" in report and "None." in report


def test_runner_stops_on_rate_limit_and_resumes(isolated_results, monkeypatch):
    by_file = {c["file"]: c["expected"] for c in TRUTH}
    calls = []

    def flaky(path):
        calls.append(path)
        if len(calls) == 3:
            raise LLMRateLimitError("daily limit")
        return Invoice(**by_file[Path(path).name])

    monkeypatch.setattr(run_eval, "extract_invoice", flaky)
    run_eval.extract_all(TRUTH[:5], fresh=False, delay=0)
    assert len(run_eval.score_all(TRUTH[:5])) == 2  # stopped at the third

    run_eval.extract_all(TRUTH[:5], fresh=False, delay=0)  # run again: continues
    assert len(run_eval.score_all(TRUTH[:5])) == 5
    assert len(calls) == 6  # 3 first time (third failed) + the remaining 3
