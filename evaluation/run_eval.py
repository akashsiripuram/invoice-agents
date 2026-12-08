"""Measure how accurately the pipeline reads invoices.

Runs the Extractor on every invoice in a test set, compares each answer with
the correct one, and checks whether the Validator then catches the errors in
those invoices.

Two test sets:
- generated (default): 24 invoices made by evaluation/build_dataset.py.
  Checks the pipeline works end to end.
- real: your own real bills in evaluation/real/files/, with the correct
  answers you wrote in evaluation/real/answers.csv. Checks how well it reads
  real-world invoices. See evaluation/real/README.md.

Usage:
    python evaluation/run_eval.py                         # generated set
    python evaluation/run_eval.py --dataset real --check  # check answers.csv (no LLM calls)
    python evaluation/run_eval.py --dataset real          # real set
    python evaluation/run_eval.py --limit 5               # only the first 5 invoices
    python evaluation/run_eval.py --fresh                 # ignore saved answers, call the LLM again
    python evaluation/run_eval.py --delay 10              # wait longer between calls (free-tier limits)

Answers are saved per test set and model, so if the free-tier daily limit
stops a run, run it again later: finished invoices are not repeated. A
different GEMINI_MODEL starts a separate run, so models can be compared.
"""

import argparse
import json
import sys
import tempfile
import time
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from agents.extractor import extract_invoice  # noqa: E402
from agents.validator import validate_invoice  # noqa: E402
from evaluation import real_dataset  # noqa: E402
from evaluation.scoring import SCALAR_FIELDS, score_case, score_detection, summarize  # noqa: E402
from llm import LLMAuthError, LLMConnectionError, LLMError, LLMRateLimitError  # noqa: E402
from models import Invoice  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
DATASET_DIR = EVAL_DIR / "dataset"
RESULTS_DIR = EVAL_DIR / "results"
# Fixed "today" for the generated set, so its date checks never change.
EVAL_TODAY = date(2026, 12, 15)


def load_truth() -> list[dict]:
    return json.loads((DATASET_DIR / "truth.json").read_text(encoding="utf-8"))


def load_cases(dataset: str) -> list[dict]:
    return real_dataset.load_real_cases() if dataset == "real" else load_truth()


def files_dir(dataset: str) -> Path:
    return real_dataset.FILES_DIR if dataset == "real" else DATASET_DIR


def run_dir(dataset: str = "generated") -> Path:
    model = config.active_model().replace("/", "_").replace(":", "_")
    base = RESULTS_DIR / "real" if dataset == "real" else RESULTS_DIR
    return base / f"{config.LLM_PROVIDER}-{model}"


def latest_file(dataset: str = "generated") -> Path:
    return RESULTS_DIR / ("latest-real.json" if dataset == "real" else "latest.json")


def extract_all(cases: list[dict], fresh: bool, delay: float, dataset: str = "generated") -> None:
    """Call the Extractor for every case that has no saved answer yet."""
    pred_dir = run_dir(dataset) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    called = False

    for n, case in enumerate(cases, 1):
        out = pred_dir / f"{case['id']}.json"
        if out.exists() and not fresh:
            continue
        if called and delay:
            time.sleep(delay)  # stay under the free tier's per-minute limit
        print(f"[{n}/{len(cases)}] {case['file']} ...", end=" ", flush=True)
        start = time.perf_counter()
        try:
            invoice = extract_invoice(files_dir(dataset) / case["file"])
            record = {"prediction": invoice.model_dump(), "seconds": round(time.perf_counter() - start, 2)}
            print(f"done in {record['seconds']}s")
        except LLMRateLimitError as e:
            print("rate limit")
            print(f"\nStopped: {e}\nFinished invoices are saved. Run the same command later to continue.")
            return
        except (LLMAuthError, LLMConnectionError) as e:
            sys.exit(f"\n{e}")
        except LLMError as e:
            record = {"error": str(e)}
            print(f"FAILED: {e}")
        called = True
        out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


def score_all(cases: list[dict], dataset: str = "generated") -> list[dict]:
    pred_dir = run_dir(dataset) / "predictions"
    today = date.today() if dataset == "real" else EVAL_TODAY
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in cases:
            row = {"id": case["id"], "file": case["file"], "format": case["format"], "layout": case["layout"]}
            path = pred_dir / f"{case['id']}.json"
            if not path.exists():
                continue  # not extracted yet
            record = json.loads(path.read_text(encoding="utf-8"))
            if "error" in record:
                row["error"] = record["error"]
                results.append(row)
                continue
            pred = record["prediction"]
            row["seconds"] = record.get("seconds")
            row["score"] = score_case(case["expected"], pred, skip_fields=case.get("skip_fields", ()),
                                      check_items=case.get("check_items", True))
            # Would the Validator catch the invoice's errors, given what the Extractor read?
            report = validate_invoice(Invoice(**pred), use_llm=False, today=today,
                                      db_path=Path(tmp) / f"{case['id']}.db")
            row["detection"] = score_detection(case["expected_codes"], [i.code for i in report.issues])
            row["wrong_fields"] = {
                f: {"expected": case["expected"].get(f), "got": pred.get(f)}
                for f, ok in row["score"]["fields"].items() if not ok
            }
            results.append(row)
    return results


def _pct(value) -> str:
    return "-" if value is None else f"{value:.1%}"


def write_report(cases: list[dict], results: list[dict], summary: dict, dataset: str = "generated") -> str:
    s, items, det = summary, summary["line_items"], summary["error_detection"]
    label = "real invoices" if dataset == "real" else "generated test invoices"
    errors_line = (
        f"{det['caught']}/{det['caught'] + det['missed']} ({_pct(det['recall'])})"
        if det["recall"] is not None else "not scored (no expected errors given)"
    )
    lines = [
        f"# Evaluation report: {config.LLM_PROVIDER} / {config.active_model()} ({label})",
        "",
        f"Run {datetime.now():%Y-%m-%d %H:%M} on {s['cases_scored']} of {len(cases)} invoices "
        f"({len(s['cases_failed'])} failed).",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Field accuracy (all checked fields + line items) | **{s['field_accuracy']:.1%}** |",
        f"| Line items extracted correctly | {items['matched']}/{items['expected']} ({_pct(items['accuracy'])}), "
        f"{items['extra']} extra |" if items["expected"] else "| Line items extracted correctly | not checked |",
        f"| Documents with every checked field correct | {s['perfect_documents']:.1%} |",
        f"| Errors caught by the Validator | {errors_line} |",
        f"| False alarms | {det['false_alarms']} |",
        f"| Average extraction time | {s['avg_seconds']}s |" if s["avg_seconds"] else "| Average extraction time | - |",
        "",
        "## By field",
        "",
        "| Field | Accuracy |",
        "|---|---|",
    ]
    lines += [f"| {f} | {_pct(acc)} |" for f, acc in s["per_field"].items()]
    lines += ["", "## By input format", "", "| Format | Cases | Accuracy |", "|---|---|---|"]
    lines += [f"| {fmt} | {v['cases']} | {v['accuracy']:.1%} |" for fmt, v in s["by_format"].items()]

    def has_problem(r):
        if r.get("error") or r.get("wrong_fields"):
            return True
        sc, d = r["score"], r.get("detection")
        items_wrong = sc["items_checked"] and (sc["items_matched"] != sc["items_expected"]
                                               or sc["items_predicted"] != sc["items_expected"])
        return items_wrong or bool(d and (d["missed"] or d["false_alarms"]))

    problems = [r for r in results if has_problem(r)]
    lines += ["", "## Mistakes", ""]
    if not problems:
        lines.append("None.")
    for r in problems:
        lines.append(f"**{r['id']}** ({r['format']}, {r['layout']})")
        if r.get("error"):
            lines.append(f"- failed: {r['error']}")
            lines.append("")
            continue
        for f, v in r["wrong_fields"].items():
            lines.append(f"- {f}: expected `{v['expected']}`, got `{v['got']}`")
        sc, d = r["score"], r.get("detection")
        if sc["items_checked"] and (sc["items_matched"] != sc["items_expected"]
                                    or sc["items_predicted"] != sc["items_expected"]):
            lines.append(f"- line items: {sc['items_matched']}/{sc['items_expected']} correct, "
                         f"{sc['items_predicted']} extracted")
        if d and d["missed"]:
            lines.append(f"- Validator missed: {', '.join(d['missed'])}")
        if d and d["false_alarms"]:
            lines.append(f"- Validator false alarm: {', '.join(d['false_alarms'])}")
        lines.append("")
    return "\n".join(lines) + "\n"


def check_sheet() -> None:
    """--check: validate the real answer sheet without calling the LLM."""
    try:
        cases = real_dataset.load_real_cases()
    except real_dataset.AnswerSheetError as e:
        sys.exit(str(e))
    skipped = sum(len(c["skip_fields"]) for c in cases)
    with_items = sum(c["check_items"] for c in cases)
    with_errors = sum(c["expected_codes"] is not None for c in cases)
    print(f"answers.csv looks good: {len(cases)} invoices.")
    print(f"  - {with_items} with line items, {with_errors} with expected errors filled in")
    print(f"  - {skipped} empty cells (those fields are not scored)")
    by_format = {}
    for c in cases:
        by_format[c["format"]] = by_format.get(c["format"], 0) + 1
    print("  - formats: " + ", ".join(f"{k} {v}" for k, v in sorted(by_format.items())))
    unlisted = real_dataset.unlisted_files(cases)
    if unlisted:
        print(f"\nFiles in evaluation/real/files/ with no row in answers.csv yet ({len(unlisted)}):")
        for name in unlisted:
            print(f"  - {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate extraction accuracy")
    parser.add_argument("--dataset", choices=["generated", "real"], default="generated",
                        help="generated test invoices (default) or your real ones")
    parser.add_argument("--check", action="store_true", help="only check evaluation/real/answers.csv")
    parser.add_argument("--limit", type=int, help="only the first N invoices")
    parser.add_argument("--fresh", action="store_true", help="ignore saved answers")
    parser.add_argument("--delay", type=float, default=5.0, help="seconds between LLM calls (default 5)")
    args = parser.parse_args()

    if args.check:
        check_sheet()
        return

    try:
        cases = load_cases(args.dataset)
    except real_dataset.AnswerSheetError as e:
        sys.exit(f"{e}\n\nRun with --check after fixing it.")
    cases = cases[: args.limit] if args.limit else cases
    print(f"Evaluating {config.LLM_PROVIDER} / {config.active_model()} on {len(cases)} {args.dataset} invoices\n")

    extract_all(cases, fresh=args.fresh, delay=args.delay, dataset=args.dataset)
    results = score_all(cases, dataset=args.dataset)
    if not results:
        sys.exit("Nothing to score yet.")

    summary = summarize(results)
    out = run_dir(args.dataset)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    meta = {"dataset": args.dataset, "provider": config.LLM_PROVIDER, "model": config.active_model(),
            "run_at": datetime.now().isoformat(timespec="seconds"), "total_cases": len(cases), **summary}
    (out / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    latest_file(args.dataset).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    report = write_report(cases, results, summary, dataset=args.dataset)
    (out / "REPORT.md").write_text(report, encoding="utf-8")

    print("\n" + report)
    print(f"Saved: {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
