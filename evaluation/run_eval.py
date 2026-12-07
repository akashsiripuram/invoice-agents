"""Measure how accurately the pipeline reads invoices.

Runs the Extractor on every invoice in evaluation/dataset, compares each
answer with the correct one, and also checks whether the Validator then
catches the errors planted in the dataset.

Usage:
    python evaluation/run_eval.py               # run (or continue) the evaluation
    python evaluation/run_eval.py --limit 5     # only the first 5 cases
    python evaluation/run_eval.py --fresh       # ignore saved answers, call the LLM again
    python evaluation/run_eval.py --delay 10    # wait longer between calls (free-tier limits)

Answers are saved per model in evaluation/results/<model>/predictions/, so if
the free-tier daily limit stops a run, just run it again later: finished
cases are not repeated. Using a different GEMINI_MODEL starts a separate run,
so models can be compared.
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
from evaluation.scoring import SCALAR_FIELDS, score_case, score_detection, summarize  # noqa: E402
from llm import LLMAuthError, LLMConnectionError, LLMError, LLMRateLimitError  # noqa: E402
from models import Invoice  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
DATASET_DIR = EVAL_DIR / "dataset"
RESULTS_DIR = EVAL_DIR / "results"
# Fixed "today" so date checks give the same answer whenever the eval runs.
EVAL_TODAY = date(2026, 12, 15)


def load_truth() -> list[dict]:
    return json.loads((DATASET_DIR / "truth.json").read_text(encoding="utf-8"))


def run_dir() -> Path:
    model = config.active_model().replace("/", "_").replace(":", "_")
    return RESULTS_DIR / f"{config.LLM_PROVIDER}-{model}"


def extract_all(cases: list[dict], fresh: bool, delay: float) -> None:
    """Call the Extractor for every case that has no saved answer yet."""
    pred_dir = run_dir() / "predictions"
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
            invoice = extract_invoice(DATASET_DIR / case["file"])
            record = {"prediction": invoice.model_dump(), "seconds": round(time.perf_counter() - start, 2)}
            print(f"done in {record['seconds']}s")
        except LLMRateLimitError as e:
            print("rate limit")
            print(f"\nStopped: {e}\nFinished cases are saved. Run the same command later to continue.")
            return
        except (LLMAuthError, LLMConnectionError) as e:
            sys.exit(f"\n{e}")
        except LLMError as e:
            record = {"error": str(e)}
            print(f"FAILED: {e}")
        called = True
        out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


def score_all(cases: list[dict]) -> list[dict]:
    pred_dir = run_dir() / "predictions"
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
            row["score"] = score_case(case["expected"], pred)
            # Would the Validator catch the planted errors, given what the Extractor read?
            report = validate_invoice(Invoice(**pred), use_llm=False, today=EVAL_TODAY,
                                      db_path=Path(tmp) / f"{case['id']}.db")
            row["detection"] = score_detection(case["expected_codes"], [i.code for i in report.issues])
            row["wrong_fields"] = {
                f: {"expected": case["expected"].get(f), "got": pred.get(f)}
                for f in SCALAR_FIELDS if not row["score"]["fields"][f]
            }
            results.append(row)
    return results


def write_report(cases: list[dict], results: list[dict], summary: dict) -> str:
    s = summary
    lines = [
        f"# Evaluation report: {config.LLM_PROVIDER} / {config.active_model()}",
        "",
        f"Run {datetime.now():%Y-%m-%d %H:%M} on {s['cases_scored']} of {len(cases)} invoices "
        f"({len(s['cases_failed'])} failed).",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Field accuracy (all fields + line items) | **{s['field_accuracy']:.1%}** |",
        f"| Line items extracted correctly | {s['line_items']['matched']}/{s['line_items']['expected']} "
        f"({s['line_items']['accuracy']:.1%}), {s['line_items']['extra']} extra |",
        f"| Documents with every field correct | {s['perfect_documents']:.1%} |",
        f"| Planted errors caught by the Validator | {s['error_detection']['caught']}/"
        f"{s['error_detection']['caught'] + s['error_detection']['missed']} "
        f"({s['error_detection']['recall']:.1%}) |",
        f"| False alarms | {s['error_detection']['false_alarms']} |",
        f"| Average extraction time | {s['avg_seconds']}s |" if s["avg_seconds"] else "| Average extraction time | - |",
        "",
        "## By field",
        "",
        "| Field | Accuracy |",
        "|---|---|",
    ]
    lines += [f"| {f} | {acc:.1%} |" for f, acc in s["per_field"].items()]
    lines += ["", "## By input format", "", "| Format | Cases | Accuracy |", "|---|---|---|"]
    lines += [f"| {fmt} | {v['cases']} | {v['accuracy']:.1%} |" for fmt, v in s["by_format"].items()]

    problems = [r for r in results if r.get("error") or r.get("wrong_fields") or
                (r.get("score") and r["score"]["items_matched"] != r["score"]["items_expected"]) or
                (r.get("detection") and (r["detection"]["missed"] or r["detection"]["false_alarms"]))]
    lines += ["", "## Mistakes", ""]
    if not problems:
        lines.append("None.")
    for r in problems:
        lines.append(f"**{r['id']}** ({r['format']}, {r['layout']})")
        if r.get("error"):
            lines.append(f"- failed: {r['error']}")
            continue
        for f, v in r["wrong_fields"].items():
            lines.append(f"- {f}: expected `{v['expected']}`, got `{v['got']}`")
        sc = r["score"]
        if sc["items_matched"] != sc["items_expected"] or sc["items_predicted"] != sc["items_expected"]:
            lines.append(f"- line items: {sc['items_matched']}/{sc['items_expected']} correct, "
                         f"{sc['items_predicted']} extracted")
        if r["detection"]["missed"]:
            lines.append(f"- Validator missed: {', '.join(r['detection']['missed'])}")
        if r["detection"]["false_alarms"]:
            lines.append(f"- Validator false alarm: {', '.join(r['detection']['false_alarms'])}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate extraction accuracy")
    parser.add_argument("--limit", type=int, help="only the first N cases")
    parser.add_argument("--fresh", action="store_true", help="ignore saved answers")
    parser.add_argument("--delay", type=float, default=5.0, help="seconds between LLM calls (default 5)")
    args = parser.parse_args()

    cases = load_truth()[: args.limit] if args.limit else load_truth()
    print(f"Evaluating {config.LLM_PROVIDER} / {config.active_model()} on {len(cases)} invoices\n")

    extract_all(cases, fresh=args.fresh, delay=args.delay)
    results = score_all(cases)
    if not results:
        sys.exit("Nothing to score yet.")

    summary = summarize(results)
    out = run_dir()
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    meta = {"provider": config.LLM_PROVIDER, "model": config.active_model(),
            "run_at": datetime.now().isoformat(timespec="seconds"), "total_cases": len(cases), **summary}
    (out / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (RESULTS_DIR / "latest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    report = write_report(cases, results, summary)
    (out / "REPORT.md").write_text(report, encoding="utf-8")

    print("\n" + report)
    print(f"Saved: {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
