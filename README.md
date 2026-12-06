# Invoice Processing Agent Team

A multi-agent pipeline that takes invoices (PDF, image or text) and extracts,
validates, categorizes and acts on them, replacing the manual data entry an
accounts team does today.

## Agents

| # | Agent | Job | Status |
|---|-------|-----|--------|
| 1 | Extractor | Reads the invoice and returns structured data | ✅ Done |
| 2 | Validator | Rule checks (math, GST rate, GSTIN checksum, dates, duplicates) + LLM review of flagged invoices | ✅ Done |
| 3 | Categorizer | Assigns expense category, flags anomalies | ⏳ Next |
| 4 | Communicator | Drafts vendor emails or saves to the database | ⏳ |

```
invoice file -> [Extractor] -> Invoice JSON -> [Validator] -> [Categorizer] -> [Communicator]
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your API key in .env
```

## Run

```powershell
python run_pipeline.py --reset           # extract + validate everything in samples/
python run_pipeline.py my_invoice.pdf    # specific files
python run_pipeline.py --no-llm          # rule checks only, no LLM review
python run_pipeline.py --skip-extract    # re-validate saved output/*.json
python run_extractor.py                  # Extractor alone
python -m pytest                         # offline unit tests (no API key needed)
```

Results are saved to `output/<name>.json` (invoice) and `output/<name>.report.json` (validation).
Processed invoices are remembered in `invoices.db` for duplicate detection.

## Design: rules decide, the LLM explains

The Validator checks everything with an exact answer (math, tax slabs, GSTIN
checksum, dates, duplicates) in plain Python, and those checks alone set the status.
Claude is called only for invoices that were flagged, to explain the likely cause,
recommend approve / ask_vendor / reject, and draft questions for the vendor.
Clean invoices never reach the LLM.

## Project layout

```
config.py            shared client + model setting
models.py            Invoice schema: the contract between agents
llm.py               shared structured-output call used by every agent
db.py                SQLite store of processed invoices
agents/extractor.py  Agent 1
agents/validator.py  Agent 2
run_pipeline.py      runs the agents in order
run_extractor.py     runs the Extractor alone
tests/               offline unit tests
samples/             test invoices: clean, math error, messy, duplicate
```
