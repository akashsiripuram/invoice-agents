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

## How it works

```
 invoice file (PDF / image / text)
        │
        ▼
 ┌──────────────┐   Invoice    ┌─────────────────────────────┐  ValidationReport
 │ 1. Extractor │ ───────────▶ │ 2. Validator                │ ─────────────────▶ saved to invoices.db
 │   (LLM)      │  (Pydantic)  │  a) Python rule checks      │                    shown in UI / CLI
 └──────────────┘              │  b) LLM review, only if     │
                               │     a rule flagged something│
                               └─────────────────────────────┘
```

1. **Extractor** sends the file to the LLM with a strict schema (`Invoice` in `models.py`).
   The LLM must return JSON matching it, copying numbers exactly as printed.
2. **Validator** runs plain-Python rules. They alone set the status:
   errors → `failed`, only warnings → `needs_review`, nothing → `passed`.
3. If anything was flagged, the LLM reviews the invoice + issues and recommends
   `approve` / `ask_vendor` / `reject`, with questions for the vendor.
4. The invoice is saved to SQLite so later duplicates are caught.

**Design rule: rules decide, the LLM explains.** Anything with an exact answer
(math, tax slabs, GSTIN checksum, dates, duplicates) is checked by code: free,
instant and never hallucinates. The LLM is used only where judgment is needed,
and clean invoices never reach it.

## LLM providers

The agents never call an LLM directly: they go through `llm.py`, which supports
two providers. Pick one with `LLM_PROVIDER` in `.env`; no code changes needed.

| Provider | Cost | Key |
|----------|------|-----|
| `gemini` (default) | Free tier (rate-limited) | Free key from [Google AI Studio](https://aistudio.google.com/apikey) |
| `claude` | Paid API credits | [Claude Console](https://platform.claude.com) |

On Gemini's free tier, Google may use your prompts to improve its models, so
use sample invoices, not real financial documents.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your Gemini key in .env
```

## Run

**Web UI** (opens in your browser; has a demo mode that needs no API key):
```powershell
streamlit run app.py
```

**Command line:**
```powershell
python run_pipeline.py --reset           # extract + validate everything in samples/
python run_pipeline.py my_invoice.pdf    # specific files
python run_pipeline.py --no-llm          # rule checks only, no LLM review
python run_pipeline.py --skip-extract    # re-validate saved output/*.json
python run_extractor.py                  # Extractor alone
```

**Tests** (offline, no API key needed):
```powershell
python -m pytest
```

## Project layout

| File | What it does |
|------|--------------|
| `app.py` | Streamlit web UI: pick or upload an invoice, watch the agents run, see results and history |
| `pipeline.py` | Runs the agents in order; shared by the UI and the CLI |
| `agents/extractor.py` | Agent 1: file → `Invoice` using LLM structured outputs |
| `agents/validator.py` | Agent 2: rule checks + LLM review → `ValidationReport` |
| `models.py` | Pydantic schemas: the data contract between agents |
| `llm.py` | One shared function for structured LLM calls; translates to Gemini or Claude and unifies their errors |
| `config.py` | Loads `.env`: provider, model names, API keys |
| `db.py` | SQLite store of processed invoices (duplicate checks, history) |
| `run_pipeline.py` | Command-line runner for the full pipeline |
| `run_extractor.py` | Command-line runner for the Extractor alone |
| `samples/` | Test invoices: clean, math error, messy, duplicate |
| `samples/demo_extractions/` | Pre-saved Extractor output used by the UI's demo mode |
| `tests/` | Offline unit tests for the Validator |
