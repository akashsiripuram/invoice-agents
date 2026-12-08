# Invoice Processing Agent Team

A multi-agent pipeline that takes invoices (PDF, image or text) and extracts,
validates, categorizes and acts on them, replacing the manual data entry an
accounts team does today.

## Agents

| # | Agent | Job | Status |
|---|-------|-----|--------|
| 1 | Extractor | Reads the invoice and returns structured data | ✅ Done |
| 2 | Validator | Rule checks (math, GST rate, GSTIN checksum, dates, duplicates) + LLM review of flagged invoices | ✅ Done |
| 3 | Categorizer | Expense category, GST input-credit check, anomaly flags vs vendor history | ✅ Done |
| 4 | Communicator | Decides the next step: payment queue, vendor email draft, approver note or duplicate rejection | ✅ Done |

## How it works

```
 invoice file (PDF / image / text)
        │
        ▼
 ┌──────────────┐  Invoice  ┌──────────────────────────┐  ┌───────────────────────────┐
 │ 1. Extractor │ ────────▶ │ 2. Validator             │  │ 3. Categorizer            │
 │   (LLM)      │           │  a) Python rule checks   │  │  a) category: vendor      │
 └──────────────┘           │  b) LLM review, only if  │  │     history → LLM →       │
                            │     a rule flagged it    │  │     keywords              │
                            └──────────────────────────┘  │  b) GST credit (rules)    │
                                          │                │  c) anomalies vs history  │
                                          ▼                └───────────────────────────┘
                            ┌──────────────────────────────────────────┐
                            │ 4. Communicator                          │
                            │  rules pick the action:                  │
                            │   duplicate      → reject (notice)       │
                            │   vendor problem → email draft (LLM)     │
                            │   our concern    → note for approver     │
                            │   all clear      → payment queue         │
                            └──────────────────────────────────────────┘
                                          │
                                          ▼
                       invoices.db: invoices, outbox (drafts), payments
```

1. **Extractor** sends the file to the LLM with a strict schema (`Invoice` in `models.py`).
   The LLM must return JSON matching it, copying numbers exactly as printed.
2. **Validator** runs plain-Python rules. They alone set the status:
   errors → `failed`, only warnings → `needs_review`, nothing → `passed`.
   If anything was flagged, the LLM explains it and recommends
   `approve` / `ask_vendor` / `reject`, with questions for the vendor.
3. **Categorizer** picks an expense category, cheapest method first: the
   vendor's earlier category (free), else the LLM, else keyword rules. It checks
   whether the GST can be claimed (simplified Section 17(5) rules) and compares
   the invoice with the vendor's history: amount spikes, unit-price increases,
   new vendors, large amounts. Warning-level anomalies move a `passed` invoice
   to `needs_review`.
4. **Communicator** decides what happens next, by rules: reject a duplicate,
   email the vendor about problems only they can fix (math, GSTIN, dates),
   send internal concerns (price increases, amount spikes, large amounts) to an
   approver, or queue a clean invoice for payment on its due date. A price
   increase goes to the approver first, because someone may already have agreed it. The LLM writes the vendor email
   from the exact issues and the Validator's questions; a template is used if the
   LLM is off. **Nothing is sent automatically**: drafts wait in the outbox for a
   person to review, edit and send.
5. Everything is saved to SQLite, so later duplicates and anomalies are caught.

## People decide, the app records

The agents never approve or pay anything themselves (`workflow.py`):

- **Approvals:** every held invoice waits for a person, who picks **Approve & pay**,
  **Query vendor** (drafts the email, now including any price change) or **Reject**,
  with a reason. Each decision is stored with its note and time: an audit trail.
- **Learning from decisions:** new invoices are compared only with prices the
  business accepted (passed or approved). Approve a new price and it becomes
  normal; query it and the next invoice at that price is flagged again.
- **Payments:** approved bills are scheduled for their due date and move from
  🕒 Scheduled to 🔔 Due today to 🔴 Overdue as dates pass. The app does not move
  money: someone pays through the bank, then records it with the bank reference
  (UTR) to mark it ✅ Paid. A CSV of the week's bills can be downloaded for the
  bank's bulk-payment upload.

**Design rule: rules decide, the LLM explains.** Anything with an exact answer
(math, tax slabs, GSTIN checksum, dates, duplicates, price changes) is checked
by code: free, instant and never hallucinates. The LLM is used only where
judgment is needed, and only when cheaper methods can't answer.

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

## Accuracy evaluation

`evaluation/` measures how well the agents read invoices, on 24 test invoices
with known correct answers:

- **6 layouts**: formal GST table, IGST invoice, handwritten-style bill, US-style
  invoice, single-line format, email-style with the GSTIN printed in groups.
- **3 formats**: 18 text, 3 images (PNG) and 3 scanned-style PDFs.
- **12 planted errors** (wrong line math, wrong totals, bad GSTIN check digit, GST
  without a GSTIN, due date before invoice date, ...) to check the Validator catches them.
- Tricky details: Indian digit grouping (1,25,000.00), dates in 6 formats, discounts,
  round-off lines, legacy (12%, 28%) and new (40%) GST slabs.

```powershell
python evaluation/run_eval.py              # run, or continue after a rate limit
python evaluation/run_eval.py --limit 5    # quick check on 5 invoices
```

It reports field accuracy (every field and line item), invoices with every field
correct, planted errors caught, false alarms and time per invoice, and lists every
mistake. Results go to `evaluation/results/<provider>-<model>/REPORT.md` and show
in the UI's **Accuracy** tab. Answers are cached per model, so a run stopped by the
free-tier limit continues where it left off, and models can be compared by changing
`GEMINI_MODEL`.

### Real invoices

The generated set proves the pipeline works, but its invoices are clean, so it
scores 100%. For an honest real-world number, `evaluation/real/` takes your own
bills (phone photos, scans, handwriting) and a spreadsheet of correct answers:

```powershell
copy evaluation\real\answers_template.csv evaluation\real\answers.csv   # fill it in
python evaluation/run_eval.py --dataset real --check   # checks the sheet, no LLM calls
python evaluation/run_eval.py --dataset real
```

Empty cells are skipped, `-` means "not on the bill", line items and expected
errors are optional. Real bills and answers stay out of git by default. Step-by-step
guide: [evaluation/real/README.md](evaluation/real/README.md).

The test invoices are generated from data by `evaluation/build_dataset.py`, so each
correct answer is exactly what is printed. A unit test checks every case: the
Validator, run on the correct answer, must find exactly the planted errors.

## Project layout

| File | What it does |
|------|--------------|
| `app.py` | Streamlit web UI: pick or upload an invoice, watch the agents run, see results and history |
| `pipeline.py` | Runs the agents in order; shared by the UI and the CLI |
| `workflow.py` | A person's actions: approve, query vendor, reject, record payment |
| `agents/extractor.py` | Agent 1: file → `Invoice` using LLM structured outputs |
| `agents/validator.py` | Agent 2: rule checks + LLM review → `ValidationReport` |
| `agents/categorizer.py` | Agent 3: category, GST credit, anomalies → `CategoryReport` |
| `agents/communicator.py` | Agent 4: next step, vendor email draft, payment date → `CommunicationPlan` |
| `models.py` | Pydantic schemas: the data contract between agents |
| `llm.py` | One shared function for structured LLM calls; translates to Gemini or Claude and unifies their errors |
| `config.py` | Loads `.env`: provider, model names, API keys |
| `db.py` | SQLite store: invoices, outbox (email drafts and notes), payment queue. Set `INVOICES_DB` to use a different file |
| `run_pipeline.py` | Command-line runner for the full pipeline |
| `run_extractor.py` | Command-line runner for the Extractor alone |
| `samples/` | Test invoices: clean, math error, messy, duplicate, price hike |
| `samples/demo_extractions/` | Pre-saved Extractor output used by the UI's demo mode |
| `evaluation/` | Accuracy evaluation: test invoices with answers, scorer, runner |
| `tests/` | Offline unit tests for the agents, pipeline and evaluation (no API key needed) |
