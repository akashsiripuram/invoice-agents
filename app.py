"""Web UI for the invoice agent pipeline.

Run with:  streamlit run app.py

Streamlit re-runs this whole script top to bottom on every click, so the
latest result is kept in st.session_state between runs.
"""

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import config
import db
from agents.validator import TOLERANCE
from llm import LLMAuthError, LLMConnectionError, LLMError, LLMRateLimitError
from models import Invoice, PipelineResult
from pipeline import process_file, process_invoice

SAMPLES_DIR = Path("samples")
DEMO_DIR = SAMPLES_DIR / "demo_extractions"
SUPPORTED = ["pdf", "txt", "png", "jpg", "jpeg", "webp", "gif"]

# Every agent in the plan. Flip `built` to True as each one is added.
AGENTS = [
    ("Extractor", "Reads the invoice", True),
    ("Validator", "Checks math, tax, GSTIN, duplicates", True),
    ("Categorizer", "Expense category, GST credit, anomalies", True),
    ("Communicator", "Vendor email or save", False),
]

STATUS_STYLE = {
    "passed": ("success", "✅ Passed: safe to pay"),
    "needs_review": ("warning", "⚠️ Needs review: warnings found"),
    "failed": ("error", "❌ Failed: errors must be fixed before paying"),
}
ACTION_LABEL = {"approve": "✅ Approve", "ask_vendor": "✉️ Ask vendor", "reject": "⛔ Reject"}
SOURCE_LABEL = {
    "vendor_history": "📚 vendor history",
    "llm": "🤖 LLM",
    "keywords": "🔤 keywords",
    "none": "—",
}
ITC_STYLE = {
    "eligible": ("success", "✅ GST credit: eligible"),
    "blocked": ("error", "⛔ GST credit: blocked"),
    "check": ("warning", "⚠️ GST credit: check"),
    "not_applicable": ("info", "GST credit: not applicable"),
}

st.set_page_config(page_title="Invoice Agents", page_icon="🧾", layout="wide")
has_key = config.has_api_key()

PROVIDER_INFO = {
    "gemini": ("Gemini", "Free tier", "https://aistudio.google.com/apikey"),
    "claude": ("Claude", "Paid API", "https://platform.claude.com"),
}
provider_name, provider_plan, key_url = PROVIDER_INFO.get(
    config.LLM_PROVIDER, (config.LLM_PROVIDER, "Unknown", "")
)


# ---------------------------------------------------------------------------
# Sidebar: settings
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    with st.container(border=True):
        st.markdown(f"**LLM provider:** {provider_name} · {provider_plan}")
        st.markdown(f"**Model:** `{config.active_model()}`")
        st.caption("Change `LLM_PROVIDER` in `.env` to switch providers.")
    if has_key:
        st.success("API key found")
    else:
        st.warning(
            f"No API key found. Add `{config.key_name()}` to your `.env` file "
            "to process real invoices. Demo mode works without one."
        )
        if key_url:
            st.markdown(f"[Get a {provider_name} API key]({key_url})")
    if config.LLM_PROVIDER == "gemini":
        st.caption("Free tier: Google may use prompts to improve its models. Use sample invoices only.")
    use_llm = st.toggle(
        "Use LLM after extraction",
        value=has_key,
        disabled=not has_key,
        help="Validator: explains flagged invoices. Categorizer: picks a category for new vendors. "
        "When off, rules and keywords are used instead.",
    )
    st.divider()
    st.caption(
        "Processed invoices are remembered for duplicate detection, so processing "
        "the same invoice twice is flagged as a duplicate."
    )
    if st.button("Clear processed history", width="stretch"):
        db.reset()
        st.session_state.pop("result", None)
        st.toast("History cleared")


# ---------------------------------------------------------------------------
# Header: the agent pipeline
# ---------------------------------------------------------------------------

st.title("🧾 Invoice Processing Agents")
st.caption("A team of AI agents that reads, checks and acts on invoices, replacing manual accounts-payable work.")

cols = st.columns(len(AGENTS))
for i, (col, (name, job, built)) in enumerate(zip(cols, AGENTS)):
    with col.container(border=True):
        st.markdown(f"**{i + 1}. {name}** {'✅' if built else '⏳'}")
        st.caption(job if built else f"{job} (coming soon)")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def run_on_upload(uploaded) -> PipelineResult:
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = Path(tmp.name)
    try:
        return process_file(tmp_path, use_llm=use_llm)
    finally:
        tmp_path.unlink(missing_ok=True)


def run_pipeline(source: str, payload) -> None:
    """Run the agents with a live progress box and store the result."""
    with st.status("Running agents...", expanded=True) as status:
        try:
            if source == "demo":
                st.write("1. Extractor: loading saved demo extraction (no API call)")
                invoice = Invoice.model_validate_json(payload.read_text(encoding="utf-8"))
                st.write("2. Validator: running rule checks" + (" + LLM review" if use_llm else ""))
                st.write("3. Categorizer: category, GST credit and anomaly checks")
                result = process_invoice(invoice, use_llm=use_llm)
            else:
                st.write(f"1. Extractor: {provider_name} is reading the invoice...")
                st.write("2. Validator: rule checks" + (", then LLM review if flagged" if use_llm else ""))
                st.write("3. Categorizer: category, GST credit and anomaly checks")
                if source == "upload":
                    result = run_on_upload(payload)
                else:
                    result = process_file(payload, use_llm=use_llm)
        except LLMAuthError as e:
            status.update(label="API key problem", state="error")
            st.error(str(e))
            return
        except LLMRateLimitError as e:
            status.update(label="Rate limit reached", state="error")
            st.error(str(e))
            return
        except LLMConnectionError as e:
            status.update(label="Network error", state="error")
            st.error(str(e))
            return
        except LLMError as e:
            status.update(label="Extraction failed", state="error")
            st.error(str(e))
            return
        status.update(label="Agents finished", state="complete", expanded=False)

    st.session_state["result"] = result


def line_items_table(invoice: Invoice) -> pd.DataFrame:
    rows = []
    for item in invoice.line_items:
        expected = item.quantity * item.unit_price
        rows.append({
            "OK": "✅" if abs(expected - item.amount) <= TOLERANCE else "❌",
            "Description": item.description,
            "Qty": item.quantity,
            "Unit price": item.unit_price,
            "Printed": item.amount,
            "Qty × price": expected,
        })
    return pd.DataFrame(rows)


def show_result(result: PipelineResult) -> None:
    invoice, report, cat = result.invoice, result.validation, result.category
    kind, label = STATUS_STYLE[result.final_status]
    if result.final_status != report.status:
        label += " (validation passed, but the Categorizer flagged something unusual)"
    getattr(st, kind)(f"**{label}**")

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("1 · Extracted data")
        st.markdown(f"#### {invoice.vendor_name}")
        st.markdown(
            f"**Invoice #** {invoice.invoice_number} &nbsp;·&nbsp; "
            f"**GSTIN** {invoice.vendor_gstin or '—'}  \n"
            f"**Date** {invoice.invoice_date or '—'} &nbsp;·&nbsp; "
            f"**Due** {invoice.due_date or '—'}"
        )
        t1, t2, t3 = st.columns(3)
        t1.metric(f"Subtotal ({invoice.currency})", f"{invoice.subtotal:,.2f}")
        t2.metric(f"Tax ({invoice.currency})", f"{invoice.tax_amount:,.2f}")
        t3.metric(f"Total ({invoice.currency})", f"{invoice.total:,.2f}")
        if invoice.notes:
            st.info(f"**Extractor note:** {invoice.notes}")

    with right:
        st.subheader("2 · Validation")
        if not report.issues:
            st.success("All rule checks passed. No LLM call was needed.")
        for issue in report.issues:
            box = st.error if issue.severity == "error" else st.warning
            box(f"**{issue.code}** · `{issue.field}`\n\n{issue.message}")

        if report.review:
            r = report.review
            with st.container(border=True):
                st.markdown(f"#### 🤖 {provider_name} review: {ACTION_LABEL[r.recommended_action]}")
                st.markdown(f"**Likely cause:** {r.likely_cause}")
                st.write(r.explanation)
                if r.questions_for_vendor:
                    st.markdown("**Questions for the vendor:**")
                    for q in r.questions_for_vendor:
                        st.markdown(f"- {q}")
        elif report.issues and not use_llm:
            st.caption("Turn on 'Use LLM after extraction' in the sidebar to get an explanation and a recommended action.")

    st.subheader("3 · Category")
    c1, c2, c3 = st.columns([1, 1, 1.4], gap="large")
    with c1.container(border=True):
        st.markdown(f"#### {cat.category}")
        st.markdown(f"Decided by **{SOURCE_LABEL[cat.source]}** · {cat.confidence} confidence")
        st.caption(cat.reason)
    with c2:
        itc_kind, itc_label = ITC_STYLE[cat.itc_status]
        getattr(st, itc_kind)(f"**{itc_label}**\n\n{cat.itc_note}")
    with c3:
        if not cat.anomalies:
            st.success("Nothing unusual compared with this vendor's earlier invoices.")
        for a in cat.anomalies:
            box = st.warning if a.severity == "warning" else st.info
            box(f"**{a.code}**\n\n{a.message}")

    st.markdown("**Line items** (✅ = quantity × unit price matches the printed amount)")
    money = st.column_config.NumberColumn(format="%.2f")
    st.dataframe(
        line_items_table(invoice),
        hide_index=True,
        width="stretch",
        column_config={
            "OK": st.column_config.TextColumn(width="small"),
            "Unit price": money,
            "Printed": money,
            "Qty × price": money,
        },
    )

    with st.expander("Raw JSON passed between agents"):
        c1, c2, c3 = st.columns(3)
        c1.markdown("**Extractor output** (`Invoice`)")
        c1.json(invoice.model_dump())
        c2.markdown("**Validator output** (`ValidationReport`)")
        c2.json(report.model_dump())
        c3.markdown("**Categorizer output** (`CategoryReport`)")
        c3.json(cat.model_dump())


# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------

process_tab, history_tab = st.tabs(["Process an invoice", "History"])

with process_tab:
    options = ["Demo (no API key needed)", "Sample invoice", "Upload your own"]
    source_label = st.radio("Invoice source", options, horizontal=True, index=0 if not has_key else 1)

    if source_label == options[0]:
        demo_files = sorted(DEMO_DIR.glob("*.json"))
        choice = st.selectbox("Demo invoice", demo_files, format_func=lambda p: p.stem)
        st.caption("Uses a pre-saved Extractor result, so the Extractor makes no API call. "
                   "Tip: run invoice_01 before invoice_05 to see the price-hike flags.")
        if st.button("Run agents", type="primary"):
            run_pipeline("demo", choice)

    elif source_label == options[1]:
        sample_files = sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lstrip(".") in SUPPORTED)
        choice = st.selectbox("Sample invoice", sample_files, format_func=lambda p: p.name)
        with st.expander("Preview invoice text"):
            if choice.suffix == ".txt":
                st.code(choice.read_text(encoding="utf-8"), language=None)
        if st.button("Run agents", type="primary", disabled=not has_key):
            run_pipeline("sample", choice)

    else:
        uploaded = st.file_uploader("Invoice file", type=SUPPORTED)
        if st.button("Run agents", type="primary", disabled=not (has_key and uploaded)):
            run_pipeline("upload", uploaded)

    if not has_key and source_label != options[0]:
        st.info("Add your API key to `.env` and restart the app to process real invoices.")

    if "result" in st.session_state:
        st.divider()
        show_result(st.session_state["result"])

with history_tab:
    rows = db.list_invoices()
    if not rows:
        st.info("No invoices processed yet.")
    else:
        df = pd.DataFrame(rows)
        c1, c2, c3 = st.columns(3)
        c1.metric("Passed", int((df["status"] == "passed").sum()))
        c2.metric("Needs review", int((df["status"] == "needs_review").sum()))
        c3.metric("Failed", int((df["status"] == "failed").sum()))
        df = df.rename(columns={
            "created_at": "Processed at (UTC)", "vendor_name": "Vendor", "invoice_number": "Invoice #",
            "invoice_date": "Invoice date", "total": "Total", "category": "Category", "status": "Status",
        })
        st.dataframe(df, hide_index=True, width="stretch")
