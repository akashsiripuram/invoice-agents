"""Web UI for the invoice agent pipeline.

Run with:  streamlit run app.py

Streamlit re-runs this whole script top to bottom on every click, so the
latest result is kept in st.session_state between runs.
"""

import json
import tempfile
import urllib.parse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

import config
import db
import workflow
from agents.validator import TOLERANCE
from llm import LLMAuthError, LLMConnectionError, LLMError, LLMRateLimitError
from models import Invoice, PipelineResult
from pipeline import process_file, process_invoice

SAMPLES_DIR = Path("samples")
EVAL_RESULTS = Path("evaluation") / "results"
DEMO_DIR = SAMPLES_DIR / "demo_extractions"
SUPPORTED = ["pdf", "txt", "png", "jpg", "jpeg", "webp", "gif"]

# Every agent in the plan. Flip `built` to True as each one is added.
AGENTS = [
    ("Extractor", "Reads the invoice", True),
    ("Validator", "Checks math, tax, GSTIN, duplicates", True),
    ("Categorizer", "Expense category, GST credit, anomalies", True),
    ("Communicator", "Vendor emails, approvals, payment queue", True),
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
                st.write("4. Communicator: deciding the next step")
                result = process_invoice(invoice, use_llm=use_llm)
            else:
                st.write(f"1. Extractor: {provider_name} is reading the invoice...")
                st.write("2. Validator: rule checks" + (", then LLM review if flagged" if use_llm else ""))
                st.write("3. Categorizer: category, GST credit and anomaly checks")
                st.write("4. Communicator: deciding the next step")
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

    show_next_step(result)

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
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown("**Extractor output** (`Invoice`)")
        c1.json(invoice.model_dump())
        c2.markdown("**Validator output** (`ValidationReport`)")
        c2.json(report.model_dump())
        c3.markdown("**Categorizer output** (`CategoryReport`)")
        c3.json(cat.model_dump())
        c4.markdown("**Communicator output** (`CommunicationPlan`)")
        c4.json(result.communication.model_dump())


PAYMENT_STATE = {"scheduled": "🕒 Scheduled", "due_today": "🔔 Due today", "overdue": "🔴 Overdue",
                 "paid": "✅ Paid"}

ACTION_STYLE = {
    "queue_payment": ("success", "💸 Queued for payment"),
    "email_vendor": ("warning", "✉️ Email the vendor"),
    "escalate_internal": ("warning", "👤 Escalate to an approver"),
    "reject_duplicate": ("error", "⛔ Reject duplicate"),
}


def mailto_link(to: str | None, subject: str, body: str) -> str:
    """A link that opens the user's email app with the draft filled in."""
    query = urllib.parse.urlencode({"subject": subject, "body": body}, quote_via=urllib.parse.quote)
    return f"mailto:{urllib.parse.quote(to or '')}?{query}"


def eml_file(to: str | None, subject: str, body: str) -> str:
    """A .eml file: double-click it to open the draft in Outlook or another mail app."""
    return f"To: {to or ''}\nSubject: {subject}\nContent-Type: text/plain; charset=utf-8\n\n{body}"


def show_next_step(result: PipelineResult) -> None:
    plan, invoice = result.communication, result.invoice
    st.subheader("4 · Next step")
    kind, label = ACTION_STYLE[plan.action]
    getattr(st, kind)(f"**{label}**: {plan.summary}")

    if plan.internal_note:
        st.info(f"**Internal note** (not sent to the vendor)\n\n{plan.internal_note}")
    if plan.action in ("escalate_internal", "email_vendor"):
        st.caption("Payment is on hold. Decide in the **Approvals** tab: approve & pay, query the vendor, or reject.")

    if plan.email:
        written_by = "the LLM" if plan.email_source == "llm" else "a template"
        with st.container(border=True):
            st.markdown(f"**Email draft** (written by {written_by}; review it before sending)")
            key = f"{invoice.vendor_name}-{invoice.invoice_number}"
            to = st.text_input("To", plan.email_to or "", placeholder="Vendor email (not on the invoice)",
                               key=f"to-{key}")
            subject = st.text_input("Subject", plan.email.subject, key=f"subject-{key}")
            body = st.text_area("Body", plan.email.body, height=260, key=f"body-{key}")
            b1, b2 = st.columns(2)
            b1.link_button("Open in email app", mailto_link(to, subject, body), width="stretch")
            b2.download_button("Download .eml", eml_file(to, subject, body),
                               file_name=f"invoice-{invoice.invoice_number.replace('/', '-')}.eml",
                               mime="message/rfc822", width="stretch", key=f"eml-{key}")
            st.caption("Nothing is sent automatically. A copy of this draft is saved in the Outbox tab.")


# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------

process_tab, approvals_tab, outbox_tab, payments_tab, history_tab, accuracy_tab = st.tabs(
    ["Process an invoice", "Approvals", "Outbox", "Payments", "History", "Accuracy"]
)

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

with outbox_tab:
    items = db.list_outbox()
    pending = [o for o in items if o["status"] == "draft"]
    st.caption("Drafts and notes from the Communicator wait here for a person. Nothing is sent automatically.")
    if not items:
        st.info("Nothing in the outbox yet.")
    elif not pending:
        st.success(f"All {len(items)} item(s) handled.")
    for o in pending:
        kind, label = ACTION_STYLE[o["action"]]
        with st.expander(f"{label} · {o['vendor_name']} · #{o['invoice_number']}"):
            if o["subject"]:
                st.markdown(f"**To:** {o['email_to'] or '(vendor email not on invoice)'}")
                st.markdown(f"**Subject:** {o['subject']}")
                st.code(o["body"], language=None, wrap_lines=True)
                st.link_button("Open in email app", mailto_link(o["email_to"], o["subject"], o["body"]))
            if o["internal_note"]:
                st.info(f"**Internal note**\n\n{o['internal_note']}")
            if st.button("Mark as done", key=f"done-{o['id']}"):
                db.mark_outbox_done(o["id"])
                st.rerun()

with approvals_tab:
    pending = db.pending_decisions()
    st.caption("Invoices the agents held back. Nothing is paid until a person decides, and every "
               "decision is recorded with its note.")
    if not pending:
        st.success("No invoices waiting for a decision.")
    for row in pending:
        try:
            held = workflow.load_result(row["id"])
        except workflow.WorkflowError:
            continue
        kind, label = ACTION_STYLE[row["action"]]
        with st.expander(f"{label} · {row['vendor_name']} · #{row['invoice_number']} · "
                         f"{held.invoice.currency} {row['total']:,.2f}", expanded=len(pending) == 1):
            for issue in held.validation.issues:
                (st.error if issue.severity == "error" else st.warning)(f"**{issue.code}**: {issue.message}")
            for a in held.category.anomalies:
                if a.severity == "warning":
                    st.warning(f"**{a.code}**: {a.message}")
            if held.communication.internal_note:
                st.info(held.communication.internal_note)
            note = st.text_input("Reason for your decision", key=f"note-{row['id']}",
                                 placeholder="e.g. Price increase agreed with vendor on 1 Dec")
            b1, b2, b3 = st.columns(3)
            if b1.button("✅ Approve & pay", key=f"approve-{row['id']}", type="primary", width="stretch"):
                pay_on = workflow.approve(row["id"], note or "Approved")
                st.toast(f"Approved: scheduled for {pay_on}")
                st.rerun()
            if b2.button("✉️ Query vendor", key=f"query-{row['id']}", width="stretch"):
                try:
                    workflow.query_vendor(row["id"], note or "Queried with vendor", use_llm=use_llm)
                    st.toast("Email drafted: see the Outbox tab")
                    st.rerun()
                except workflow.WorkflowError as e:
                    st.error(str(e))
            if b3.button("⛔ Reject", key=f"reject-{row['id']}", width="stretch"):
                workflow.reject(row["id"], note or "Rejected")
                st.toast("Rejected: will not be paid")
                st.rerun()

with payments_tab:
    rows = db.list_payments()
    st.caption("Approved invoices, by pay date. The app does not move money: pay through your bank, "
               "then record it here with the bank reference.")
    if not rows:
        st.info("No payments scheduled yet.")
    else:
        df = pd.DataFrame(rows)
        unpaid = df[df["state"] != "paid"]
        week_end = (date.today() + timedelta(days=7)).isoformat()
        due_soon = unpaid[unpaid["pay_on"] <= week_end]
        overdue = unpaid[unpaid["state"] == "overdue"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"To pay · {len(unpaid)} bills", f"{unpaid['amount'].sum():,.0f}")
        c2.metric(f"Due in 7 days · {len(due_soon)}", f"{due_soon['amount'].sum():,.0f}")
        c3.metric(f"Overdue · {len(overdue)}", f"{overdue['amount'].sum():,.0f}")
        c4.metric("Paid bills", int((df["state"] == "paid").sum()))

        table = df.assign(State=df["state"].map(PAYMENT_STATE))[
            ["State", "pay_on", "vendor_name", "invoice_number", "amount", "currency", "paid_on", "reference"]
        ].rename(columns={
            "pay_on": "Pay on", "vendor_name": "Vendor", "invoice_number": "Invoice #", "amount": "Amount",
            "currency": "Currency", "paid_on": "Paid on", "reference": "Bank reference",
        })
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"Amount": st.column_config.NumberColumn(format="%.2f")})

        left, right = st.columns(2, gap="large")
        with left.container(border=True):
            st.markdown("**Record a payment**")
            if unpaid.empty:
                st.caption("Everything is paid.")
            else:
                options = {f"{r.vendor_name} · #{r.invoice_number} · {r.amount:,.2f}": int(r.id)
                           for r in unpaid.itertuples()}
                with st.form("mark-paid", clear_on_submit=True):
                    choice = st.selectbox("Bill", list(options))
                    reference = st.text_input("Bank reference (UTR / cheque no.)")
                    paid_on = st.date_input("Paid on", value=date.today())
                    if st.form_submit_button("Mark as paid", type="primary"):
                        try:
                            workflow.record_payment(options[choice], reference, paid_on)
                            st.toast("Payment recorded")
                            st.rerun()
                        except workflow.WorkflowError as e:
                            st.error(str(e))
        with right.container(border=True):
            st.markdown("**Payment batch for the bank**")
            st.caption("Bills due in the next 7 days, including overdue ones, as a CSV to pay in one go. "
                       "Add the vendors' bank details before uploading to your bank.")
            batch = due_soon[["vendor_name", "invoice_number", "amount", "currency", "pay_on"]].rename(columns={
                "vendor_name": "Vendor", "invoice_number": "Invoice", "amount": "Amount",
                "currency": "Currency", "pay_on": "Pay on",
            })
            st.download_button(f"Download batch ({len(batch)} bills)", batch.to_csv(index=False),
                               file_name=f"payment-batch-{date.today()}.csv", mime="text/csv",
                               disabled=batch.empty, width="stretch")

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
        df["decision"] = df["decision"].fillna("")
        df = df.rename(columns={
            "created_at": "Processed at (UTC)", "vendor_name": "Vendor", "invoice_number": "Invoice #",
            "invoice_date": "Invoice date", "total": "Total", "category": "Category", "status": "Agents' result",
            "decision": "Decision", "decision_note": "Decision note",
        })
        st.dataframe(df, hide_index=True, width="stretch")

with accuracy_tab:
    test_sets = {
        "Real invoices": ("real", EVAL_RESULTS / "latest-real.json", EVAL_RESULTS / "real"),
        "Generated test set": ("generated", EVAL_RESULTS / "latest.json", EVAL_RESULTS),
    }
    available = {name: v for name, v in test_sets.items() if v[1].exists()}
    if not available:
        st.info(
            "No evaluation yet. Run `python evaluation/run_eval.py` to measure accuracy on the 24 generated "
            "test invoices, or add your own bills (see `evaluation/real/README.md`) and run "
            "`python evaluation/run_eval.py --dataset real`."
        )
    else:
        choice = st.radio("Test set", list(available), horizontal=True) if len(available) > 1 else next(iter(available))
        dataset, latest, base_dir = available[choice]
        if "Real invoices" not in available:
            st.caption("These are generated invoices, so they test that the pipeline works. For an honest "
                       "real-world number, add your own bills: see `evaluation/real/README.md`.")
        ev = json.loads(latest.read_text(encoding="utf-8"))
        st.caption(
            f"{choice} · {ev['provider']} / `{ev['model']}` · run {ev['run_at'].replace('T', ' ')} · "
            f"{ev['cases_scored']} of {ev['total_cases']} invoices scored"
            + (f" · {len(ev['cases_failed'])} failed" if ev["cases_failed"] else "")
        )
        det = ev["error_detection"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Field accuracy", f"{ev['field_accuracy']:.1%}", help="Every checked field and line item")
        m2.metric("Perfect invoices", f"{ev['perfect_documents']:.1%}", help="Every checked field correct")
        m3.metric("Errors caught", f"{det['caught']}/{det['caught'] + det['missed']}" if det.get("recall") is not None
                  else "-", help="Problems in the invoices that the Validator flagged")
        m4.metric("False alarms", det["false_alarms"], help="Flags raised on correct invoices")

        percent = st.column_config.ProgressColumn("Accuracy", min_value=0.0, max_value=1.0, format="percent")
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.markdown("**By field**")
            rows = [{"Field": f, "Accuracy": a} for f, a in ev["per_field"].items() if a is not None]
            if ev["line_items"]["accuracy"] is not None:
                rows.append({"Field": "line items", "Accuracy": ev["line_items"]["accuracy"]})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={"Accuracy": percent})
        with right:
            st.markdown("**By input format**")
            formats = pd.DataFrame(
                [{"Format": f, "Invoices": v["cases"], "Accuracy": v["accuracy"]} for f, v in ev["by_format"].items()]
            )
            st.dataframe(formats, hide_index=True, width="stretch", column_config={"Accuracy": percent})
            if ev.get("avg_seconds"):
                st.metric("Average time per invoice", f"{ev['avg_seconds']}s")

        model_dir = base_dir / f"{ev['provider']}-{ev['model'].replace('/', '_').replace(':', '_')}"
        report = model_dir / "REPORT.md"
        if report.exists():
            with st.expander("Full report, including every mistake"):
                st.markdown(report.read_text(encoding="utf-8"))
