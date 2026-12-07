"""Agent 4: the Communicator.

Job: decide what happens next with an invoice, and prepare it.

Rules decide the action, because it must be predictable:

  duplicate                         -> reject_duplicate  (short notice to vendor)
  a problem only the vendor can fix -> email_vendor      (LLM drafts the email)
  a concern for our own approver    -> escalate_internal (note for the approver)
  nothing wrong                     -> queue_payment     (added to the payment queue)

A price increase goes to the approver first, not the vendor: someone in the
company may already have agreed the new price. The approver then decides
(see workflow.py): approve and pay, or query the vendor.

The LLM only writes the vendor email, where wording matters. If the LLM is
off or fails, a template is used instead. Nothing is sent automatically:
drafts wait in the outbox for a person to review and send.
"""

import json
from datetime import date, timedelta

from llm import LLMError, ask_structured
from models import CategoryReport, CommunicationPlan, EmailDraft, Invoice, ValidationReport

# Issues the vendor must fix (a corrected invoice or a clarification).
VENDOR_CODES = {
    "LINE_MATH", "SUBTOTAL_MISMATCH", "TOTAL_MISMATCH", "NO_LINE_ITEMS",
    "TAX_WITHOUT_GSTIN", "UNUSUAL_TAX_RATE",
    "GSTIN_FORMAT", "GSTIN_STATE", "GSTIN_CHECKSUM",
    "FUTURE_DATE", "DUE_BEFORE_INVOICE",
}
# Raised with the vendor only if the approver decides to query it.
ASK_APPROVER_FIRST = {"PRICE_INCREASE"}
# Default payment terms when the invoice has no due date.
DEFAULT_TERMS_DAYS = 30
SIGNATURE = "Accounts Payable Team"

EMAIL_PROMPT = f"""You write emails from a company's accounts payable team to a vendor
about problems found in the vendor's invoice.

Rules:
- Use only the facts given. Quote the exact numbers from the issues.
- Be polite, clear and short: under 150 words in the body.
- List what is wrong, then ask the questions, then say what you need back
  (usually a corrected invoice).
- Do not mention software, automation or AI.
- Start with "Dear <vendor name> team," and sign off as "{SIGNATURE}"."""


# ---------------------------------------------------------------------------
# Sorting the problems
# ---------------------------------------------------------------------------


def split_issues(
    validation: ValidationReport, category: CategoryReport, include_price_changes: bool = False
) -> tuple[list[str], list[str]]:
    """Return (problems for the vendor, concerns for our approver) as messages.

    include_price_changes=True treats price increases as vendor problems: used
    when the approver has decided to query the vendor about them.
    """
    vendor_codes = VENDOR_CODES | (ASK_APPROVER_FIRST if include_price_changes else set())
    vendor, internal = [], []
    for issue in validation.issues:
        if issue.code == "DUPLICATE":
            continue
        (vendor if issue.code in vendor_codes else internal).append(issue.message)
    for anomaly in category.anomalies:
        if anomaly.severity != "warning":
            continue
        (vendor if anomaly.code in vendor_codes else internal).append(anomaly.message)
    return vendor, internal


def internal_note(category: CategoryReport, concerns: list[str]) -> str | None:
    if not concerns:
        return None
    note = "Please review before approving:\n" + "\n".join(f"- {c}" for c in concerns)
    if any(a.code in ASK_APPROVER_FIRST for a in category.anomalies):
        note += "\n\nIf the new price was agreed, approve this invoice. If not, query the vendor."
    return note


def payment_date(inv: Invoice, today: date) -> str:
    """Pay on the due date; if it has passed, pay today; if missing, use default terms."""
    try:
        due = date.fromisoformat(inv.due_date) if inv.due_date else None
    except ValueError:
        due = None
    if due is None:
        try:
            base = date.fromisoformat(inv.invoice_date) if inv.invoice_date else today
        except ValueError:
            base = today
        due = base + timedelta(days=DEFAULT_TERMS_DAYS)
    return max(due, today).isoformat()


# ---------------------------------------------------------------------------
# Writing the emails
# ---------------------------------------------------------------------------


def _invoice_line(inv: Invoice) -> str:
    dated = f" dated {inv.invoice_date}" if inv.invoice_date else ""
    return f"invoice {inv.invoice_number}{dated} for {inv.currency} {inv.total:,.2f}"


def duplicate_email(inv: Invoice) -> EmailDraft:
    return EmailDraft(
        subject=f"Duplicate invoice {inv.invoice_number}",
        body=(
            f"Dear {inv.vendor_name} team,\n\n"
            f"We have received {_invoice_line(inv)} again. The original is already "
            "being processed, so we will not pay this copy.\n\n"
            "No action is needed. If this is a different invoice, please send it "
            "again with a new invoice number.\n\n"
            f"Regards,\n{SIGNATURE}"
        ),
    )


def template_query_email(inv: Invoice, problems: list[str], questions: list[str]) -> EmailDraft:
    lines = "\n".join(f"- {p}" for p in problems)
    if questions:
        asks = "Could you please clarify:\n" + "\n".join(f"- {q}" for q in questions)
    else:
        asks = "Could you please check these points?"
    return EmailDraft(
        subject=f"Query on invoice {inv.invoice_number}",
        body=(
            f"Dear {inv.vendor_name} team,\n\n"
            f"We found the following issues with {_invoice_line(inv)}:\n{lines}\n\n"
            f"{asks}\n\n"
            "Please confirm, or send a corrected invoice, so we can process the payment.\n\n"
            f"Regards,\n{SIGNATURE}"
        ),
    )


def llm_query_email(inv: Invoice, problems: list[str], questions: list[str]) -> EmailDraft:
    payload = {
        "vendor_name": inv.vendor_name,
        "invoice_number": inv.invoice_number,
        "invoice_date": inv.invoice_date,
        "total": f"{inv.currency} {inv.total:,.2f}",
        "issues": problems,
        "suggested_questions": questions,
    }
    return ask_structured(EMAIL_PROMPT, json.dumps(payload, indent=2), EmailDraft,
                          label=f"for invoice {inv.invoice_number}")


def draft_vendor_email(
    inv: Invoice, problems: list[str], questions: list[str], use_llm: bool
) -> tuple[EmailDraft, str]:
    """Write the query email with the LLM, or a template if the LLM is off or fails."""
    if use_llm:
        try:
            return llm_query_email(inv, problems, questions), "llm"
        except LLMError as e:
            print(f"  (LLM email skipped, using template: {e})")
    return template_query_email(inv, problems, questions), "template"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def plan_communication(
    inv: Invoice,
    validation: ValidationReport,
    category: CategoryReport,
    final_status: str,
    use_llm: bool = True,
    today: date | None = None,
) -> CommunicationPlan:
    today = today or date.today()

    if any(i.code == "DUPLICATE" for i in validation.issues):
        return CommunicationPlan(
            action="reject_duplicate",
            summary="Duplicate: not paying this copy. Notice drafted for the vendor.",
            email_to=inv.vendor_email,
            email=duplicate_email(inv),
            email_source="template",
        )

    vendor_problems, internal_concerns = split_issues(validation, category)
    note = internal_note(category, internal_concerns)

    if vendor_problems:
        questions = validation.review.questions_for_vendor if validation.review else []
        email, source = draft_vendor_email(inv, vendor_problems, questions, use_llm)
        return CommunicationPlan(
            action="email_vendor",
            summary=f"Hold payment: email drafted asking the vendor to fix {len(vendor_problems)} issue(s).",
            email_to=inv.vendor_email,
            email=email,
            email_source=source,
            internal_note=note,
        )

    if final_status != "passed":
        return CommunicationPlan(
            action="escalate_internal",
            summary="Hold payment: an approver needs to review this invoice.",
            internal_note=note or "Please review this invoice before approving.",
        )

    pay_on = payment_date(inv, today)
    if any(a.code == "NEW_VENDOR" for a in category.anomalies):
        note = "First payment to this vendor: confirm their bank details before paying."
    return CommunicationPlan(
        action="queue_payment",
        summary=f"Approved: queued to pay {inv.currency} {inv.total:,.2f} on {pay_on}.",
        internal_note=note,
        pay_on=pay_on,
    )
