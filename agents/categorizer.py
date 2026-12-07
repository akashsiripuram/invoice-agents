"""Agent 3: the Categorizer.

Job: decide what kind of expense an invoice is, whether its GST can be
claimed back, and whether anything about it is unusual for this vendor.

It picks the category in up to three steps, cheapest first:

1. Vendor history: if this vendor was categorized before, reuse that.
   Free, instant, and consistent (a vendor's bills stay in one category).
2. LLM: for a new vendor, the LLM reads the line items and picks one of a
   fixed list of categories. A fixed list keeps reports clean.
3. Keywords: if the LLM is off or fails, simple keyword rules make a guess.

Anomalies (amount spikes, price increases, new vendors, large amounts) and
the GST input-credit check are plain rules: they have exact answers.
"""

import json
import re
import typing
from pathlib import Path

import db
from agents.validator import check_gstin
from llm import LLMError, ask_structured
from models import Anomaly, CategoryReport, CategorySuggestion, ExpenseCategory, Invoice

CATEGORIES = list(typing.get_args(ExpenseCategory))

# An invoice this many times the vendor's usual total is flagged.
SPIKE_RATIO = 2.0
# A unit price this much higher than last time is flagged (0.10 = 10%).
PRICE_INCREASE_PCT = 0.10
# Invoices at or above this total need senior approval.
LARGE_AMOUNT = 100_000

# Step 3 fallback: words that point to a category.
KEYWORDS = {
    "Office Supplies": ["paper", "pen", "stapler", "stationery", "notebook", "toner", "printer ink", "file"],
    "Software & Subscriptions": ["subscription", "license", "licence", "saas", "software", "storage", "plan", "cloud"],
    "Food & Catering": ["meal", "lunch", "dinner", "catering", "food", "sweet", "snack", "water", "tea", "coffee"],
    "Travel": ["flight", "hotel", "cab", "taxi", "train", "travel", "airfare"],
    "Utilities": ["electricity", "internet", "broadband", "phone bill", "water bill"],
    "Rent": ["rent", "lease"],
    "Professional Services": ["consulting", "audit", "legal", "accounting", "onboarding", "support", "service fee"],
    "Equipment & Hardware": ["laptop", "monitor", "keyboard", "mouse", "chair", "desk", "server", "router"],
    "Marketing": ["advertising", "ads", "campaign", "promotion", "printing", "banner"],
    "Repairs & Maintenance": ["repair", "maintenance", "amc", "servicing"],
}

# Simplified GST rules (Section 17(5) of the CGST Act blocks credit on some
# expenses). Real rules have exceptions, so treat this as a first check.
ITC_BLOCKED = {"Food & Catering": "Food and catering are generally blocked under Section 17(5)."}
ITC_CHECK = {"Travel": "Travel can be blocked if it is a personal benefit to employees. Check the purpose."}

PROMPT = """You are an expense categorization agent in an accounts-payable pipeline.

Given a vendor and its invoice line items, choose the single best expense
category from the allowed list. If the items clearly span several categories,
pick the one with the largest amount. Use "Other" only if nothing fits.
Give an honest confidence: low if you are guessing."""


# ---------------------------------------------------------------------------
# Choosing the category
# ---------------------------------------------------------------------------


def _from_history(inv: Invoice, db_path: Path) -> CategoryReport | None:
    category = db.known_category(inv, db_path)
    if category is None:
        return None
    return _report(category, "vendor_history", "high", "Same category as this vendor's earlier invoices.")


def _from_llm(inv: Invoice) -> CategoryReport:
    payload = {
        "vendor": inv.vendor_name,
        "line_items": [{"description": i.description, "amount": i.amount} for i in inv.line_items],
        "allowed_categories": CATEGORIES,
    }
    suggestion = ask_structured(PROMPT, json.dumps(payload, indent=2), CategorySuggestion,
                                label=f"for invoice {inv.invoice_number}")
    return _report(suggestion.category, "llm", suggestion.confidence, suggestion.reason)


def _from_keywords(inv: Invoice) -> CategoryReport:
    """Score each category by the invoice amount whose description matches its keywords."""
    scores = {}
    for item in inv.line_items:
        text = item.description.lower()
        for category, words in KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(w)}", text) for w in words):
                scores[category] = scores.get(category, 0) + item.amount
    if not scores:
        return _report("Uncategorized", "none", "low", "No keyword matched and the LLM was not used.")
    best = max(scores, key=scores.get)
    return _report(best, "keywords", "medium", "Guessed from keywords in the line items.")


def _report(category: str, source: str, confidence: str, reason: str) -> CategoryReport:
    # GST and anomalies are filled in later by categorize_invoice().
    return CategoryReport(
        category=category, source=source, confidence=confidence, reason=reason,
        itc_status="not_applicable", itc_note="", anomalies=[],
    )


# ---------------------------------------------------------------------------
# GST input tax credit (ITC)
# ---------------------------------------------------------------------------


def itc_check(inv: Invoice, category: str) -> tuple[str, str]:
    if inv.tax_amount <= 0:
        return "not_applicable", "No GST was charged on this invoice."
    if not inv.vendor_gstin:
        return "blocked", "Vendor has no GSTIN, so the GST cannot be claimed."
    if check_gstin(inv):  # same format, state-code and check-digit rules as the Validator
        return "blocked", (
            f"GSTIN {inv.vendor_gstin} is not valid, so the GST cannot be claimed "
            "until the vendor sends an invoice with the correct GSTIN."
        )
    if category in ITC_BLOCKED:
        return "blocked", ITC_BLOCKED[category]
    if category in ITC_CHECK:
        return "check", ITC_CHECK[category]
    return "eligible", f"GST of {inv.tax_amount:,.2f} can likely be claimed as input tax credit."


# ---------------------------------------------------------------------------
# Anomalies: compare with this vendor's earlier invoices
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def find_anomalies(inv: Invoice, history: list[Invoice], baseline: list[Invoice] | None = None) -> list[Anomaly]:
    """history: every earlier invoice from this vendor (to spot a new vendor).
    baseline: the ones to compare amounts and prices with. In the pipeline these
    are only invoices the business accepted, so a wrong price that was queried
    never becomes "normal". Defaults to all of history.
    """
    anomalies = []
    baseline = history if baseline is None else baseline

    # Count each earlier invoice once (duplicates are stored too), and skip
    # copies of this same invoice: the Validator already reports those.
    def key(i: Invoice) -> str:
        return i.invoice_number.replace(" ", "").upper()

    unique = {key(h): h for h in baseline}
    past = [h for k, h in unique.items() if k != key(inv)]

    if not history:
        anomalies.append(Anomaly(
            code="NEW_VENDOR", severity="info",
            message="First invoice from this vendor. Confirm the vendor is genuine before paying.",
        ))

    if past:
        usual = sum(h.total for h in past) / len(past)
        if usual > 0 and inv.total >= SPIKE_RATIO * usual:
            anomalies.append(Anomaly(
                code="AMOUNT_SPIKE", severity="warning",
                message=(
                    f"Total {inv.total:,.2f} is {inv.total / usual:.1f}x this vendor's usual "
                    f"{usual:,.2f} (from {len(past)} earlier invoice{'s' if len(past) > 1 else ''})."
                ),
            ))

        # Most recent earlier price for each item description.
        last_price = {}
        for h in past:
            for item in h.line_items:
                last_price[_normalize(item.description)] = item.unit_price
        for item in inv.line_items:
            old = last_price.get(_normalize(item.description))
            if old and item.unit_price > old * (1 + PRICE_INCREASE_PCT):
                anomalies.append(Anomaly(
                    code="PRICE_INCREASE", severity="warning",
                    message=(
                        f"'{item.description}' costs {item.unit_price:,.2f} per unit, up "
                        f"{(item.unit_price / old - 1) * 100:.0f}% from {old:,.2f} last time."
                    ),
                ))

    if inv.total >= LARGE_AMOUNT:
        anomalies.append(Anomaly(
            code="LARGE_AMOUNT", severity="warning",
            message=f"Total {inv.total:,.2f} is at or above {LARGE_AMOUNT:,}: needs senior approval.",
        ))

    return anomalies


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def categorize_invoice(inv: Invoice, use_llm: bool = True, db_path: Path = db.DB_PATH) -> CategoryReport:
    report = _from_history(inv, db_path)

    if report is None and use_llm:
        try:
            report = _from_llm(inv)
        except LLMError as e:
            print(f"  (LLM categorization skipped: {e})")

    if report is None:
        report = _from_keywords(inv)

    report.itc_status, report.itc_note = itc_check(inv, report.category)
    report.anomalies = find_anomalies(
        inv,
        history=db.vendor_history(inv, db_path=db_path),
        baseline=db.vendor_history(inv, approved_only=True, db_path=db_path),
    )
    return report
