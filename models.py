"""The shape of the data that agents pass to each other.

This is the "contract" between agents: the Extractor produces an Invoice,
the Validator a ValidationReport, the Categorizer a CategoryReport.
Pydantic checks the types, so a broken handoff fails loudly instead of silently.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str = Field(description="What was bought, as written on the invoice")
    quantity: float = Field(description="Number of units; use 1 if not stated")
    unit_price: float = Field(description="Price per unit before tax")
    amount: float = Field(description="Line total before tax, as printed on the invoice")


class Invoice(BaseModel):
    vendor_name: str = Field(description="Company that issued the invoice")
    vendor_gstin: Optional[str] = Field(
        default=None, description="Vendor's 15-character GSTIN, exactly as printed; null if absent"
    )
    invoice_number: str = Field(description="Invoice number exactly as printed")
    invoice_date: Optional[str] = Field(
        default=None, description="Invoice date in YYYY-MM-DD format; null if absent"
    )
    due_date: Optional[str] = Field(
        default=None, description="Payment due date in YYYY-MM-DD format; null if absent"
    )
    currency: str = Field(description="ISO currency code such as INR or USD")
    line_items: List[LineItem]
    subtotal: float = Field(description="Total before tax, as printed")
    tax_amount: float = Field(description="Total tax (CGST + SGST + IGST etc.), as printed; 0 if none")
    total: float = Field(description="Final amount payable, as printed")
    notes: Optional[str] = Field(
        default=None,
        description="Anything unclear or unreadable in the document; null if everything was clear",
    )


# ---------------------------------------------------------------------------
# Validator output
# ---------------------------------------------------------------------------


class ValidationIssue(BaseModel):
    code: str  # short machine-readable id, e.g. "LINE_MATH"
    severity: Literal["error", "warning"]
    field: str  # which part of the invoice, e.g. "line_items[2]"
    message: str  # human-readable explanation


class ReviewSummary(BaseModel):
    """Claude's judgment on an invoice that the rule checks flagged."""

    recommended_action: Literal["approve", "ask_vendor", "reject"] = Field(
        description="approve = issues are harmless; ask_vendor = needs clarification "
        "or a corrected invoice; reject = duplicate or clearly invalid"
    )
    likely_cause: str = Field(description="One sentence: the most likely reason for the issues")
    explanation: str = Field(description="2-4 sentences an accounts clerk can act on")
    questions_for_vendor: List[str] = Field(
        description="Specific questions to send the vendor; empty if none are needed"
    )


class ValidationReport(BaseModel):
    invoice_number: str
    vendor_name: str
    status: Literal["passed", "needs_review", "failed"]
    issues: List[ValidationIssue]
    review: Optional[ReviewSummary] = None  # only filled when the LLM was consulted


# ---------------------------------------------------------------------------
# Categorizer output
# ---------------------------------------------------------------------------

ExpenseCategory = Literal[
    "Office Supplies",
    "Software & Subscriptions",
    "Food & Catering",
    "Travel",
    "Utilities",
    "Rent",
    "Professional Services",
    "Equipment & Hardware",
    "Marketing",
    "Repairs & Maintenance",
    "Other",
]


class CategorySuggestion(BaseModel):
    """What the LLM returns when asked to categorize an invoice."""

    category: ExpenseCategory
    confidence: Literal["high", "medium", "low"]
    reason: str = Field(description="One short sentence explaining the choice")


class Anomaly(BaseModel):
    code: str  # e.g. "PRICE_INCREASE"
    severity: Literal["info", "warning"]  # warnings send the invoice to review
    message: str


class CategoryReport(BaseModel):
    category: str  # an ExpenseCategory, or "Uncategorized"
    source: Literal["vendor_history", "llm", "keywords", "none"]  # how it was decided
    confidence: Literal["high", "medium", "low"]
    reason: str
    itc_status: Literal["eligible", "blocked", "check", "not_applicable"]  # GST input tax credit
    itc_note: str
    anomalies: List[Anomaly]


# ---------------------------------------------------------------------------
# Whole pipeline output
# ---------------------------------------------------------------------------


class PipelineResult(BaseModel):
    invoice: Invoice
    validation: ValidationReport
    category: CategoryReport
    # Validator status, raised from "passed" to "needs_review" if the
    # Categorizer found warning-level anomalies.
    final_status: Literal["passed", "needs_review", "failed"]
