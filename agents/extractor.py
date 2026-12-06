"""Agent 1: the Extractor.

Job: turn an invoice file (PDF, image or plain text) into a validated
Invoice object. It only *reads*: it must copy numbers exactly as printed,
even if they look wrong. Catching wrong numbers is the Validator's job.
Splitting the work this way is the core idea of a multi-agent system:
each agent has one clear responsibility.
"""

import base64
from pathlib import Path

from llm import LLMError, ask_structured
from models import Invoice

SYSTEM_PROMPT = """You are an invoice data extraction agent in an accounts-payable pipeline.

Read the invoice you are given and fill in every field of the schema.

Rules:
- Copy every number exactly as printed. Do not recalculate, round or correct anything,
  even if the math looks wrong. A later agent checks the math, so a "fixed" number
  would hide a real error from it.
- Write dates as YYYY-MM-DD. Indian invoices usually write dates as DD/MM/YYYY.
- If a field is missing, use null (or 0 for tax when no tax is shown).
- If something is blurry, cut off or ambiguous, say so in `notes` instead of guessing."""

IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


class ExtractionError(Exception):
    """Raised when the model could not produce an Invoice."""


def _file_to_content_block(path: Path) -> dict:
    """Package the file the way the Claude API expects it."""
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
        return {
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": data},
        }

    if suffix in IMAGE_TYPES:
        data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": IMAGE_TYPES[suffix], "data": data},
        }

    if suffix == ".txt":
        return {"type": "text", "text": path.read_text(encoding="utf-8")}

    raise ValueError(f"Unsupported file type: {suffix} (use .pdf, .txt or an image)")


def extract_invoice(path: str | Path) -> Invoice:
    """Read one invoice file and return the extracted Invoice."""
    path = Path(path)
    content = [
        _file_to_content_block(path),
        {"type": "text", "text": "Extract this invoice."},
    ]
    try:
        return ask_structured(SYSTEM_PROMPT, content, Invoice, label=f"for {path.name}")
    except LLMError as e:
        raise ExtractionError(str(e)) from e
