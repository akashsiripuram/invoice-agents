"""Unit tests for llm.py using a fake Gemini client (offline, no API key needed).

They check that we build the request correctly, parse the reply into our
Pydantic model, and turn Gemini's errors into our own LLMError classes.
"""

from types import SimpleNamespace

import pytest
from google import genai
from google.genai import errors, types

import config
import llm
from agents.extractor import extract_invoice
from models import Invoice

VALID_INVOICE_JSON = Invoice(
    vendor_name="Test Vendor",
    invoice_number="T-1",
    currency="INR",
    line_items=[{"description": "Item", "quantity": 2, "unit_price": 50, "amount": 100}],
    subtotal=100,
    tax_amount=0,
    total=100,
).model_dump_json()


class FakeModels:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.reply


def fake_reply(text, finish=types.FinishReason.STOP):
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(finish_reason=finish)])


@pytest.fixture
def gemini(monkeypatch):
    """Use Gemini with a fake key and a fake client; returns the fake for inspection."""
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    fake = FakeModels()
    monkeypatch.setattr(genai, "Client", lambda api_key, http_options=None: SimpleNamespace(models=fake))
    return fake


def test_extracts_text_invoice(gemini, tmp_path):
    gemini.reply = fake_reply(VALID_INVOICE_JSON)
    f = tmp_path / "inv.txt"
    f.write_text("Invoice T-1 from Test Vendor", encoding="utf-8")

    invoice = extract_invoice(f)

    assert invoice.vendor_name == "Test Vendor"
    call = gemini.calls[0]
    assert call["model"] == config.GEMINI_MODEL
    assert call["contents"][0] == "Invoice T-1 from Test Vendor"
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].response_json_schema == Invoice.model_json_schema()


def test_pdf_is_sent_as_attachment(gemini, tmp_path):
    gemini.reply = fake_reply(VALID_INVOICE_JSON)
    f = tmp_path / "inv.pdf"
    f.write_bytes(b"%PDF-1.4 fake")

    extract_invoice(f)

    part = gemini.calls[0]["contents"][0]
    assert part.inline_data.mime_type == "application/pdf"
    assert part.inline_data.data == b"%PDF-1.4 fake"


def test_bad_json_raises_llm_error(gemini):
    gemini.reply = fake_reply('{"vendor_name": "only this"}')
    with pytest.raises(llm.LLMError):
        llm.ask_structured("sys", "text", Invoice)


def test_cut_off_output_raises(gemini):
    gemini.reply = fake_reply(VALID_INVOICE_JSON, finish=types.FinishReason.MAX_TOKENS)
    with pytest.raises(llm.LLMError, match="cut off"):
        llm.ask_structured("sys", "text", Invoice)


def test_rate_limit_error(gemini):
    gemini.error = errors.ClientError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}})
    with pytest.raises(llm.LLMRateLimitError):
        llm.ask_structured("sys", "text", Invoice)


def test_invalid_key_error(gemini):
    gemini.error = errors.ClientError(
        400, {"error": {"message": "API key not valid. Please pass a valid API key.", "status": "INVALID_ARGUMENT"}}
    )
    with pytest.raises(llm.LLMAuthError):
        llm.ask_structured("sys", "text", Invoice)


def test_missing_key(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    with pytest.raises(llm.LLMAuthError, match="GEMINI_API_KEY"):
        llm.ask_structured("sys", "text", Invoice)
