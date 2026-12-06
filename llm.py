"""One shared way for every agent to ask an LLM for structured output.

Agents never talk to Gemini or Claude directly. They call ask_structured()
with a system prompt, their input, and the Pydantic model they want back.
This file translates that into the selected provider's API, so switching
provider (LLM_PROVIDER in .env) needs no change in any agent.

Errors are translated too: every provider's errors become one of the
LLMError classes below, so the CLI and UI handle them the same way.
"""

from dataclasses import dataclass
from typing import Type, TypeVar

import httpx2
from pydantic import BaseModel, ValidationError

import config

T = TypeVar("T", bound=BaseModel)


@dataclass
class Attachment:
    """A file sent to the model, e.g. a PDF or an image of an invoice."""

    data: bytes
    mime_type: str  # e.g. "application/pdf", "image/png"


# A request's content: plain text and/or attachments, in order.
Content = list[str | Attachment]


class LLMError(Exception):
    """The model could not produce the requested structure."""


class LLMAuthError(LLMError):
    """API key missing or rejected."""


class LLMRateLimitError(LLMError):
    """Too many requests (on the Gemini free tier: per-minute or daily limit)."""


class LLMConnectionError(LLMError):
    """Could not reach the provider (network problem)."""


def ask_structured(system: str, content: Content | str, output_format: Type[T], label: str = "") -> T:
    """Send one request and return a validated instance of `output_format`."""
    if isinstance(content, str):
        content = [content]
    if not config.has_api_key():
        raise LLMAuthError(f"{config.key_name()} is not set in your .env file.")

    if config.LLM_PROVIDER == "gemini":
        return _ask_gemini(system, content, output_format, label)
    if config.LLM_PROVIDER == "claude":
        return _ask_claude(system, content, output_format, label)
    raise LLMError(f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}'. Use 'gemini' or 'claude'.")


# ---------------------------------------------------------------------------
# Gemini (free tier)
# ---------------------------------------------------------------------------


def _ask_gemini(system: str, content: Content, output_format: Type[T], label: str) -> T:
    from google import genai
    from google.genai import errors, types

    # Free-tier servers are often busy (503) or briefly rate-limited (429).
    # Retry up to 4 times, waiting longer each time, before giving up.
    client = genai.Client(
        api_key=config.GEMINI_API_KEY,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0, max_delay=30.0)
        ),
    )
    parts = [
        types.Part.from_bytes(data=item.data, mime_type=item.mime_type)
        if isinstance(item, Attachment)
        else item
        for item in content
    ]

    try:
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=system,
                # Forces the reply to be JSON matching our Pydantic schema.
                response_mime_type="application/json",
                response_json_schema=output_format.model_json_schema(),
            ),
        )
    except errors.ClientError as e:
        if e.code == 429:
            raise LLMRateLimitError(
                "Gemini free-tier limit reached. Wait a minute (per-minute limit) "
                "or until tomorrow (daily limit)."
            ) from e
        if e.code in (401, 403) or "API key" in str(e) or "API_KEY" in str(e):
            raise LLMAuthError("Gemini rejected the API key. Check GEMINI_API_KEY in .env.") from e
        raise LLMError(f"Gemini error {e.code}: {e.message}") from e
    except errors.ServerError as e:
        raise LLMError(f"Gemini server error {e.code}, still failing after 4 tries. Try again later.") from e
    except httpx2.TransportError as e:
        raise LLMConnectionError("Could not reach Gemini. Check your internet connection.") from e

    # Always check why the model stopped before trusting the output.
    if not response.candidates:
        raise LLMError(f"Gemini blocked the request {label}".strip())
    reason = response.candidates[0].finish_reason
    if reason == types.FinishReason.MAX_TOKENS:
        raise LLMError(f"Output was cut off {label}".strip())
    if reason not in (types.FinishReason.STOP, None):
        raise LLMError(f"Gemini stopped early ({reason.name}) {label}".strip())

    try:
        return output_format.model_validate_json(response.text)
    except (ValidationError, TypeError) as e:
        raise LLMError(f"Gemini returned data that doesn't match the schema {label}".strip()) from e


# ---------------------------------------------------------------------------
# Claude (paid API, optional)
# ---------------------------------------------------------------------------


def _to_claude_block(item: str | Attachment) -> dict:
    if isinstance(item, str):
        return {"type": "text", "text": item}
    import base64

    data = base64.standard_b64encode(item.data).decode("utf-8")
    block_type = "document" if item.mime_type == "application/pdf" else "image"
    return {"type": block_type, "source": {"type": "base64", "media_type": item.mime_type, "data": data}}


def _ask_claude(system: str, content: Content, output_format: Type[T], label: str) -> T:
    import anthropic

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    try:
        response = client.beta.messages.parse(
            model=config.CLAUDE_MODEL,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": [_to_claude_block(i) for i in content]}],
            output_format=output_format,
            # If the model declines a request, the API retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError as e:
        raise LLMAuthError("Claude rejected the API key. Check ANTHROPIC_API_KEY in .env.") from e
    except anthropic.RateLimitError as e:
        raise LLMRateLimitError("Claude rate limit reached. Wait a minute and try again.") from e
    except anthropic.APIConnectionError as e:
        raise LLMConnectionError("Could not reach Claude. Check your internet connection.") from e
    except anthropic.APIStatusError as e:
        raise LLMError(f"Claude error {e.status_code}: {e.message}") from e

    if response.stop_reason == "refusal":
        raise LLMError(f"Model declined the request {label}".strip())
    if response.stop_reason == "max_tokens":
        raise LLMError(f"Output was cut off {label}".strip())
    if response.parsed_output is None:
        raise LLMError(f"No structured output returned {label}".strip())
    return response.parsed_output
