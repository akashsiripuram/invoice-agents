"""One shared way for every agent to ask Claude for structured output.

Each agent passes its own system prompt, its input, and the Pydantic
model it wants back. Error handling and stop-reason checks live here once
instead of being copied into every agent.
"""

from typing import Type, TypeVar

from pydantic import BaseModel

from config import MODEL, get_client

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Raised when the model could not produce the requested structure."""


def ask_structured(system: str, content: list[dict] | str, output_format: Type[T], label: str = "") -> T:
    """Send one request and return a validated instance of `output_format`."""
    client = get_client()

    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": content}],
        # Forces the reply to match the schema and parses it for us.
        output_format=output_format,
        # If the model declines a request, the API retries on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )

    # Always check why the model stopped before trusting the output.
    if response.stop_reason == "refusal":
        raise LLMError(f"Model declined the request {label}".strip())
    if response.stop_reason == "max_tokens":
        raise LLMError(f"Output was cut off {label}".strip())
    if response.parsed_output is None:
        raise LLMError(f"No structured output returned {label}".strip())

    return response.parsed_output
