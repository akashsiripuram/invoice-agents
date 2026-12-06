"""Shared settings for every agent.

Everything comes from the .env file, so switching LLM provider or model is a
one-line change there, with no code changes.
"""

import os

from dotenv import load_dotenv

# Reads the .env file into environment variables.
load_dotenv()

# Which LLM service the agents use: "gemini" (free tier) or "claude" (paid API).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")


def has_api_key() -> bool:
    """True if the key for the selected provider is set."""
    if LLM_PROVIDER == "gemini":
        return bool(GEMINI_API_KEY)
    if LLM_PROVIDER == "claude":
        return bool(ANTHROPIC_API_KEY)
    return False


def active_model() -> str:
    return GEMINI_MODEL if LLM_PROVIDER == "gemini" else CLAUDE_MODEL


def key_name() -> str:
    """Name of the .env variable the selected provider needs."""
    return "GEMINI_API_KEY" if LLM_PROVIDER == "gemini" else "ANTHROPIC_API_KEY"
