"""Shared settings for every agent.

Keeping the client and model name in one place means that when you
change the model, every agent picks it up.
"""

import os

import anthropic
from dotenv import load_dotenv

# Reads ANTHROPIC_API_KEY (and anything else) from the .env file.
load_dotenv()

MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")


def get_client() -> anthropic.Anthropic:
    """Create the Claude client. It reads ANTHROPIC_API_KEY from the environment."""
    return anthropic.Anthropic()
