"""Who the agent is, and who it works for.

    AGENT7_AGENT_NAME="Jarvis"            # what it calls itself (default: Agent 7)
    AGENT7_ORG_NAME="Acme"                # "Chief of Staff at <org>"
    AGENT7_ORG_DESCRIPTION="a B2B payments startup in Berlin"

Read once at import from the environment (or the local `.env`).

Renaming is done at the two boundaries where the name can leave the process,
not at the hundred places it is written: every request to the model (system
prompt, tool descriptions, history labels) and every payload sent to Slack
(messages, modals, App Home) passes through `brand()`. With the default name
nothing is installed and nothing is rewritten. The package, the `AGENT7_` env
prefix and database names stay `agent7` — that is the code name, not the
persona.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_AGENT_NAME = "Agent 7"


def _setting(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        from dotenv import dotenv_values

        return (dotenv_values(".env").get(name) or "").strip() or default
    except Exception:  # noqa: BLE001 — python-dotenv missing or unreadable .env
        return default


ORG_NAME = _setting("AGENT7_ORG_NAME", "Acme")
ORG_DESCRIPTION = _setting("AGENT7_ORG_DESCRIPTION", "a growing company")

# Quotes/backslashes would corrupt JSON-encoded Slack blocks; keep it a plain label.
AGENT_NAME = re.sub(r'["\\\n\r]', "", _setting("AGENT7_AGENT_NAME", DEFAULT_AGENT_NAME))[:40] or (
    DEFAULT_AGENT_NAME
)


def brand(value: Any) -> Any:
    """Swap the default persona name for the configured one, through nested
    dicts/lists. A no-op when the agent has not been renamed."""
    if AGENT_NAME == DEFAULT_AGENT_NAME:
        return value
    if isinstance(value, str):
        return value.replace(DEFAULT_AGENT_NAME, AGENT_NAME)
    if isinstance(value, list):
        return [brand(v) for v in value]
    if isinstance(value, tuple):
        return tuple(brand(v) for v in value)
    if isinstance(value, dict):
        return {k: brand(v) for k, v in value.items()}
    return value


_installed = False


def install_branding() -> bool:
    """Route every model request and every Slack call through `brand()`.
    Called once at startup; does nothing unless the agent was renamed."""
    global _installed
    if _installed or AGENT_NAME == DEFAULT_AGENT_NAME:
        return False

    from openai.resources.chat.completions import AsyncCompletions
    from slack_sdk.web.async_client import AsyncWebClient

    llm_create = AsyncCompletions.create
    slack_call = AsyncWebClient.api_call

    async def create(self, *args, **kwargs):
        for key in ("messages", "tools"):
            if key in kwargs:
                kwargs[key] = brand(kwargs[key])
        return await llm_create(self, *args, **kwargs)

    async def api_call(self, api_method, **kwargs):
        for key in ("json", "data", "params"):
            if isinstance(kwargs.get(key), dict):
                kwargs[key] = brand(kwargs[key])
        return await slack_call(self, api_method, **kwargs)

    AsyncCompletions.create = create
    AsyncWebClient.api_call = api_call
    _installed = True
    logger.info("Agent persona name: %s", AGENT_NAME)
    return True
