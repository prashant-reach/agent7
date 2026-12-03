"""Simple (non-tool-calling) completions via DeepSeek/OpenRouter.

Shared by the lightweight classification/relevance-check call sites
(engines/feedback_processor.py, engines/knowledge_extractor.py,
channels/slack_adapter.py) that don't need the full agentic tool-calling loop
in engine/agent.py — just a single prompt in, text out.

Calls go through openrouter_chat_completion(), so they fail over to the backup
key when the primary OpenRouter key is credit-exhausted.
"""

from __future__ import annotations

from agent7.utils.openrouter import OPENROUTER_BASE_URL, openrouter_chat_completion

__all__ = ["OPENROUTER_BASE_URL", "simple_completion"]


async def simple_completion(
    *,
    keys: list[str],
    model: str,
    messages: list[dict],
    max_tokens: int,
    system: str | None = None,
) -> str:
    """Call a DeepSeek model via OpenRouter and return the response text.

    ``keys`` is the ordered OpenRouter key list (primary first) — typically
    ``config.openrouter_keys`` — failing over on credit exhaustion.
    """
    full_messages = ([{"role": "system", "content": system}] if system else []) + messages
    response = await openrouter_chat_completion(
        keys=keys,
        model=model,
        max_tokens=max_tokens,
        messages=full_messages,
    )
    return response.choices[0].message.content or ""
