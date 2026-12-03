"""Shared OpenRouter helpers.

Every model call in Agent 7 rides a single OpenRouter account key
(config.deepseek_api_key). When that key's credits or spend limit run out,
OpenRouter rejects with HTTP 402/403 and the whole agent goes dark (the real
2026-07-08 outage). To survive that, the operator can configure a second key
(AGENT7_OPENROUTER_API_KEY_2); on a credit-exhaustion error the call fails
over to the next key in the ordered list.

This module is the one place that knows (a) how to recognize a billing
rejection and (b) how to fail over across keys. Consumers:
- engine/agent.py — the agentic loop rotates its persistent client via
  is_credit_exhaustion() (a persistent client is kept for connection reuse and
  bespoke tracing, so it can't use the per-call helper below).
- utils/simple_completion.py — lightweight classify/extract calls go through
  openrouter_chat_completion().
- tools/web_search.py — the :online search path (raw httpx) reuses
  is_credit_exhaustion() for its own key loop.
"""

from __future__ import annotations

import logging
from typing import Any

import openai

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def is_credit_exhaustion(exc: Exception) -> bool:
    """True when OpenRouter rejected the call for BILLING reasons — account
    credits gone (402 "Insufficient credits") or key spend limit hit (403 "Key
    limit exceeded"). Retrying the SAME key can't help; a human must top it up
    or the call must fail over to a different key.

    402 (Payment Required) is unconditionally a billing rejection, so it counts
    regardless of message wording — the failover must not depend on OpenRouter's
    exact English (a wording drift would silently re-open the 2026-07-08
    outage). 403 is ambiguous (bad key, missing permission, OR spend-limit), so
    it only counts when the message names a credit/spend-limit cause — and never
    for a transient rate-limit 403 (that's a live key, not a dead one).

    Handles both the OpenAI SDK exception shape (``.status_code`` on the
    exception) and the httpx shape used by the web-search path
    (``.response.status_code``).
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if status == 402:
        return True
    if status == 403:
        msg = str(exc).lower()
        if "rate limit" in msg:
            return False
        return (
            "key limit exceeded" in msg
            or "insufficient credits" in msg
            or "credits" in msg
            or "limit exceeded" in msg
        )
    return False


async def openrouter_chat_completion(*, keys: list[str], **create_kwargs: Any):
    """Call OpenRouter's chat.completions API, failing over across ``keys`` in
    order when a key is credit-exhausted.

    ``keys`` is the ordered key list (primary first). Empty entries are dropped.
    A fresh ``AsyncOpenAI`` client is built per key inside an ``async with`` so
    its httpx connection pool is closed on every path (success, failover, or
    error) rather than leaked. Any non-billing error (or a billing error on the
    last key) propagates to the caller unchanged.
    """
    usable = [k for k in keys if k]
    if not usable:
        raise RuntimeError("no OpenRouter API key configured")

    last_exc: Exception | None = None
    for index, key in enumerate(usable):
        async with openai.AsyncOpenAI(api_key=key, base_url=OPENROUTER_BASE_URL) as client:
            try:
                return await client.chat.completions.create(**create_kwargs)
            except Exception as exc:  # noqa: BLE001 — inspected, then re-raised
                if not (is_credit_exhaustion(exc) and index < len(usable) - 1):
                    raise
                logger.warning(
                    "OpenRouter key #%d credit-exhausted; failing over to key #%d",
                    index + 1, index + 2,
                )
                last_exc = exc
        # credit-exhausted on a non-last key: fall through to the next key
    # Unreachable: the loop either returns, fails over, or re-raises. The last
    # key's credit error is re-raised by the branch above, not here.
    assert last_exc is not None
    raise last_exc
