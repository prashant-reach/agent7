"""Native web search — replaces Composio's web-search toolkits with a single
direct tool routed through OpenRouter's web plugin (the ``:online`` suffix).

Why OpenRouter instead of a dedicated search API: agent7 already holds an
OpenRouter key for the DeepSeek engine, so search needs no new account or
key. OpenRouter injects live web results (Exa-powered, ~$0.005/search) into a
small model call, which returns a grounded answer plus source citations.

The provider seam stays thin: ``_search_openrouter`` is the only
provider-specific code, so Tavily/Brave/Serper can drop in later by adding a
``_search_<provider>`` method and switching the constructor's ``provider``.

Registered as an org-shared custom tool: it takes no ``user_id`` (no
per-employee scoping).
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

import httpx

from agent7.utils.openrouter import is_credit_exhaustion

logger = logging.getLogger(__name__)

_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Small, cheap model for the search-and-summarize call. The :online suffix
# tells OpenRouter to run a web search and inject results before the model
# answers.
_SEARCH_MODEL = "deepseek/deepseek-v4-flash:online"

# Identical queries within this window return the cached result — repeat
# lookups are common (same question re-asked, retries, multi-user overlap)
# and each live search costs ~$0.005 plus seconds of latency. 15 minutes is
# short enough that news/prices stay usefully fresh.
_CACHE_TTL = 15 * 60


class WebSearchClient:
    """Thin wrapper over a web-search provider. Currently OpenRouter :online."""

    def __init__(
        self, keys: list[str], provider: str = "openrouter", timeout: float = 30.0,
        cache: Any = None,
    ):
        # Ordered OpenRouter keys (primary first, then the credit-exhaustion
        # fallback) — typically config.openrouter_keys. Empty entries dropped.
        self._keys = [k for k in keys if k]
        self.provider = provider
        self._timeout = timeout
        # Optional RedisStore (duck-typed: cache_get/cache_set).
        self._cache = cache

    @property
    def is_available(self) -> bool:
        return bool(self._keys)

    async def search(self, query: str, max_results: int = 5) -> dict:
        if not self._keys:
            return {"error": "web search is not configured", "results": []}

        cache_key = self._cache_key(query, max_results)
        if self._cache is not None:
            try:
                raw = await self._cache.cache_get(cache_key)
                if raw:
                    return json.loads(raw)
            except Exception:
                logger.debug("web_search cache read failed", exc_info=True)

        if self.provider == "openrouter":
            result = await self._search_openrouter(query, max_results)
        else:
            return {"error": f"unknown web search provider: {self.provider}", "results": []}

        # Only cache successful searches — errors should retry immediately.
        if self._cache is not None and not result.get("error"):
            try:
                await self._cache.cache_set(cache_key, json.dumps(result), ttl=_CACHE_TTL)
            except Exception:
                logger.debug("web_search cache write failed", exc_info=True)
        return result

    @staticmethod
    def _cache_key(query: str, max_results: int) -> str:
        normalized = " ".join(query.lower().split())
        digest = hashlib.sha256(f"{normalized}|{max_results}".encode()).hexdigest()
        return f"websearch:{digest}"

    async def _search_openrouter(self, query: str, max_results: int) -> dict:
        payload: dict[str, Any] = {
            "model": _SEARCH_MODEL,
            "plugins": [{"id": "web", "max_results": max_results}],
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a web search engine. Answer the query concisely and "
                        "factually from the web results provided to you. Include "
                        "concrete facts, numbers, and dates. Do not editorialize."
                    ),
                },
                {"role": "user", "content": query},
            ],
        }
        # Try each OpenRouter key in order; on credit exhaustion (402/403) fail
        # over to the next. Any other error, or a billing error on the last
        # key, is surfaced to the model as an error string.
        data = None
        last_error: Exception | None = None
        for index, key in enumerate(self._keys):
            headers = {"Authorization": f"Bearer {key}"}
            try:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    resp = await client.post(_OPENROUTER_URL, json=payload, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                break
            except Exception as e:  # noqa: BLE001 — surfaced to the model as text
                if is_credit_exhaustion(e) and index < len(self._keys) - 1:
                    logger.warning(
                        "web_search: OpenRouter key #%d credit-exhausted; failing over to key #%d",
                        index + 1, index + 2,
                    )
                    last_error = e
                    continue
                logger.warning("OpenRouter web search failed for %r: %s", query, e)
                return {"error": f"web search failed: {e}", "results": []}
        if data is None:
            return {"error": f"web search failed: {last_error}", "results": []}

        message = (data.get("choices") or [{}])[0].get("message", {})
        answer = message.get("content", "") or ""
        # OpenRouter returns url_citation annotations for the injected results.
        results = []
        for ann in message.get("annotations") or []:
            cite = ann.get("url_citation") or {}
            if cite.get("url"):
                results.append({
                    "title": cite.get("title", ""),
                    "url": cite.get("url", ""),
                    "content": cite.get("content", "")[:500],
                })
        return {"answer": answer, "results": results}


WEB_SEARCH_TOOL_NAME = "web_search"

_WEB_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "What to search the web for."},
        "max_results": {"type": "integer", "description": "How many results to return (default 5)."},
    },
    "required": ["query"],
}


def register_web_search_tool(registry: Any, client: WebSearchClient) -> list[str]:
    """Register the ``web_search`` tool into the ToolRegistry.

    The handler takes no ``user_id`` — web search is org-shared, not scoped to
    a caller's Google identity.
    """

    async def handler(query: str, max_results: int = 5) -> str:
        result = await client.search(query, max_results=max_results)
        return str(result)

    registry.register_custom_tool(
        name=WEB_SEARCH_TOOL_NAME,
        description="Search the internet for current information. Returns a short answer plus source links.",
        input_schema=_WEB_SEARCH_SCHEMA,
        handler=handler,
    )
    logger.info("Registered native web_search tool (provider=%s)", client.provider)
    return [WEB_SEARCH_TOOL_NAME]
