"""Unit tests for the native web_search tool (OpenRouter :online backend,
httpx mocked)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.tools.web_search import (
    WEB_SEARCH_TOOL_NAME,
    WebSearchClient,
    register_web_search_tool,
)


class TestWebSearchClient:
    @pytest.mark.asyncio
    async def test_returns_configured_error_when_no_key(self):
        client = WebSearchClient([])
        result = await client.search("anything")
        assert result["results"] == []
        assert "not configured" in result["error"]

    @pytest.mark.asyncio
    async def test_parses_openrouter_response_with_citations(self):
        payload = {
            "choices": [{
                "message": {
                    "content": "The answer is 42.",
                    "annotations": [
                        {"url_citation": {"url": "https://e.com", "title": "T", "content": "body"}},
                        {"url_citation": {"url": "https://e2.com", "title": "T2", "content": "body2"}},
                    ],
                }
            }]
        }
        resp = MagicMock()
        resp.json.return_value = payload
        resp.raise_for_status = MagicMock()
        ctx = AsyncMock()
        ctx.__aenter__.return_value.post = AsyncMock(return_value=resp)

        with patch("agent7.tools.web_search.httpx.AsyncClient", return_value=ctx):
            client = WebSearchClient(["sk-or-key"])
            result = await client.search("meaning of life", max_results=2)

        assert result["answer"] == "The answer is 42."
        assert [r["url"] for r in result["results"]] == ["https://e.com", "https://e2.com"]
        # Auth header + web plugin sent
        kwargs = ctx.__aenter__.return_value.post.call_args.kwargs
        assert kwargs["headers"]["Authorization"] == "Bearer sk-or-key"
        assert kwargs["json"]["plugins"][0]["id"] == "web"

    @pytest.mark.asyncio
    async def test_no_annotations_still_returns_answer(self):
        payload = {"choices": [{"message": {"content": "plain answer"}}]}
        resp = MagicMock()
        resp.json.return_value = payload
        resp.raise_for_status = MagicMock()
        ctx = AsyncMock()
        ctx.__aenter__.return_value.post = AsyncMock(return_value=resp)
        with patch("agent7.tools.web_search.httpx.AsyncClient", return_value=ctx):
            result = await WebSearchClient(["k"]).search("x")
        assert result["answer"] == "plain answer"
        assert result["results"] == []

    @pytest.mark.asyncio
    async def test_network_error_is_swallowed_into_result(self):
        ctx = AsyncMock()
        ctx.__aenter__.return_value.post = AsyncMock(side_effect=RuntimeError("boom"))
        with patch("agent7.tools.web_search.httpx.AsyncClient", return_value=ctx):
            client = WebSearchClient(["k"])
            result = await client.search("x")
        assert result["results"] == []
        assert "failed" in result["error"]


class _HttpxCreditError(Exception):
    """httpx.HTTPStatusError shape: status_code lives on .response."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status_code)


class TestKeyFailover:
    """When the primary OpenRouter key is credit-exhausted (402/403), the
    :online search path must fail over to the backup key."""

    @pytest.mark.asyncio
    async def test_fails_over_to_backup_key_on_credit_exhaustion(self):
        exhausted = MagicMock()
        exhausted.raise_for_status = MagicMock(
            side_effect=_HttpxCreditError("402 Insufficient credits", 402)
        )
        ok = MagicMock()
        ok.json.return_value = {"choices": [{"message": {"content": "from backup"}}]}
        ok.raise_for_status = MagicMock()
        post = AsyncMock(side_effect=[exhausted, ok])
        ctx = AsyncMock()
        ctx.__aenter__.return_value.post = post

        with patch("agent7.tools.web_search.httpx.AsyncClient", return_value=ctx):
            result = await WebSearchClient(["k1", "k2"]).search("q")

        assert result["answer"] == "from backup"
        assert post.await_count == 2
        # Second attempt authenticated with the backup key.
        assert post.call_args_list[1].kwargs["headers"]["Authorization"] == "Bearer k2"

    @pytest.mark.asyncio
    async def test_both_keys_exhausted_returns_error(self):
        resp = MagicMock()
        resp.raise_for_status = MagicMock(
            side_effect=_HttpxCreditError("Key limit exceeded", 403)
        )
        post = AsyncMock(return_value=resp)
        ctx = AsyncMock()
        ctx.__aenter__.return_value.post = post

        with patch("agent7.tools.web_search.httpx.AsyncClient", return_value=ctx):
            result = await WebSearchClient(["k1", "k2"]).search("q")

        assert result["results"] == []
        assert "failed" in result["error"]
        assert post.await_count == 2

    @pytest.mark.asyncio
    async def test_non_billing_error_does_not_fail_over_with_two_keys(self):
        post = AsyncMock(side_effect=RuntimeError("boom"))
        ctx = AsyncMock()
        ctx.__aenter__.return_value.post = post

        with patch("agent7.tools.web_search.httpx.AsyncClient", return_value=ctx):
            result = await WebSearchClient(["k1", "k2"]).search("q")

        assert result["results"] == []
        assert "failed" in result["error"]
        assert post.await_count == 1          # a non-billing error must NOT rotate

    @pytest.mark.asyncio
    async def test_empty_primary_key_is_dropped_uses_backup(self):
        client = WebSearchClient(["", "k2"])
        assert client.is_available is True
        resp = MagicMock()
        resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        resp.raise_for_status = MagicMock()
        post = AsyncMock(return_value=resp)
        ctx = AsyncMock()
        ctx.__aenter__.return_value.post = post

        with patch("agent7.tools.web_search.httpx.AsyncClient", return_value=ctx):
            result = await client.search("q")

        assert result["answer"] == "ok"
        assert post.call_args_list[0].kwargs["headers"]["Authorization"] == "Bearer k2"


class TestCaching:
    @pytest.mark.asyncio
    async def test_cache_hit_skips_network(self):
        cache = MagicMock()
        cache.cache_get = AsyncMock(return_value='{"answer": "cached", "results": []}')
        cache.cache_set = AsyncMock()
        client = WebSearchClient(["k"], cache=cache)

        with patch("agent7.tools.web_search.httpx.AsyncClient") as http:
            result = await client.search("repeat question")

        assert result["answer"] == "cached"
        http.assert_not_called()

    @pytest.mark.asyncio
    async def test_miss_searches_and_caches_success(self):
        cache = MagicMock()
        cache.cache_get = AsyncMock(return_value=None)
        cache.cache_set = AsyncMock()
        payload = {"choices": [{"message": {"content": "fresh"}}]}
        resp = MagicMock()
        resp.json.return_value = payload
        resp.raise_for_status = MagicMock()
        ctx = AsyncMock()
        ctx.__aenter__.return_value.post = AsyncMock(return_value=resp)

        with patch("agent7.tools.web_search.httpx.AsyncClient", return_value=ctx):
            result = await WebSearchClient(["k"], cache=cache).search("new question")

        assert result["answer"] == "fresh"
        cache.cache_set.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_errors_are_not_cached(self):
        cache = MagicMock()
        cache.cache_get = AsyncMock(return_value=None)
        cache.cache_set = AsyncMock()
        ctx = AsyncMock()
        ctx.__aenter__.return_value.post = AsyncMock(side_effect=RuntimeError("down"))

        with patch("agent7.tools.web_search.httpx.AsyncClient", return_value=ctx):
            result = await WebSearchClient(["k"], cache=cache).search("q")

        assert result["error"]
        cache.cache_set.assert_not_called()


class TestRegistration:
    def test_registers_web_search_tool(self):
        registry = MagicMock()
        names = register_web_search_tool(registry, WebSearchClient(["k"]))
        assert names == [WEB_SEARCH_TOOL_NAME]
        registry.register_custom_tool.assert_called_once()
        kwargs = registry.register_custom_tool.call_args.kwargs
        assert kwargs["name"] == WEB_SEARCH_TOOL_NAME
