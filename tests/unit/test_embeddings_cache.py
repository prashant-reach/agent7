"""Tests for EmbeddingService's Redis cache — identical text+task_type must
be served from cache; batch calls only send the misses to the API."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.utils.embeddings import EmbeddingService


def _service_with_cache(cache_value=None):
    cache = MagicMock()
    cache.cache_get = AsyncMock(return_value=cache_value)
    cache.cache_set = AsyncMock()
    svc = EmbeddingService("fake-key", cache=cache)
    # Replace the real Gemini client with a mock
    svc.client = MagicMock()
    return svc, cache


def _api_response(vectors):
    resp = MagicMock()
    resp.embeddings = [MagicMock(values=v) for v in vectors]
    return resp


class TestEmbedCache:
    @pytest.mark.asyncio
    async def test_cache_hit_skips_api(self):
        svc, cache = _service_with_cache(cache_value=json.dumps([0.1, 0.2]))
        svc.client.aio.models.embed_content = AsyncMock()

        vec = await svc.embed("hello")

        assert vec == [0.1, 0.2]
        svc.client.aio.models.embed_content.assert_not_called()

    @pytest.mark.asyncio
    async def test_cache_miss_calls_api_and_stores(self):
        svc, cache = _service_with_cache(cache_value=None)
        svc.client.aio.models.embed_content = AsyncMock(return_value=_api_response([[0.3, 0.4]]))

        vec = await svc.embed("fresh text")

        assert vec == [0.3, 0.4]
        cache.cache_set.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_different_task_types_use_different_keys(self):
        svc, _ = _service_with_cache()
        k1 = svc._cache_key("same text", "RETRIEVAL_DOCUMENT")
        k2 = svc._cache_key("same text", "RETRIEVAL_QUERY")
        assert k1 != k2

    @pytest.mark.asyncio
    async def test_no_cache_still_works(self):
        svc = EmbeddingService("fake-key")  # no cache wired
        svc.client = MagicMock()
        svc.client.aio.models.embed_content = AsyncMock(return_value=_api_response([[1.0]]))
        assert await svc.embed("x") == [1.0]


class TestBatchCache:
    @pytest.mark.asyncio
    async def test_batch_only_sends_misses_and_preserves_order(self):
        svc, cache = _service_with_cache()
        # First text cached, second is a miss
        cache.cache_get = AsyncMock(side_effect=[json.dumps([0.9]), None])
        svc.client.aio.models.embed_content = AsyncMock(return_value=_api_response([[0.5]]))

        result = await svc.embed_batch(["cached-one", "miss-one"])

        assert result == [[0.9], [0.5]]
        # API called once, with only the missing text
        call = svc.client.aio.models.embed_content.call_args
        assert call.kwargs["contents"] == ["miss-one"]

    @pytest.mark.asyncio
    async def test_all_cached_batch_never_calls_api(self):
        svc, cache = _service_with_cache()
        cache.cache_get = AsyncMock(side_effect=[json.dumps([0.1]), json.dumps([0.2])])
        svc.client.aio.models.embed_content = AsyncMock()

        result = await svc.embed_batch(["a", "b"])

        assert result == [[0.1], [0.2]]
        svc.client.aio.models.embed_content.assert_not_called()
