"""Tests for EmbeddingService — Gemini API (Google AI Studio) embeddings,
replacing OpenAI after its embeddings quota ran out (2026-07-06 incident).

Covers: task_type threading (RETRIEVAL_DOCUMENT default vs RETRIEVAL_QUERY
for search, SEMANTIC_SIMILARITY for rephrase detection), the disabled
(no-API-key) state, and embed_batch's single-call batching (confirmed
directly against the real API that gemini-embedding-001 accepts a list of
strings in one embed_content call and returns one embedding per input, in
order — an earlier assumption that it only took one input per call was
wrong).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.utils.embeddings import EmbeddingService

pytestmark = [pytest.mark.asyncio]


def _make_response(vectors: list[list[float]]):
    response = MagicMock()
    response.embeddings = []
    for vector in vectors:
        embedding = MagicMock()
        embedding.values = vector
        response.embeddings.append(embedding)
    return response


class TestEmbed:
    async def test_calls_gemini_with_retrieval_document_by_default(self):
        with patch("agent7.utils.embeddings.genai.Client") as mock_client_cls:
            client = MagicMock()
            client.aio.models.embed_content = AsyncMock(return_value=_make_response([[0.1, 0.2]]))
            mock_client_cls.return_value = client
            service = EmbeddingService("fake-key")

            result = await service.embed("hello world")

            assert result == [0.1, 0.2]
            call_kwargs = client.aio.models.embed_content.await_args.kwargs
            assert call_kwargs["model"] == "gemini-embedding-001"
            assert call_kwargs["contents"] == "hello world"
            assert call_kwargs["config"].task_type == "RETRIEVAL_DOCUMENT"
            assert call_kwargs["config"].output_dimensionality == 1536

    async def test_passes_through_explicit_task_type(self):
        with patch("agent7.utils.embeddings.genai.Client") as mock_client_cls:
            client = MagicMock()
            client.aio.models.embed_content = AsyncMock(return_value=_make_response([[0.1]]))
            mock_client_cls.return_value = client
            service = EmbeddingService("fake-key")

            await service.embed("search query", task_type="RETRIEVAL_QUERY")

            config = client.aio.models.embed_content.await_args.kwargs["config"]
            assert config.task_type == "RETRIEVAL_QUERY"

    async def test_no_api_key_raises_runtime_error(self):
        service = EmbeddingService("")

        with pytest.raises(RuntimeError, match="disabled"):
            await service.embed("hello")


class TestEmbedBatch:
    async def test_empty_list_returns_empty_without_calling_client(self):
        with patch("agent7.utils.embeddings.genai.Client") as mock_client_cls:
            client = MagicMock()
            client.aio.models.embed_content = AsyncMock()
            mock_client_cls.return_value = client
            service = EmbeddingService("fake-key")

            result = await service.embed_batch([])

            assert result == []
            client.aio.models.embed_content.assert_not_awaited()

    async def test_sends_all_texts_in_one_call_and_preserves_order(self):
        with patch("agent7.utils.embeddings.genai.Client") as mock_client_cls:
            client = MagicMock()
            client.aio.models.embed_content = AsyncMock(
                return_value=_make_response([[1.0], [2.0], [3.0]])
            )
            mock_client_cls.return_value = client
            service = EmbeddingService("fake-key")

            result = await service.embed_batch(["a", "bb", "ccc"])

            assert result == [[1.0], [2.0], [3.0]]
            client.aio.models.embed_content.assert_awaited_once()
            call_kwargs = client.aio.models.embed_content.await_args.kwargs
            assert call_kwargs["contents"] == ["a", "bb", "ccc"]
            assert call_kwargs["config"].task_type == "RETRIEVAL_DOCUMENT"

    async def test_passes_through_explicit_task_type(self):
        with patch("agent7.utils.embeddings.genai.Client") as mock_client_cls:
            client = MagicMock()
            client.aio.models.embed_content = AsyncMock(return_value=_make_response([[1.0]]))
            mock_client_cls.return_value = client
            service = EmbeddingService("fake-key")

            await service.embed_batch(["a"], task_type="SEMANTIC_SIMILARITY")

            config = client.aio.models.embed_content.await_args.kwargs["config"]
            assert config.task_type == "SEMANTIC_SIMILARITY"

    async def test_no_api_key_raises_runtime_error(self):
        service = EmbeddingService("")

        with pytest.raises(RuntimeError, match="disabled"):
            await service.embed_batch(["hello"])
