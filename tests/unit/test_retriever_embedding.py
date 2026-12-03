"""Regression test: MemoryRetriever must actually compute a query embedding
now that QdrantStrategy needs a real vector (previously this was always an
empty list — mem0 and Postgres both handled search without one).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.models.working import WorkingMemoryState
from agent7.retrieval.retriever import MemoryRetriever

pytestmark = [pytest.mark.asyncio]


def _make_context(message: str = "hello") -> WorkingMemoryState:
    return WorkingMemoryState(session_id="s1", user_id="U1", current_message=message)


def _make_retriever(embed_result=None, embed_side_effect=None):
    strategy = MagicMock()
    strategy.name = "fake"
    strategy.retrieve = AsyncMock(return_value=[])
    embeddings = MagicMock()
    embeddings.embed = AsyncMock(return_value=embed_result or [0.1], side_effect=embed_side_effect)
    retriever = MemoryRetriever(
        postgres=MagicMock(), embeddings=embeddings, strategies=[strategy],
    )
    return retriever, strategy, embeddings


class TestQueryEmbeddingComputation:
    async def test_computes_and_passes_embedding_to_strategies(self):
        retriever, strategy, embeddings = _make_retriever(embed_result=[0.9, 0.8])

        await retriever.retrieve(query="hello", session_context=_make_context())

        embeddings.embed.assert_awaited_once_with("hello", task_type="RETRIEVAL_QUERY")
        strategy.retrieve.assert_awaited_once()
        assert strategy.retrieve.await_args.args[0] == [0.9, 0.8]

    async def test_empty_query_skips_embedding_call(self):
        retriever, strategy, embeddings = _make_retriever()

        await retriever.retrieve(query="", session_context=_make_context())

        embeddings.embed.assert_not_awaited()
        assert strategy.retrieve.await_args.args[0] == []

    async def test_embedding_failure_degrades_to_empty_vector_not_raise(self):
        retriever, strategy, embeddings = _make_retriever(embed_side_effect=RuntimeError("OpenAI down"))

        await retriever.retrieve(query="hello", session_context=_make_context())

        strategy.retrieve.assert_awaited_once()
        assert strategy.retrieve.await_args.args[0] == []
