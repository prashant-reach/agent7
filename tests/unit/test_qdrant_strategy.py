"""Tests for QdrantStrategy — replaces Mem0Strategy's semantic search.

Prioritized ahead of schedule due to mem0's hard monthly quota exhaustion
(see 2026-07-06 incident). Deliberately simpler than mem0's behavior: a
single cosine-similarity pass across episodic/semantic/procedural
collections, no BM25/entity-reranking (accepted regression, not an
oversight — see the module docstring in qdrant_strategy.py).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.models.working import WorkingMemoryState
from agent7.retrieval.strategies.qdrant_strategy import QdrantStrategy

pytestmark = [pytest.mark.asyncio]


def _make_context(user_id: str = "U1", message: str = "hello") -> WorkingMemoryState:
    return WorkingMemoryState(session_id="s1", user_id=user_id, current_message=message)


def _make_strategy():
    qdrant = MagicMock()
    qdrant.search = AsyncMock(return_value=[])
    embeddings = MagicMock()
    embeddings.embed = AsyncMock(return_value=[0.1, 0.2, 0.3])
    return QdrantStrategy(qdrant, embeddings), qdrant, embeddings


class TestRetrieve:
    async def test_empty_message_returns_no_results_without_searching(self):
        strategy, qdrant, embeddings = _make_strategy()

        results = await strategy.retrieve([], _make_context(message=""))

        assert results == []
        qdrant.search.assert_not_awaited()

    async def test_uses_precomputed_embedding_when_given(self):
        strategy, qdrant, embeddings = _make_strategy()

        await strategy.retrieve([0.9, 0.9], _make_context())

        embeddings.embed.assert_not_awaited()
        assert qdrant.search.await_args.args[1] == [0.9, 0.9]

    async def test_computes_embedding_when_none_given(self):
        strategy, qdrant, embeddings = _make_strategy()

        await strategy.retrieve([], _make_context(message="hello"))

        embeddings.embed.assert_awaited_once_with("hello", task_type="RETRIEVAL_QUERY")

    async def test_searches_all_three_collections_user_and_org_scoped(self):
        strategy, qdrant, embeddings = _make_strategy()

        await strategy.retrieve([0.1], _make_context(user_id="U1"))

        calls = qdrant.search.await_args_list
        collections_searched = {c.args[0] for c in calls}
        assert collections_searched == {"episodic", "semantic", "procedural"}
        filters_used = [c.kwargs["filters"] for c in calls]
        assert {"user_id": "U1"} in filters_used
        assert {"scope": "org"} in filters_used

    async def test_returns_formatted_retrieved_memories(self):
        strategy, qdrant, embeddings = _make_strategy()
        qdrant.search = AsyncMock(
            return_value=[
                {"id": "p1", "score": 0.8, "payload": {"content": "hello world", "memory_type": "episodic"}},
            ]
        )

        results = await strategy.retrieve([0.1], _make_context())

        assert len(results) > 0
        first = results[0]
        assert first.memory_id == "p1"
        assert first.content == "hello world"
        assert first.score == 0.8
        assert first.strategy == "qdrant"

    async def test_deduplicates_across_collections_and_scopes(self):
        strategy, qdrant, embeddings = _make_strategy()
        qdrant.search = AsyncMock(
            return_value=[{"id": "dup", "score": 0.5, "payload": {"content": "x"}}]
        )

        results = await strategy.retrieve([0.1], _make_context())

        # Same point id returned from every (collection, scope) call —
        # must appear only once in the final results.
        ids = [r.memory_id for r in results]
        assert ids.count("dup") == 1

    async def test_embedding_failure_degrades_to_no_results(self):
        strategy, qdrant, embeddings = _make_strategy()
        embeddings.embed = AsyncMock(side_effect=RuntimeError("OpenAI down"))

        results = await strategy.retrieve([], _make_context())

        assert results == []
        qdrant.search.assert_not_awaited()

    async def test_missing_payload_defaults_to_empty_content(self):
        strategy, qdrant, embeddings = _make_strategy()
        qdrant.search = AsyncMock(return_value=[{"id": "p1", "score": 0.5, "payload": {}}])

        results = await strategy.retrieve([0.1], _make_context())

        assert results[0].content == ""
        assert results[0].memory_type == "episodic"  # falls back to collection name
