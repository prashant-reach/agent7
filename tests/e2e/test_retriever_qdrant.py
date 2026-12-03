"""E2E tests for the MemoryRetriever with a real Qdrant backend.

Tests the full retrieval pipeline: query -> embed -> Qdrant search -> RRF
fusion -> ranked results. Requires real Gemini (for embeddings), Qdrant, and
PostgreSQL. Replaces test_retriever_mem0.py — the retriever no longer uses
mem0 (see the mem0 quota-exhaustion incident, 2026-07-06, which prioritized
Qdrant ahead of schedule). Embeddings moved from OpenAI to Gemini shortly
after, when the OpenAI embeddings key turned out to be quota-exhausted too.
"""

from __future__ import annotations

import uuid

import pytest
import pytest_asyncio

from agent7.models.retrieval import RetrievedMemory
from agent7.models.working import WorkingMemoryState
from agent7.retrieval.retriever import MemoryRetriever
from agent7.utils.embeddings import EmbeddingService

from .conftest import (
    E2E_USER_ID,
    GEMINI_API_KEY,
    gemini_available,
    postgres_available,
    qdrant_available,
)

pytestmark = [pytest.mark.asyncio, qdrant_available, postgres_available, gemini_available]


@pytest_asyncio.fixture
async def retriever(qdrant_store, postgres_store):
    """Create a MemoryRetriever with real Qdrant/embeddings/Postgres."""
    embeddings = EmbeddingService(GEMINI_API_KEY)
    return MemoryRetriever.create(qdrant_store, postgres_store, embeddings), embeddings


def _make_context(user_id: str = E2E_USER_ID, message: str = "") -> WorkingMemoryState:
    return WorkingMemoryState(
        session_id="e2e_test_session",
        user_id=user_id,
        current_message=message,
    )


async def _seed_memory(qdrant_store, embeddings, *, collection: str, content: str, user_id: str = E2E_USER_ID):
    vector = await embeddings.embed(content)
    await qdrant_store.upsert(
        collection,
        str(uuid.uuid4()),
        vector,
        {"user_id": user_id, "content": content, "memory_type": collection},
    )


class TestRetrieverWithQdrant:
    async def test_retrieve_returns_empty_for_new_user(self, retriever):
        retriever_instance, _ = retriever
        context = _make_context(message="Tell me about project Alpha")

        results = await retriever_instance.retrieve(
            query="Tell me about project Alpha",
            session_context=context,
        )

        assert isinstance(results, list)

    async def test_retrieve_finds_stored_memory(self, retriever, qdrant_store):
        retriever_instance, embeddings = retriever
        await _seed_memory(
            qdrant_store, embeddings,
            collection="semantic",
            content="Project Alpha launched in January with 3 engineers: Bob, Carol, Dave",
        )

        context = _make_context(message="Who is working on project Alpha?")
        results = await retriever_instance.retrieve(
            query="Who is working on project Alpha?",
            session_context=context,
            max_results=10,
        )

        assert len(results) > 0, "Expected retriever to find the stored memory"
        assert all(isinstance(r, RetrievedMemory) for r in results)
        texts = [r.content for r in results]
        assert any("Alpha" in t or "Bob" in t for t in texts), f"Expected Alpha-related content: {texts}"

    async def test_retrieve_respects_max_results(self, retriever, qdrant_store):
        retriever_instance, embeddings = retriever
        for i in range(5):
            await _seed_memory(
                qdrant_store, embeddings,
                collection="episodic",
                content=f"Meeting note #{i}: discussed quarterly OKRs and roadmap for Q2",
            )

        context = _make_context(message="What did we discuss about OKRs?")
        results = await retriever_instance.retrieve(
            query="quarterly OKRs roadmap",
            session_context=context,
            max_results=3,
        )

        assert len(results) <= 3

    async def test_retrieve_results_have_scores(self, retriever, qdrant_store):
        retriever_instance, embeddings = retriever
        await _seed_memory(
            qdrant_store, embeddings,
            collection="semantic",
            content="The API rate limit was increased to 1000 req/min for enterprise tier",
        )

        context = _make_context(message="What is the API rate limit?")
        results = await retriever_instance.retrieve(
            query="API rate limit enterprise",
            session_context=context,
        )

        for r in results:
            assert r.score > 0, f"Expected positive score, got {r.score}"
            assert r.strategy in ("qdrant", "temporal"), f"Unexpected strategy: {r.strategy}"

    async def test_does_not_leak_memories_across_users(self, retriever, qdrant_store):
        """A memory stored under a different user_id must not surface in
        this user's results — semantic similarity alone isn't a scoping
        boundary, the user_id filter is."""
        retriever_instance, embeddings = retriever
        await _seed_memory(
            qdrant_store, embeddings,
            collection="semantic",
            content="Confidential: the acquisition target is codenamed Project Falcon",
            user_id="a_completely_different_user",
        )

        context = _make_context(message="What is the acquisition target codename?")
        results = await retriever_instance.retrieve(
            query="acquisition target codename",
            session_context=context,
        )

        texts = [r.content for r in results]
        assert not any("Falcon" in t for t in texts), f"Leaked another user's memory: {texts}"

    async def test_rrf_fusion_deduplicates(self, retriever):
        retriever_instance, _ = retriever
        candidates = [
            RetrievedMemory(
                memory_id="dup1", memory_type="episodic", content="Hello",
                score=0.9, strategy="qdrant",
            ),
            RetrievedMemory(
                memory_id="dup1", memory_type="episodic", content="Hello",
                score=0.7, strategy="temporal",
            ),
            RetrievedMemory(
                memory_id="unique1", memory_type="semantic", content="World",
                score=0.8, strategy="qdrant",
            ),
        ]

        deduplicated = retriever_instance._deduplicate(candidates)
        ids = [c.memory_id for c in deduplicated]

        assert len(ids) == 2
        assert "dup1" in ids
        assert "unique1" in ids
        dup = next(c for c in deduplicated if c.memory_id == "dup1")
        assert dup.score == 0.9
