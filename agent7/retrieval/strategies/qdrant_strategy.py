"""Qdrant retrieval strategy — replaces Mem0Strategy's semantic search.

Prioritized ahead of schedule: mem0's hosted platform hit a hard monthly
quota (fully exhausted, resets 2026-08-01) — every mem0 call now 429s, so
there was no way to keep testing agent7 until a working replacement was in
place. Per the accepted-regression path (an architect review found mem0's
two-pass search + BM25 keyword matching + entity-specific re-ranking has no
equivalent here): this does a single cosine-similarity pass across the
episodic/semantic/procedural collections, both the user's own memories and
org-wide ones, merged. No BM25/entity-reranking — a known, deliberate gap
versus the old behavior, not an oversight.

Also starts from an empty index: mem0's existing memories aren't migrated
(mem0's own quota exhaustion makes reading them back out to migrate
impossible until August anyway) — this is a fresh start, not a backfill.
"""

from __future__ import annotations

import asyncio

from agent7.models.retrieval import RetrievedMemory
from agent7.models.working import WorkingMemoryState
from agent7.retrieval.strategies.base import RetrievalStrategy
from agent7.stores.qdrant_memory_store import _NOT_RECALLED_TYPES, _is_expired
from agent7.stores.qdrant_store import QdrantStore
from agent7.utils.embeddings import EmbeddingService

# Collections searched per query — mirrors QdrantStore.COLLECTIONS, minus
# "meta" (meta_memory_entries has no vector collection; it was a secondary
# mem0 signal, not primary retrieval volume — a known gap, not migrated here).
_SEARCHED_COLLECTIONS = ("episodic", "semantic", "procedural")

_PER_COLLECTION_LIMIT = 8
_SCORE_THRESHOLD = 0.3


class QdrantStrategy(RetrievalStrategy):
    """Searches episodic/semantic/procedural collections via cosine similarity,
    for both the user's own memories and org-wide ones."""

    name = "qdrant"

    def __init__(self, qdrant_store: QdrantStore, embeddings: EmbeddingService):
        self.qdrant = qdrant_store
        self.embeddings = embeddings

    async def retrieve(
        self,
        query_embedding: list[float],
        context: WorkingMemoryState,
    ) -> list[RetrievedMemory]:
        query_text = context.current_message or ""
        if not query_text:
            return []

        vector = query_embedding or await self._safe_embed(query_text)
        if not vector:
            return []

        searches = [
            (collection, self.qdrant.search(
                collection,
                vector,
                limit=_PER_COLLECTION_LIMIT,
                score_threshold=_SCORE_THRESHOLD,
                filters=filters,
            ))
            for collection in _SEARCHED_COLLECTIONS
            for filters in ({"user_id": context.user_id}, {"scope": "org"})
        ]
        hit_lists = await asyncio.gather(*(coro for _, coro in searches))

        results: list[RetrievedMemory] = []
        seen_ids: set[str] = set()

        for (collection, _), hits in zip(searches, hit_lists):
            for hit in hits:
                mid = hit["id"]
                if mid in seen_ids:
                    continue
                seen_ids.add(mid)
                payload = hit.get("payload") or {}
                # Bookkeeping ("[Knowledge gap] …") and expired notes are not
                # context — the model reads them back as facts otherwise.
                if payload.get("memory_type") in _NOT_RECALLED_TYPES or _is_expired(payload):
                    continue
                results.append(
                    RetrievedMemory(
                        memory_id=mid,
                        memory_type=payload.get("memory_type", collection),
                        content=payload.get("content", ""),
                        score=hit["score"],
                        strategy=self.name,
                        metadata=payload,
                    )
                )

        return results

    async def _safe_embed(self, text: str) -> list[float]:
        try:
            return await self.embeddings.embed(text, task_type="RETRIEVAL_QUERY")
        except Exception:
            return []
