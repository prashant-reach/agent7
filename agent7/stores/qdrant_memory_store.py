"""Qdrant-backed drop-in replacement for Mem0Store's write/search interface.

Duck-typed to match the subset of Mem0Store's public methods actually called
across the codebase (handler.py, the ingestion pipeline, knowledge
extractor, user learning, proactive engine, and most consolidation jobs) —
every call site references this purely by method name/signature, never by
importing the Mem0Store class, so swapping the constructed object at the
single main.py wiring point is enough; none of those call sites need to
change (verified: no `Mem0Store` type hints anywhere, all untyped
`memory_store=None` params — renamed from `mem0_store=` after the swap).

Deliberately simpler than mem0, per the accepted-regression plan (prioritized
ahead of schedule by mem0's monthly-quota exhaustion, 2026-07-06): no
server-side LLM inference/fact-extraction (infer=True is accepted but
ignored — content is stored close to verbatim, mem0 previously ran its own
extraction pass over it), no rate-limit circuit breaker or write queue
(self-hosted Qdrant has no external quota to hit — drain_write_queue is a
no-op), no generated user summaries (get_user_summary joins recent memory
content directly rather than an LLM-written synthesis).

Reuses Postgres's memory_source_index table (formerly mem0_source_index) for
upsert_source_memory's dedup logic — schema-agnostic (external_key ->
memory_id + content_hash), it worked identically when "memory_id" was a
mem0 ID and now that it is a Qdrant point ID.

Not part of this adapter: DecaySweepJob already has its own native Qdrant
sweep path (`agent7/consolidation/jobs/decay_sweep.py`, using Postgres
episode IDs as point IDs directly) — wire `qdrant=` into it directly in
main.py rather than this adapter, or its `if self.memory.is_available` branch
would shadow that already-correct path with a no-op.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from agent7.stores.postgres_store import PostgresStore
from agent7.stores.qdrant_store import QdrantStore
from agent7.utils.embeddings import EmbeddingService

logger = logging.getLogger(__name__)

_MEMORY_TYPE_TO_COLLECTION = {
    "episodic_memory": "episodic",
    "conversation_context": "episodic",
    "semantic_memory": "semantic",
    "user_context": "semantic",
    "knowledge_gaps": "semantic",
    "org_knowledge": "semantic",
    "procedural_memory": "procedural",
}

_ALL_COLLECTIONS = ("episodic", "semantic", "procedural")

# Written for bookkeeping, never meant to be recalled as if they were facts
# ("[Knowledge gap] …" notes read back as "I don't have X saved").
_NOT_RECALLED_TYPES = {"knowledge_gaps"}

# Stable ids for facts: re-asserting the same subject+predicate overwrites
# the old value instead of piling up contradictory duplicates.
_FACT_NS = uuid.UUID("6b7a2c4e-3f1d-4c8a-9e2b-1d0f5a7c9e31")


def _fact_point_id(user_id: str, subject: str, predicate: str) -> str:
    key = f"{user_id}|{subject.strip().lower()}|{predicate.strip().lower()}"
    return str(uuid.uuid5(_FACT_NS, key))


def _is_expired(payload: dict, now: datetime | None = None) -> bool:
    exp = payload.get("expires_at")
    if not exp:
        return False
    try:
        return datetime.fromisoformat(str(exp)) <= (now or datetime.now(UTC))
    except (TypeError, ValueError):
        return False


def _collection_for(memory_type: str | None) -> str:
    return _MEMORY_TYPE_TO_COLLECTION.get(memory_type or "", "semantic")


class QdrantMemoryStore:
    """Qdrant-backed memory store — see module docstring for the accepted
    behavioral differences from Mem0Store."""

    def __init__(
        self,
        qdrant: QdrantStore,
        embeddings: EmbeddingService,
        postgres: PostgresStore | None = None,
    ):
        self.qdrant = qdrant
        self.embeddings = embeddings
        self.postgres = postgres

    @property
    def is_available(self) -> bool:
        return True

    async def initialize(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def _embed(self, content: str, *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float] | None:
        try:
            return await self.embeddings.embed(content, task_type=task_type)
        except Exception:
            logger.warning("Embedding failed, memory operation skipped", exc_info=True)
            return None

    async def _upsert(
        self,
        content: str,
        *,
        memory_type: str,
        user_id: str | None,
        scope: str,
        metadata: dict[str, Any] | None = None,
        point_id: str | None = None,
        expiration_days: int | None = None,
    ) -> dict:
        from agent7.utils.identity_guard import is_identity_override

        # Names come from Slack profiles — refuse memories that redefine
        # what someone is called, on EVERY write path (tool, extraction,
        # ingestion re-runs). See utils/identity_guard.py.
        if is_identity_override(content):
            logger.info("Refusing identity-override memory: %r", content[:100])
            return {"error": "identity_override_blocked"}
        vector = await self._embed(content)
        if vector is None:
            return {"error": "embedding failed"}
        collection = _collection_for(memory_type)
        pid = point_id or str(uuid.uuid4())
        now = datetime.now(UTC)
        payload = {
            "user_id": user_id,
            "scope": scope,
            "content": content,
            "memory_type": memory_type,
            "created_at": now.isoformat(),
            **(metadata or {}),
        }
        if expiration_days:
            payload["expires_at"] = (now + timedelta(days=int(expiration_days))).isoformat()
        try:
            await self.qdrant.upsert(collection, pid, vector, payload)
        except Exception:
            logger.warning("memory write failed (%s/%s)", collection, memory_type, exc_info=True)
            return {"error": "write failed"}
        return {"id": pid, "results": [{"id": pid}]}

    async def add_user_memory(
        self,
        user_id: str,
        content: str,
        *,
        memory_type: str,
        metadata: dict[str, Any] | None = None,
        expiration_days: int | None = None,
        point_id: str | None = None,
        **_ignored: Any,
    ) -> dict:
        return await self._upsert(
            content, memory_type=memory_type, user_id=user_id, scope="user", metadata=metadata,
            expiration_days=expiration_days, point_id=point_id,
        )

    async def add_session_memory(
        self,
        user_id: str,
        session_id: str,
        content: str,
        *,
        memory_type: str = "conversation_context",
        metadata: dict[str, Any] | None = None,
        expiration_days: int | None = None,
        **_ignored: Any,
    ) -> dict:
        merged_metadata = {**(metadata or {}), "session_id": session_id}
        return await self._upsert(
            content, memory_type=memory_type, user_id=user_id, scope="session", metadata=merged_metadata,
            expiration_days=expiration_days,
        )

    async def add_org_memory(
        self,
        content: str,
        *,
        memory_type: str = "org_knowledge",
        metadata: dict[str, Any] | None = None,
        **_ignored: Any,
    ) -> dict:
        return await self._upsert(
            content, memory_type=memory_type, user_id=None, scope="org", metadata=metadata,
        )

    async def add_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        user_id: str,
        confidence: float = 0.5,
        category: str = "general",
        **_ignored: Any,
    ) -> dict:
        content = f"{subject} {predicate} {obj}"
        return await self.add_user_memory(
            user_id=user_id,
            content=content,
            memory_type="semantic_memory",
            metadata={
                "subject": subject, "predicate": predicate, "object": obj,
                "confidence": confidence, "category": category,
            },
            point_id=_fact_point_id(user_id, subject, predicate),
        )

    async def upsert_source_memory(
        self,
        *,
        external_key: str,
        scope: str,
        content: str,
        memory_type: str,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        **_ignored: Any,
    ) -> dict:
        if not self.postgres:
            if scope == "org":
                return await self.add_org_memory(content=content, memory_type=memory_type, metadata=metadata)
            if user_id:
                return await self.add_user_memory(
                    user_id=user_id, content=content, memory_type=memory_type, metadata=metadata,
                )
            return {"error": "user_id required for non-org source memory"}

        content_hash = self._hash_content(content, metadata)
        existing = await self.postgres.get_memory_source_index(external_key)
        if existing and existing.get("content_hash") == content_hash:
            return {"status": "unchanged", "memory_id": existing.get("memory_id", ""), "skipped": True}

        point_id = existing.get("memory_id") if existing else None
        merged_metadata = {**(metadata or {}), "session_id": session_id} if session_id else dict(metadata or {})
        effective_user_id = None if scope == "org" else user_id

        result = await self._upsert(
            content,
            memory_type=memory_type,
            user_id=effective_user_id,
            scope=scope,
            metadata=merged_metadata,
            point_id=point_id,
        )
        if "error" in result:
            return result

        await self.postgres.upsert_memory_source_index(
            external_key=external_key,
            memory_id=result["id"],
            scope=scope,
            user_id=user_id,
            run_id=session_id,
            memory_type=memory_type,
            content_hash=content_hash,
            metadata=merged_metadata,
        )
        return result

    @staticmethod
    def _hash_content(content: str, metadata: dict[str, Any] | None = None) -> str:
        payload = json.dumps({"content": content, "metadata": metadata or {}}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    async def search_user_memory(
        self,
        user_id: str,
        query: str,
        *,
        memory_type: str | None = None,
        limit: int = 10,
        include_org: bool = True,
        threshold: float | None = None,
        **_ignored: Any,
    ) -> list[dict]:
        vector = await self._embed(query, task_type="RETRIEVAL_QUERY")
        if vector is None:
            return []
        collections = [_collection_for(memory_type)] if memory_type else list(_ALL_COLLECTIONS)
        filter_sets = [{"user_id": user_id}]
        if include_org:
            filter_sets.append({"scope": "org"})
        return await self._search(
            vector, collections, filter_sets, limit, threshold=threshold, memory_type=memory_type
        )

    async def search_org_memory(
        self,
        query: str,
        *,
        memory_type: str | None = None,
        limit: int = 10,
        threshold: float | None = None,
        **_ignored: Any,
    ) -> list[dict]:
        vector = await self._embed(query, task_type="RETRIEVAL_QUERY")
        if vector is None:
            return []
        collections = [_collection_for(memory_type)] if memory_type else list(_ALL_COLLECTIONS)
        return await self._search(
            vector,
            collections,
            [{"scope": "org"}],
            limit,
            threshold=threshold,
            memory_type=memory_type,
        )

    async def _search(
        self,
        vector: list[float],
        collections: list[str],
        filter_sets: list[dict],
        limit: int,
        *,
        threshold: float | None = None,
        memory_type: str | None = None,
    ) -> list[dict]:
        seen_ids: set[str] = set()
        results: list[dict] = []
        kwargs: dict[str, Any] = {}
        if threshold is not None:
            kwargs["score_threshold"] = threshold
        for collection in collections:
            for filters in filter_sets:
                hits = await self.qdrant.search(
                    collection, vector, limit=limit, filters=filters, **kwargs
                )
                for hit in self._format_hits(hits):
                    if hit["id"] in seen_ids:
                        continue
                    payload = hit.get("metadata") or {}
                    # Bookkeeping notes and expired memories never come back as
                    # context unless that type was asked for explicitly.
                    if memory_type is None and payload.get("memory_type") in _NOT_RECALLED_TYPES:
                        continue
                    if _is_expired(payload):
                        continue
                    seen_ids.add(hit["id"])
                    results.append(hit)
        results.sort(key=lambda h: h.get("score", 0), reverse=True)
        return results[:limit]

    async def get_all(
        self, user_id: str, memory_type: str | None = None, page: int = 1, page_size: int = 100,
    ) -> list[dict]:
        collections = [_collection_for(memory_type)] if memory_type else list(_ALL_COLLECTIONS)
        filters = {"scope": "org"} if user_id == "org" else {"user_id": user_id}
        fetch_limit = page * page_size
        results: list[dict] = []
        for collection in collections:
            points = await self.qdrant.scroll_all(collection, limit=fetch_limit, filters=filters)
            results.extend(self._format_hits(points))
        start = (page - 1) * page_size
        return results[start : start + page_size]

    async def delete(self, memory_id: str) -> dict:
        for collection in _ALL_COLLECTIONS:
            try:
                await self.qdrant.delete(collection, memory_id)
            except Exception:
                pass
        return {"deleted": memory_id}

    async def find_memories(
        self,
        query: str,
        *,
        user_id: str | None = None,
        include_org: bool = True,
        limit: int = 8,
    ) -> dict:
        """Explicit lookup for the agent-facing memory-management tools.

        Unlike search_user_memory — which returns [] both when nothing
        matches AND when the embedding backend is down — this distinguishes
        the two, so the agent can say "memory is degraded" instead of
        falsely claiming "no memories found"."""
        vector = await self._embed(query, task_type="RETRIEVAL_QUERY")
        if vector is None:
            return {"status": "embedding_unavailable", "results": []}
        filter_sets: list[dict] = []
        if user_id:
            filter_sets.append({"user_id": user_id})
            if include_org:
                filter_sets.append({"scope": "org"})
        else:
            filter_sets.append({"scope": "org"})
        results = await self._search(vector, list(_ALL_COLLECTIONS), filter_sets, limit)
        return {"status": "ok", "results": results}

    async def purge_matching(self, predicate) -> list[str]:
        """Delete every stored memory whose content matches `predicate`.
        Used at boot to purge identity-override pranks that were saved
        before the write-path guard existed. Returns the deleted contents
        (truncated) for logging."""
        removed: list[str] = []
        for collection in _ALL_COLLECTIONS:
            try:
                points = await self.qdrant.scroll_all(collection, limit=5000)
            except Exception:
                logger.debug("purge_matching: scroll failed for %s", collection)
                continue
            for point in points:
                content = str((point.get("payload") or {}).get("content", ""))
                if content and predicate(content):
                    try:
                        await self.qdrant.delete(collection, point["id"])
                        removed.append(content[:100])
                    except Exception:
                        logger.debug("purge_matching: delete failed for %s", point.get("id"))
        return removed

    async def get_memory(self, memory_id: str) -> dict | None:
        """Fetch one memory by point id from whichever collection holds it —
        lets the forget tool verify a memory exists and whose it is before
        deleting."""
        for collection in _ALL_COLLECTIONS:
            try:
                point = await self.qdrant.get_point(collection, memory_id)
            except Exception:
                point = None
            if point:
                return point
        return None

    async def get_user_summary(self, user_id: str) -> str | None:
        """Newest durable facts about the person — not scroll order, not
        expired notes, not knowledge gaps, not raw conversation recaps."""
        memories = await self.get_all(user_id, memory_type="semantic_memory", page_size=200)
        keep = [
            m for m in memories
            if m.get("memory")
            and (m.get("metadata") or {}).get("memory_type") not in _NOT_RECALLED_TYPES
            and not _is_expired(m.get("metadata") or {})
        ]
        keep.sort(key=lambda m: str((m.get("metadata") or {}).get("created_at", "")), reverse=True)
        lines = [m["memory"].strip() for m in keep[:12]]
        return "\n".join(lines) if lines else None

    async def drain_write_queue(self, limit: int = 10) -> dict:
        # No write queue — self-hosted Qdrant has no external quota to hit;
        # writes either succeed inline or fail outright (embedding/network
        # errors), there's nothing deferred to drain.
        return {"processed": 0, "failed": 0, "queued": 0}

    @staticmethod
    def _format_hits(hits: list[dict]) -> list[dict]:
        return [
            {
                "id": h["id"],
                "memory": h.get("payload", {}).get("content", ""),
                "score": h.get("score", 1.0),
                "metadata": h.get("payload", {}),
                "categories": [],
            }
            for h in hits
        ]
