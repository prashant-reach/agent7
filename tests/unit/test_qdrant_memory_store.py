"""Tests for QdrantMemoryStore — the duck-typed Mem0Store replacement used
by every write/search call site across the codebase (handler.py, ingestion,
knowledge extractor, user learning, proactive engine, most consolidation
jobs). Prioritized by mem0's monthly-quota exhaustion (2026-07-06).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.stores.qdrant_memory_store import QdrantMemoryStore

pytestmark = [pytest.mark.asyncio]


def _make_store(embed_result=None):
    qdrant = MagicMock()
    qdrant.upsert = AsyncMock()
    qdrant.search = AsyncMock(return_value=[])
    qdrant.scroll_all = AsyncMock(return_value=[])
    qdrant.delete = AsyncMock()
    embeddings = MagicMock()
    embeddings.embed = AsyncMock(return_value=embed_result or [0.1, 0.2])
    postgres = MagicMock()
    postgres.get_memory_source_index = AsyncMock(return_value=None)
    postgres.upsert_memory_source_index = AsyncMock()
    store = QdrantMemoryStore(qdrant, embeddings, postgres)
    return store, qdrant, embeddings, postgres


class TestIsAvailable:
    def test_always_available(self):
        store, *_ = _make_store()
        assert store.is_available is True


class TestAddUserMemory:
    async def test_upserts_to_semantic_collection_with_user_scope(self):
        store, qdrant, embeddings, _ = _make_store()

        result = await store.add_user_memory("U1", "likes pizza", memory_type="semantic_memory")

        assert "id" in result
        embeddings.embed.assert_awaited_once_with("likes pizza", task_type="RETRIEVAL_DOCUMENT")
        args = qdrant.upsert.await_args.args
        assert args[0] == "semantic"
        payload = args[3]
        assert payload["user_id"] == "U1"
        assert payload["scope"] == "user"
        assert payload["content"] == "likes pizza"

    async def test_episodic_memory_type_maps_to_episodic_collection(self):
        store, qdrant, _, _ = _make_store()

        await store.add_user_memory("U1", "had a meeting", memory_type="episodic_memory")

        assert qdrant.upsert.await_args.args[0] == "episodic"

    async def test_embedding_failure_returns_error_not_raise(self):
        store, qdrant, embeddings, _ = _make_store()
        embeddings.embed = AsyncMock(side_effect=RuntimeError("down"))

        result = await store.add_user_memory("U1", "x", memory_type="semantic_memory")

        assert "error" in result
        qdrant.upsert.assert_not_awaited()


class TestAddSessionMemory:
    async def test_scope_is_session_and_session_id_in_metadata(self):
        store, qdrant, _, _ = _make_store()

        await store.add_session_memory("U1", "sess_1", "hello")

        payload = qdrant.upsert.await_args.args[3]
        assert payload["scope"] == "session"
        assert payload["session_id"] == "sess_1"


class TestAddOrgMemory:
    async def test_no_user_id_scope_is_org(self):
        store, qdrant, _, _ = _make_store()

        await store.add_org_memory("company policy: no free lunches")

        payload = qdrant.upsert.await_args.args[3]
        assert payload["user_id"] is None
        assert payload["scope"] == "org"


class TestAddFact:
    async def test_formats_as_natural_language_semantic_memory(self):
        store, qdrant, _, _ = _make_store()

        await store.add_fact("Bob", "manages", "the API team", user_id="U1", confidence=0.9)

        assert qdrant.upsert.await_args.args[0] == "semantic"
        payload = qdrant.upsert.await_args.args[3]
        assert payload["content"] == "Bob manages the API team"
        assert payload["confidence"] == 0.9


class TestUpsertSourceMemory:
    async def test_new_entry_creates_point_and_source_index(self):
        store, qdrant, _, postgres = _make_store()

        result = await store.upsert_source_memory(
            external_key="gmail:msg123", scope="user", content="email body",
            memory_type="episodic_memory", user_id="U1",
        )

        assert "id" in result
        postgres.upsert_memory_source_index.assert_awaited_once()
        assert postgres.upsert_memory_source_index.await_args.kwargs["external_key"] == "gmail:msg123"

    async def test_unchanged_content_is_skipped(self):
        store, qdrant, _, postgres = _make_store()
        content = "same content"
        content_hash = store._hash_content(content, None)
        postgres.get_memory_source_index = AsyncMock(
            return_value={"memory_id": "existing_id", "content_hash": content_hash}
        )

        result = await store.upsert_source_memory(
            external_key="k1", scope="user", content=content,
            memory_type="episodic_memory", user_id="U1",
        )

        assert result["skipped"] is True
        qdrant.upsert.assert_not_awaited()

    async def test_changed_content_reuses_the_same_point_id(self):
        store, qdrant, _, postgres = _make_store()
        postgres.get_memory_source_index = AsyncMock(
            return_value={"memory_id": "existing_id", "content_hash": "old_hash"}
        )

        result = await store.upsert_source_memory(
            external_key="k1", scope="user", content="new content",
            memory_type="episodic_memory", user_id="U1",
        )

        assert result["id"] == "existing_id"
        assert qdrant.upsert.await_args.args[1] == "existing_id"

    async def test_org_scope_has_no_user_id_in_payload(self):
        store, qdrant, _, postgres = _make_store()

        await store.upsert_source_memory(
            external_key="k1", scope="org", content="org fact",
            memory_type="org_knowledge",
        )

        payload = qdrant.upsert.await_args.args[3]
        assert payload["user_id"] is None
        assert payload["scope"] == "org"

    async def test_no_postgres_falls_back_to_direct_add(self):
        qdrant = MagicMock()
        qdrant.upsert = AsyncMock()
        embeddings = MagicMock()
        embeddings.embed = AsyncMock(return_value=[0.1])
        store = QdrantMemoryStore(qdrant, embeddings, postgres=None)

        result = await store.upsert_source_memory(
            external_key="k1", scope="user", content="x",
            memory_type="semantic_memory", user_id="U1",
        )

        assert "id" in result
        qdrant.upsert.assert_awaited_once()


class TestSearchUserMemory:
    async def test_searches_all_collections_and_org_scope_by_default(self):
        store, qdrant, embeddings, _ = _make_store()

        await store.search_user_memory("U1", "query text")

        embeddings.embed.assert_awaited_once_with("query text", task_type="RETRIEVAL_QUERY")
        collections_searched = {c.args[0] for c in qdrant.search.await_args_list}
        assert collections_searched == {"episodic", "semantic", "procedural"}
        filters_used = [c.kwargs["filters"] for c in qdrant.search.await_args_list]
        assert {"user_id": "U1"} in filters_used
        assert {"scope": "org"} in filters_used

    async def test_include_org_false_skips_org_search(self):
        store, qdrant, _, _ = _make_store()

        await store.search_user_memory("U1", "q", include_org=False)

        filters_used = [c.kwargs["filters"] for c in qdrant.search.await_args_list]
        assert {"scope": "org"} not in filters_used

    async def test_memory_type_narrows_to_one_collection(self):
        store, qdrant, _, _ = _make_store()

        await store.search_user_memory("U1", "q", memory_type="procedural_memory")

        collections_searched = {c.args[0] for c in qdrant.search.await_args_list}
        assert collections_searched == {"procedural"}

    async def test_dedupes_and_respects_limit(self):
        store, qdrant, _, _ = _make_store()
        qdrant.search = AsyncMock(
            return_value=[{"id": "dup", "score": 0.9, "payload": {"content": "x"}}]
        )

        results = await store.search_user_memory("U1", "q", limit=2)

        ids = [r["id"] for r in results]
        assert ids.count("dup") == 1
        assert len(results) <= 2

    async def test_embedding_failure_returns_empty_list(self):
        store, qdrant, embeddings, _ = _make_store()
        embeddings.embed = AsyncMock(side_effect=RuntimeError("down"))

        results = await store.search_user_memory("U1", "q")

        assert results == []
        qdrant.search.assert_not_awaited()


class TestSearchOrgMemory:
    async def test_only_searches_org_scope(self):
        store, qdrant, _, _ = _make_store()

        await store.search_org_memory("q")

        filters_used = [c.kwargs["filters"] for c in qdrant.search.await_args_list]
        assert all(f == {"scope": "org"} for f in filters_used)


class TestGetAll:
    async def test_org_user_id_uses_org_scope_filter(self):
        store, qdrant, _, _ = _make_store()

        await store.get_all("org")

        filters_used = [c.kwargs["filters"] for c in qdrant.scroll_all.await_args_list]
        assert all(f == {"scope": "org"} for f in filters_used)

    async def test_regular_user_id_uses_user_id_filter(self):
        store, qdrant, _, _ = _make_store()

        await store.get_all("U1")

        filters_used = [c.kwargs["filters"] for c in qdrant.scroll_all.await_args_list]
        assert all(f == {"user_id": "U1"} for f in filters_used)

    async def test_second_page_fetches_and_slices_by_page_size(self):
        store, qdrant, _, _ = _make_store()
        points = [{"id": f"p{i}", "payload": {"content": f"memory {i}"}} for i in range(6)]
        qdrant.scroll_all = AsyncMock(return_value=points)

        result = await store.get_all("U1", memory_type="semantic_memory", page=2, page_size=2)

        assert qdrant.scroll_all.await_args.kwargs["limit"] == 4
        assert [r["id"] for r in result] == ["p2", "p3"]


class TestDelete:
    async def test_tries_all_three_collections(self):
        store, qdrant, _, _ = _make_store()

        await store.delete("point_1")

        collections_tried = {c.args[0] for c in qdrant.delete.await_args_list}
        assert collections_tried == {"episodic", "semantic", "procedural"}

    async def test_failure_in_one_collection_does_not_stop_others(self):
        store, qdrant, _, _ = _make_store()
        qdrant.delete = AsyncMock(side_effect=[RuntimeError("nope"), None, None])

        await store.delete("point_1")  # must not raise

        assert qdrant.delete.await_count == 3


class TestGetUserSummary:
    async def test_joins_memory_content(self):
        store, qdrant, _, _ = _make_store()
        qdrant.scroll_all = AsyncMock(
            return_value=[
                {"id": "p1", "payload": {"content": "likes pizza"}},
                {"id": "p2", "payload": {"content": "works on backend"}},
            ]
        )

        summary = await store.get_user_summary("U1")

        assert "likes pizza" in summary
        assert "works on backend" in summary

    async def test_no_memories_returns_none(self):
        store, qdrant, _, _ = _make_store()
        qdrant.scroll_all = AsyncMock(return_value=[])

        summary = await store.get_user_summary("U1")

        assert summary is None


class TestDrainWriteQueue:
    async def test_is_a_noop(self):
        store, *_ = _make_store()

        result = await store.drain_write_queue()

        assert result == {"processed": 0, "failed": 0, "queued": 0}
