"""Tests for QdrantStore — the vector-search backend replacing mem0's
semantic search (Phase 3 of the mem0-removal plan). Previously dead code
with zero test coverage despite being production-bound; also adds the
batch upsert/delete operations the original interface was missing (the
one-point-at-a-time delete pattern in decay_sweep.py doesn't scale to
team-wide usage).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.stores.qdrant_store import COLLECTIONS, QdrantStore

pytestmark = [pytest.mark.asyncio]


@pytest.fixture
def store():
    with patch("agent7.stores.qdrant_store.AsyncQdrantClient") as mock_client_cls:
        instance = QdrantStore(url="http://localhost:6333")
        instance.client = AsyncMock()
        yield instance


class TestEnsureCollections:
    async def test_creates_missing_collections(self, store):
        existing = MagicMock()
        existing.collections = [MagicMock(name="episodic")]
        # give the mock a real .name attribute (MagicMock(name=...) doesn't set .name)
        existing.collections[0].name = COLLECTIONS["episodic"]
        store.client.get_collections = AsyncMock(return_value=existing)
        store.client.create_collection = AsyncMock()

        await store.ensure_collections()

        created_names = {
            call.kwargs["collection_name"] for call in store.client.create_collection.await_args_list
        }
        assert created_names == {COLLECTIONS["semantic"], COLLECTIONS["procedural"]}

    async def test_creates_nothing_when_all_collections_already_exist(self, store):
        existing = MagicMock()
        existing.collections = [MagicMock() for _ in COLLECTIONS]
        for mock, name in zip(existing.collections, COLLECTIONS.values(), strict=True):
            mock.name = name
        store.client.get_collections = AsyncMock(return_value=existing)
        store.client.create_collection = AsyncMock()

        await store.ensure_collections()

        store.client.create_collection.assert_not_awaited()


class TestUpsert:
    async def test_upsert_single_point_calls_client_once(self, store):
        store.client.upsert = AsyncMock()

        await store.upsert("episodic", "point_1", [0.1, 0.2], {"user_id": "U1"})

        store.client.upsert.assert_awaited_once()
        call_kwargs = store.client.upsert.await_args.kwargs
        assert call_kwargs["collection_name"] == COLLECTIONS["episodic"]
        assert len(call_kwargs["points"]) == 1
        assert call_kwargs["points"][0].id == "point_1"

    async def test_upsert_batch_sends_all_points_in_one_call(self, store):
        store.client.upsert = AsyncMock()
        points = [
            {"id": "p1", "vector": [0.1], "payload": {"a": 1}},
            {"id": "p2", "vector": [0.2], "payload": {"a": 2}},
        ]

        await store.upsert_batch("semantic", points)

        store.client.upsert.assert_awaited_once()
        sent_points = store.client.upsert.await_args.kwargs["points"]
        assert [p.id for p in sent_points] == ["p1", "p2"]

    async def test_upsert_batch_empty_list_does_not_call_client(self, store):
        store.client.upsert = AsyncMock()

        await store.upsert_batch("episodic", [])

        store.client.upsert.assert_not_awaited()


class TestSearch:
    async def test_search_returns_formatted_results(self, store):
        point = MagicMock(id="p1", score=0.87, payload={"text": "hello"})
        store.client.query_points = AsyncMock(return_value=MagicMock(points=[point]))

        results = await store.search("episodic", [0.1, 0.2], limit=5)

        assert results == [{"id": "p1", "score": 0.87, "payload": {"text": "hello"}}]
        call_kwargs = store.client.query_points.await_args.kwargs
        assert call_kwargs["collection_name"] == COLLECTIONS["episodic"]
        assert call_kwargs["limit"] == 5

    async def test_search_with_filters_builds_query_filter(self, store):
        store.client.query_points = AsyncMock(return_value=MagicMock(points=[]))

        await store.search("episodic", [0.1], filters={"user_id": "U1"})

        call_kwargs = store.client.query_points.await_args.kwargs
        assert call_kwargs["query_filter"] is not None

    async def test_search_missing_payload_defaults_to_empty_dict(self, store):
        point = MagicMock(id="p1", score=0.5, payload=None)
        store.client.query_points = AsyncMock(return_value=MagicMock(points=[point]))

        results = await store.search("episodic", [0.1])

        assert results[0]["payload"] == {}


class TestDelete:
    async def test_delete_single_point(self, store):
        store.client.delete = AsyncMock()

        await store.delete("procedural", "point_1")

        store.client.delete.assert_awaited_once_with(
            collection_name=COLLECTIONS["procedural"], points_selector=["point_1"],
        )

    async def test_delete_batch_sends_all_ids_in_one_call(self, store):
        store.client.delete = AsyncMock()

        await store.delete_batch("episodic", ["p1", "p2", "p3"])

        store.client.delete.assert_awaited_once_with(
            collection_name=COLLECTIONS["episodic"], points_selector=["p1", "p2", "p3"],
        )

    async def test_delete_batch_empty_list_does_not_call_client(self, store):
        store.client.delete = AsyncMock()

        await store.delete_batch("episodic", [])

        store.client.delete.assert_not_awaited()


class TestGetPoint:
    async def test_returns_formatted_point_when_found(self, store):
        point = MagicMock(id="p1", payload={"text": "hi"})
        store.client.retrieve = AsyncMock(return_value=[point])

        result = await store.get_point("episodic", "p1")

        assert result == {"id": "p1", "payload": {"text": "hi"}}

    async def test_returns_none_when_not_found(self, store):
        store.client.retrieve = AsyncMock(return_value=[])

        result = await store.get_point("episodic", "missing")

        assert result is None


class TestScrollAll:
    async def test_returns_formatted_points(self, store):
        p1 = MagicMock(id="p1", payload={"a": 1})
        p2 = MagicMock(id="p2", payload={"a": 2})
        store.client.scroll = AsyncMock(return_value=([p1, p2], None))

        results = await store.scroll_all("episodic", limit=50)

        assert results == [{"id": "p1", "payload": {"a": 1}}, {"id": "p2", "payload": {"a": 2}}]


class TestBuildFilter:
    def test_match_value_condition(self, store):
        f = store._build_filter({"user_id": "U1"})

        assert f.must[0].key == "user_id"
        assert f.must[0].match.value == "U1"

    def test_range_condition(self, store):
        f = store._build_filter({"timestamp": {"gte": 100, "lte": 200}})

        assert f.must[0].key == "timestamp"
        assert f.must[0].range.gte == 100
        assert f.must[0].range.lte == 200


class TestClose:
    async def test_close_calls_client_close(self, store):
        store.client.close = AsyncMock()

        await store.close()

        store.client.close.assert_awaited_once()
