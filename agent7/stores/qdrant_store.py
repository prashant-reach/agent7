"""Qdrant store — vector search for episodic (L2), semantic (L3), procedural (L4) memory."""

from __future__ import annotations

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    Range,
    VectorParams,
)

COLLECTIONS = {
    "episodic": "agent7_episodic",
    "semantic": "agent7_semantic",
    "procedural": "agent7_procedural",
}

VECTOR_SIZE = 1536  # text-embedding-3-small


class QdrantStore:
    """Manages all Qdrant vector collections for Agent 7's memory layers."""

    def __init__(self, url: str, api_key: str | None = None):
        self.client = AsyncQdrantClient(url=url, api_key=api_key)

    async def close(self):
        await self.client.close()

    async def ensure_collections(self) -> None:
        """Create collections if they don't exist."""
        existing = {c.name for c in (await self.client.get_collections()).collections}

        for collection_name in COLLECTIONS.values():
            if collection_name not in existing:
                await self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
                )

    # --- Generic operations ---

    async def upsert(
        self,
        collection: str,
        point_id: str,
        vector: list[float],
        payload: dict,
    ) -> None:
        """Upsert a single vector point."""
        await self.upsert_batch(collection, [{"id": point_id, "vector": vector, "payload": payload}])

    async def upsert_batch(self, collection: str, points: list[dict]) -> None:
        """Upsert multiple vector points in one round trip.

        Each point is a dict with id/vector/payload keys, same shape as
        upsert()'s individual arguments — used by bulk operations (e.g.
        migrating existing memories) where one-at-a-time calls would mean
        an unnecessary round trip per point.
        """
        if not points:
            return
        await self.client.upsert(
            collection_name=COLLECTIONS[collection],
            points=[
                PointStruct(id=p["id"], vector=p["vector"], payload=p["payload"])
                for p in points
            ],
        )

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        limit: int = 10,
        score_threshold: float = 0.3,
        filters: dict | None = None,
    ) -> list[dict]:
        """Search for similar vectors with optional filtering."""
        query_filter = self._build_filter(filters) if filters else None

        response = await self.client.query_points(
            collection_name=COLLECTIONS[collection],
            query=query_vector,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=query_filter,
            with_payload=True,
        )

        return [
            {
                "id": str(r.id),
                "score": r.score,
                "payload": r.payload or {},
            }
            for r in response.points
        ]

    async def delete(self, collection: str, point_id: str) -> None:
        """Delete a single point."""
        await self.delete_batch(collection, [point_id])

    async def delete_batch(self, collection: str, point_ids: list[str]) -> None:
        """Delete multiple points in one round trip — e.g. decay_sweep's
        cleanup pass, which previously deleted one point at a time."""
        if not point_ids:
            return
        await self.client.delete(
            collection_name=COLLECTIONS[collection],
            points_selector=point_ids,
        )

    async def get_point(self, collection: str, point_id: str) -> dict | None:
        """Get a single point by ID."""
        results = await self.client.retrieve(
            collection_name=COLLECTIONS[collection],
            ids=[point_id],
            with_payload=True,
        )
        if results:
            r = results[0]
            return {"id": str(r.id), "payload": r.payload or {}}
        return None

    async def scroll_all(
        self,
        collection: str,
        limit: int = 100,
        filters: dict | None = None,
    ) -> list[dict]:
        """Scroll through all points in a collection (for consolidation jobs)."""
        query_filter = self._build_filter(filters) if filters else None

        points, _offset = await self.client.scroll(
            collection_name=COLLECTIONS[collection],
            limit=limit,
            scroll_filter=query_filter,
            with_payload=True,
            with_vectors=False,
        )

        return [
            {"id": str(p.id), "payload": p.payload or {}}
            for p in points
        ]

    def _build_filter(self, filters: dict) -> Filter:
        """Build a Qdrant filter from a simple dict."""
        conditions = []
        for key, value in filters.items():
            if isinstance(value, dict) and "gte" in value:
                conditions.append(
                    FieldCondition(key=key, range=Range(gte=value.get("gte"), lte=value.get("lte")))
                )
            else:
                conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
        return Filter(must=conditions)
