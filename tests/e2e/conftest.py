"""E2E test fixtures — real Qdrant/Redis/PostgreSQL, mocked Claude."""

from __future__ import annotations

import asyncio
import os

import pytest
import pytest_asyncio

GEMINI_API_KEY = os.getenv("AGENT7_GEMINI_API_KEY", "")
QDRANT_URL = os.getenv("AGENT7_QDRANT_URL", "http://localhost:6333")
REDIS_URL = os.getenv("AGENT7_REDIS_URL", "redis://localhost:6379/2")  # DB 2 for E2E
PG_DSN = os.getenv("AGENT7_DATABASE_URL", "postgresql://agent7:agent7dev@localhost:5433/agent7")

# Unique test user to avoid collisions
E2E_USER_ID = "e2e_test_user_cleanup"


def _check_redis() -> bool:
    try:
        import redis

        r = redis.from_url(REDIS_URL, socket_connect_timeout=2)
        r.ping()
        r.close()
        return True
    except Exception:
        return False


def _check_postgres() -> bool:
    try:
        import asyncpg

        async def _try():
            conn = await asyncpg.connect(PG_DSN, timeout=3)
            await conn.execute("SELECT 1")
            await conn.close()

        loop = asyncio.new_event_loop()
        loop.run_until_complete(_try())
        loop.close()
        return True
    except Exception:
        return False


def _check_qdrant() -> bool:
    try:
        import httpx

        resp = httpx.get(f"{QDRANT_URL}/collections", timeout=2)
        return resp.status_code == 200
    except Exception:
        return False


redis_available = pytest.mark.skipif(not _check_redis(), reason="Redis not available")
postgres_available = pytest.mark.skipif(not _check_postgres(), reason="PostgreSQL not available")
qdrant_available = pytest.mark.skipif(not _check_qdrant(), reason="Qdrant not available")
gemini_available = pytest.mark.skipif(not GEMINI_API_KEY, reason="Gemini API key not set")

requires_infra = pytest.mark.skipif(
    not (_check_redis() and _check_postgres() and _check_qdrant() and GEMINI_API_KEY),
    reason="Need Redis + PostgreSQL + Qdrant + Gemini API key",
)


@pytest_asyncio.fixture
async def memory_store(qdrant_store, postgres_store):
    """Provide a real QdrantMemoryStore (Qdrant + Gemini embeddings +
    Postgres source index), cleaned up after each test."""
    from agent7.stores.qdrant_memory_store import QdrantMemoryStore
    from agent7.utils.embeddings import EmbeddingService

    embeddings = EmbeddingService(GEMINI_API_KEY)
    store = QdrantMemoryStore(qdrant_store, embeddings, postgres=postgres_store)
    await store.initialize()

    yield store

    # Cleanup: org-scoped points written through the store (user-scoped
    # points are removed by the qdrant_store fixture's own cleanup) and
    # the source-index rows backing upsert_source_memory dedup.
    from agent7.stores.qdrant_store import COLLECTIONS

    for collection in COLLECTIONS:
        try:
            points = await qdrant_store.scroll_all(collection, limit=1000, filters={"scope": "org"})
            await qdrant_store.delete_batch(collection, [p["id"] for p in points])
        except Exception:
            pass
    try:
        async with postgres_store.pool.acquire() as conn:
            await conn.execute("DELETE FROM memory_source_index")
    except Exception:
        pass

    await store.close()


@pytest_asyncio.fixture
async def qdrant_store():
    """Provide a real QdrantStore with collections ensured, cleaned up after
    each test."""
    from agent7.stores.qdrant_store import COLLECTIONS, QdrantStore

    store = QdrantStore(url=QDRANT_URL)
    await store.ensure_collections()

    yield store

    for collection in COLLECTIONS:
        try:
            points = await store.scroll_all(collection, limit=1000, filters={"user_id": E2E_USER_ID})
            await store.delete_batch(collection, [p["id"] for p in points])
        except Exception:
            pass

    await store.close()


@pytest_asyncio.fixture
async def postgres_store():
    """Provide a PostgresStore with schema, cleaned up after each test."""
    from agent7.stores.postgres_store import PostgresStore

    store = PostgresStore(f"postgresql+asyncpg://{PG_DSN.split('://', 1)[1]}")
    await store.connect()
    await store.ensure_schema()
    yield store
    async with store.pool.acquire() as conn:
        await conn.execute("DELETE FROM episodic_memories WHERE user_id LIKE 'e2e_%'")
        await conn.execute("DELETE FROM feedback_records WHERE user_id LIKE 'e2e_%'")
        await conn.execute("DELETE FROM user_profiles WHERE user_id LIKE 'e2e_%'")
        await conn.execute("DELETE FROM user_expertise WHERE user_id LIKE 'e2e_%'")
    await store.close()


@pytest_asyncio.fixture
async def redis_store():
    """Provide a RedisStore connected to E2E test DB, cleaned up after each test."""
    from agent7.stores.redis_store import RedisStore

    store = RedisStore(REDIS_URL)
    yield store
    await store.redis.flushdb()
    await store.close()
