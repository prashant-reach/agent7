"""Integration test fixtures — real infrastructure connections with auto-skip."""

from __future__ import annotations

import asyncio
import os

import pytest
import pytest_asyncio

# ──────────────────────────────────────────────────────────────
# Markers: skip the whole module if a service is unreachable
# ──────────────────────────────────────────────────────────────

REDIS_URL = os.getenv("AGENT7_REDIS_URL", "redis://localhost:6379/1")  # DB 1 for tests
PG_DSN = os.getenv("AGENT7_DATABASE_URL", "postgresql://agent7:agent7dev@localhost:5433/agent7")
MEM0_API_KEY = os.getenv("AGENT7_MEM0_API_KEY", "")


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


redis_available = pytest.mark.skipif(not _check_redis(), reason="Redis not available")
postgres_available = pytest.mark.skipif(not _check_postgres(), reason="PostgreSQL not available")


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────


@pytest_asyncio.fixture
async def redis_store():
    """Provide a RedisStore connected to test DB, cleaned up after each test."""
    from agent7.stores.redis_store import RedisStore

    store = RedisStore(REDIS_URL)
    yield store
    await store.redis.flushdb()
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
        await conn.execute("DELETE FROM episodic_memories WHERE user_id LIKE 'test_%'")
        await conn.execute("DELETE FROM feedback_records WHERE user_id LIKE 'test_%'")
        await conn.execute("DELETE FROM consolidation_jobs WHERE job_id LIKE 'test_%'")
        await conn.execute("DELETE FROM user_profiles WHERE user_id LIKE 'test_%'")
        await conn.execute("DELETE FROM user_expertise WHERE user_id LIKE 'test_%'")
        await conn.execute("DELETE FROM collaborations WHERE person1 LIKE 'test_%'")
    await store.close()
