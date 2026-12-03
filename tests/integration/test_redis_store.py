"""Integration tests for RedisStore — real Redis connection."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from agent7.models.sensory import ChannelType, SensoryFrame
from agent7.models.working import WorkingMemoryState

from .conftest import redis_available

pytestmark = [pytest.mark.asyncio, redis_available]


class TestSensoryBuffer:
    async def test_store_and_retrieve_sensory_frame(self, redis_store):
        frame = SensoryFrame(
            request_id="test_req_001",
            session_id="test_sess_001",
            user_id="test_user",
            channel=ChannelType.SLACK,
            raw_message="Hello Agent 7!",
        )
        await redis_store.store_sensory_frame(frame)
        retrieved = await redis_store.get_sensory_frame("test_req_001")

        assert retrieved is not None
        assert retrieved.raw_message == "Hello Agent 7!"
        assert retrieved.channel == ChannelType.SLACK

    async def test_sensory_frame_expires(self, redis_store):
        frame = SensoryFrame(
            request_id="test_expire_001",
            session_id="test_sess",
            user_id="test_user",
            channel=ChannelType.SLACK,
            raw_message="temp",
        )
        await redis_store.store_sensory_frame(frame)

        ttl = await redis_store.redis.ttl("agent7:sensory:test_expire_001")
        assert 0 < ttl <= 300

    async def test_missing_frame_returns_none(self, redis_store):
        result = await redis_store.get_sensory_frame("nonexistent")
        assert result is None


class TestWorkingMemory:
    async def test_save_and_load_working_memory(self, redis_store):
        state = WorkingMemoryState(session_id="test_sess_wm", user_id="test_user")
        state.turn_count = 3
        state.active_topics = ["budget", "Q3"]

        await redis_store.save_working_memory(state)
        loaded = await redis_store.get_working_memory("test_sess_wm")

        assert loaded is not None
        assert loaded.turn_count == 3
        assert "budget" in loaded.active_topics

    async def test_working_memory_sliding_ttl(self, redis_store):
        state = WorkingMemoryState(session_id="test_sess_ttl", user_id="test_user")
        await redis_store.save_working_memory(state)

        # First access refreshes TTL
        await redis_store.get_working_memory("test_sess_ttl")
        ttl = await redis_store.redis.ttl("agent7:working:test_sess_ttl")
        assert ttl > 7000  # Close to 7200

    async def test_delete_working_memory(self, redis_store):
        state = WorkingMemoryState(session_id="test_sess_del", user_id="test_user")
        await redis_store.save_working_memory(state)
        await redis_store.delete_working_memory("test_sess_del")
        assert await redis_store.get_working_memory("test_sess_del") is None


class TestRateLimiting:
    async def test_rate_limit_allows_under_limit(self, redis_store):
        assert not await redis_store.is_rate_limited("test_rate_user", limit=5)

    async def test_rate_limit_triggers_over_limit(self, redis_store):
        for _ in range(6):
            await redis_store.is_rate_limited("test_rate_block", limit=5)
        assert await redis_store.is_rate_limited("test_rate_block", limit=5)


class TestDistributedLock:
    async def test_acquire_and_release_lock(self, redis_store):
        assert await redis_store.acquire_lock("test_lock", "token_1")
        assert not await redis_store.acquire_lock("test_lock", "token_2")  # Already held
        assert await redis_store.release_lock("test_lock", "token_1")

    async def test_wrong_token_cannot_release(self, redis_store):
        await redis_store.acquire_lock("test_lock2", "token_a")
        assert not await redis_store.release_lock("test_lock2", "wrong_token")


class TestDeduplication:
    async def test_first_message_not_duplicate(self, redis_store):
        assert not await redis_store.is_duplicate("test_hash_001")

    async def test_second_identical_message_is_duplicate(self, redis_store):
        await redis_store.is_duplicate("test_hash_002")
        assert await redis_store.is_duplicate("test_hash_002")


class TestPredictionCache:
    async def test_cache_and_retrieve_predictions(self, redis_store):
        predictions = [{"pattern": "standup", "confidence": 0.9}]
        await redis_store.cache_predictions("test_pred_user", predictions)
        cached = await redis_store.get_cached_predictions("test_pred_user")
        assert cached is not None
        assert cached[0]["pattern"] == "standup"

    async def test_empty_prediction_cache(self, redis_store):
        assert await redis_store.get_cached_predictions("no_user") is None


class TestSessionTracking:
    async def test_expired_session_uses_inactivity_threshold(self, redis_store):
        session_id = "test_expired_session"
        user_id = "test_session_user"

        await redis_store.save_working_memory(
            WorkingMemoryState(session_id=session_id, user_id=user_id)
        )
        await redis_store.track_session_activity(session_id, user_id)

        stale_payload = {
            "session_id": session_id,
            "user_id": user_id,
            "last_activity": (
                datetime.now(UTC) - timedelta(minutes=11)
            ).isoformat(),
        }
        await redis_store.redis.set(
            f"agent7:session:active:{session_id}",
            json.dumps(stale_payload),
            ex=redis_store.WORKING_TTL,
        )

        expired = await redis_store.get_expired_sessions(inactivity_seconds=600)

        assert {"session_id": session_id, "user_id": user_id} in expired

    async def test_recent_session_is_not_expired(self, redis_store):
        session_id = "test_recent_session"
        user_id = "test_recent_user"

        await redis_store.save_working_memory(
            WorkingMemoryState(session_id=session_id, user_id=user_id)
        )
        await redis_store.track_session_activity(session_id, user_id)

        expired = await redis_store.get_expired_sessions(inactivity_seconds=600)

        assert {"session_id": session_id, "user_id": user_id} not in expired


class TestProactiveBudgeting:
    async def test_proactive_family_budget_blocks_repeat_sends(self, redis_store):
        user_id = "test_proactive_budget_user"

        assert await redis_store.can_send_proactive_message(
            user_id,
            daily_limit=2,
            family="follow_up",
            family_cooldown_seconds=3600,
        )

        await redis_store.record_proactive_message_sent(
            user_id,
            family="follow_up",
            family_cooldown_seconds=3600,
        )

        assert not await redis_store.can_send_proactive_message(
            user_id,
            daily_limit=2,
            family="follow_up",
            family_cooldown_seconds=3600,
        )

    async def test_proactive_daily_limit_blocks_after_limit(self, redis_store):
        user_id = "test_proactive_daily_limit_user"

        await redis_store.record_proactive_message_sent(user_id)
        await redis_store.record_proactive_message_sent(user_id)

        assert await redis_store.get_daily_proactive_count(user_id) == 2
        assert not await redis_store.can_send_proactive_message(
            user_id,
            daily_limit=2,
        )
