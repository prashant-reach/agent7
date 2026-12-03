"""Redis store — sensory buffer (L0), working memory (L1), caches, locks, rate limiting."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timezone

import redis.asyncio as aioredis

from agent7.models.sensory import SensoryFrame
from agent7.models.working import WorkingMemoryState


class RedisStore:
    """Manages all Redis-backed memory layers and utilities."""

    SENSORY_TTL = 300  # 5 minutes
    WORKING_TTL = 7200  # 2 hours
    PREDICTION_CACHE_TTL = 86400  # 24 hours
    USER_PROFILE_CACHE_TTL = 3600  # 1 hour

    def __init__(self, redis_url: str):
        self.redis = aioredis.from_url(redis_url, decode_responses=True)

    async def close(self):
        await self.redis.aclose()

    # --- Layer 0: Sensory Buffer ---

    async def store_sensory_frame(self, frame: SensoryFrame) -> None:
        key = f"agent7:sensory:{frame.request_id}"
        await self.redis.set(key, frame.model_dump_json(), ex=self.SENSORY_TTL)

    async def get_sensory_frame(self, request_id: str) -> SensoryFrame | None:
        key = f"agent7:sensory:{request_id}"
        data = await self.redis.get(key)
        if data:
            return SensoryFrame.model_validate_json(data)
        return None

    # --- Layer 1: Working Memory ---

    async def get_working_memory(self, session_id: str) -> WorkingMemoryState | None:
        key = f"agent7:working:{session_id}"
        data = await self.redis.get(key)
        if data:
            # Refresh TTL on access (sliding window)
            await self.redis.expire(key, self.WORKING_TTL)
            return WorkingMemoryState.model_validate_json(data)
        return None

    async def save_working_memory(self, state: WorkingMemoryState) -> None:
        key = f"agent7:working:{state.session_id}"
        await self.redis.set(key, state.model_dump_json(), ex=self.WORKING_TTL)

    async def delete_working_memory(self, session_id: str) -> None:
        await self.redis.delete(f"agent7:working:{session_id}")

    # --- Rate Limiting ---

    async def is_rate_limited(self, user_id: str, limit: int = 20) -> bool:
        key = f"agent7:ratelimit:{user_id}"
        count = await self.redis.incr(key)
        if count == 1:
            await self.redis.expire(key, 60)
        return count > limit

    # --- Distributed Locks ---

    async def acquire_lock(self, lock_name: str, token: str, timeout: int = 300) -> bool:
        key = f"agent7:lock:{lock_name}"
        return bool(await self.redis.set(key, token, nx=True, ex=timeout))

    async def release_lock(self, lock_name: str, token: str) -> bool:
        key = f"agent7:lock:{lock_name}"
        current = await self.redis.get(key)
        if current == token:
            await self.redis.delete(key)
            return True
        return False

    # --- Cache Utilities ---

    async def cache_set(self, key: str, value: str | dict, ttl: int) -> None:
        data = json.dumps(value, default=str) if isinstance(value, dict) else value
        await self.redis.set(f"agent7:cache:{key}", data, ex=ttl)

    async def cache_get(self, key: str) -> str | None:
        return await self.redis.get(f"agent7:cache:{key}")

    # --- Deduplication ---

    async def is_duplicate(self, message_hash: str) -> bool:
        key = f"agent7:dedup:{message_hash}"
        result = await self.redis.set(key, "1", nx=True, ex=60)
        return not result  # If set returned None, key already existed

    # --- Prediction Cache (Layer 6 hot cache) ---

    async def cache_predictions(self, user_id: str, predictions: list[dict]) -> None:
        key = f"agent7:predictions:{user_id}"
        await self.redis.set(key, json.dumps(predictions, default=str), ex=self.PREDICTION_CACHE_TTL)

    async def get_cached_predictions(self, user_id: str) -> list[dict] | None:
        key = f"agent7:predictions:{user_id}"
        data = await self.redis.get(key)
        if data:
            return json.loads(data)
        return None

    # --- Session Tracking (for consolidation) ---

    async def track_session_activity(self, session_id: str, user_id: str) -> None:
        """Record that a session is active. Called on each message."""
        key = f"agent7:session:active:{session_id}"
        payload = {
            "session_id": session_id,
            "user_id": user_id,
            "last_activity": datetime.now(UTC).isoformat(),
        }
        await self.redis.set(
            key,
            json.dumps(payload),
            ex=self.WORKING_TTL,
        )
        # Also add to the active sessions set
        await self.redis.sadd("agent7:sessions:active", session_id)

    async def get_expired_sessions(self, inactivity_seconds: int = 600) -> list[dict]:
        """Get sessions that have been inactive beyond the threshold."""
        expired = []
        session_ids = await self.redis.smembers("agent7:sessions:active")
        now = datetime.now(UTC)

        for session_id in session_ids:
            extracted_key = f"agent7:session:extracted:{session_id}"
            if await self.redis.exists(extracted_key):
                await self.redis.srem("agent7:sessions:active", session_id)
                continue

            key = f"agent7:session:active:{session_id}"
            data = await self.redis.get(key)

            if data is None:
                # Tracking metadata expired before we could process the session.
                # Drop the stale active-set entry so it doesn't linger forever.
                await self.redis.srem("agent7:sessions:active", session_id)
                continue

            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                payload = {}

            last_activity_raw = payload.get("last_activity", "")
            try:
                last_activity = datetime.fromisoformat(last_activity_raw)
            except ValueError:
                last_activity = None

            if last_activity is None:
                await self.redis.srem("agent7:sessions:active", session_id)
                continue

            if last_activity.tzinfo is None:
                last_activity = last_activity.replace(tzinfo=UTC)

            if (now - last_activity).total_seconds() < inactivity_seconds:
                continue

            # Only surface sessions whose working memory still exists so the
            # extraction job has transcript data to operate on.
            wm = await self.get_working_memory(session_id)
            if not wm:
                await self.redis.srem("agent7:sessions:active", session_id)
                continue

            expired.append({
                "session_id": session_id,
                "user_id": payload.get("user_id") or wm.user_id,
            })

        return expired

    async def mark_session_extracted(self, session_id: str) -> None:
        """Mark a session as having been processed by episode extraction."""
        key = f"agent7:session:extracted:{session_id}"
        await self.redis.set(key, "1", ex=86400 * 7)  # Remember for 7 days

    # --- Proactive message rate limiting ---

    async def check_proactive_cooldown(
        self, user_id: str, message_type: str, cooldown_seconds: int
    ) -> bool:
        """Return True if in cooldown (should NOT send)."""
        key = f"agent7:proactive:cooldown:{user_id}:{message_type}"
        return bool(await self.redis.exists(key))

    async def set_proactive_cooldown(
        self, user_id: str, message_type: str, cooldown_seconds: int
    ) -> None:
        """Set a cooldown preventing duplicate proactive messages."""
        key = f"agent7:proactive:cooldown:{user_id}:{message_type}"
        await self.redis.set(key, "1", ex=cooldown_seconds)

    async def increment_daily_proactive_count(self, user_id: str) -> int:
        """Increment and return today's proactive message count for a user.

        Counter expires at midnight IST (UTC+5:30) to reset daily.
        """
        from datetime import datetime, timedelta

        key = f"agent7:proactive:daily_count:{user_id}"
        count = await self.redis.incr(key)

        # Set expiry to next midnight IST on first increment
        if count == 1:
            ist = timezone(timedelta(hours=5, minutes=30))
            now_ist = datetime.now(ist)
            midnight_ist = now_ist.replace(
                hour=0, minute=0, second=0, microsecond=0
            ) + timedelta(days=1)
            seconds_to_midnight = int((midnight_ist - now_ist).total_seconds())
            await self.redis.expire(key, max(seconds_to_midnight, 60))

        return count

    async def get_daily_proactive_count(self, user_id: str) -> int:
        """Return today's proactive message count for a user."""
        key = f"agent7:proactive:daily_count:{user_id}"
        value = await self.redis.get(key)
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return 0

    async def can_send_proactive_message(
        self,
        user_id: str,
        *,
        daily_limit: int = 3,
        family: str | None = None,
        family_cooldown_seconds: int = 0,
    ) -> bool:
        """Return True when a proactive message is allowed right now."""
        if await self.get_daily_proactive_count(user_id) >= daily_limit:
            return False

        if family and family_cooldown_seconds > 0:
            family_key = f"agent7:proactive:family:{user_id}:{family}"
            if await self.redis.exists(family_key):
                return False

        return True

    async def record_proactive_message_sent(
        self,
        user_id: str,
        *,
        family: str | None = None,
        family_cooldown_seconds: int = 0,
    ) -> int:
        """Record a proactive send and optionally set a family-level cooldown."""
        count = await self.increment_daily_proactive_count(user_id)

        if family and family_cooldown_seconds > 0:
            family_key = f"agent7:proactive:family:{user_id}:{family}"
            await self.redis.set(family_key, "1", ex=family_cooldown_seconds)

        return count
