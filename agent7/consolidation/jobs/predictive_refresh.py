"""Predictive refresh job — refreshes predictions and pre-computes triggers.

Runs weekly (Monday 7 AM). Reviews all active predictions, deactivates
low-performers, boosts high-performers, and pre-computes the next expected
trigger times for proactive suggestions.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore

logger = logging.getLogger(__name__)

MIN_CONFIDENCE_TO_KEEP = 0.15
ACCURACY_BOOST_THRESHOLD = 0.6  # >60% accuracy gets confidence boost


class PredictiveRefreshJob:
    """Refreshes and maintains predictive patterns."""

    def __init__(self, postgres: PostgresStore, redis: RedisStore):
        self.postgres = postgres
        self.redis = redis

    async def run(self) -> dict:
        """Review all predictions — boost, deactivate, or refresh."""
        activated = 0
        deactivated = 0
        refreshed = 0

        # Get all predictions
        assert self.postgres.pool is not None
        async with self.postgres.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM predictive_patterns WHERE is_active = TRUE"
            )

        for row in rows:
            pattern_id = row["pattern_id"]
            observations = row.get("observation_count", 0)
            correct = row.get("correct_prediction_count", 0)
            confidence = row.get("confidence", 0.5)

            # Calculate accuracy
            accuracy = correct / max(1, observations)

            if observations >= 5 and accuracy < 0.2:
                # Poor performer — deactivate
                await self._deactivate_pattern(pattern_id)
                deactivated += 1
                logger.info(
                    "Deactivated pattern %s (accuracy=%.2f, observations=%d)",
                    pattern_id,
                    accuracy,
                    observations,
                )

            elif accuracy > ACCURACY_BOOST_THRESHOLD and observations >= 3:
                # Good performer — boost confidence
                new_confidence = min(0.95, confidence * 1.1)
                await self._update_confidence(pattern_id, new_confidence)
                activated += 1

            # Pre-compute next trigger time and cache in Redis
            trigger_details = row.get("trigger_details", {})
            if isinstance(trigger_details, str):
                import json
                trigger_details = json.loads(trigger_details)

            next_trigger = self._compute_next_trigger(trigger_details)
            if next_trigger:
                user_id = row.get("user_id", "")
                await self.redis.cache_set(
                    f"prediction:next:{pattern_id}",
                    {
                        "pattern_id": pattern_id,
                        "user_id": user_id,
                        "next_trigger": next_trigger.isoformat(),
                        "message": row.get("proactive_message_template", ""),
                    },
                    ttl=604800,  # 7 days
                )

            refreshed += 1

        return {
            "refreshed": refreshed,
            "activated": activated,
            "deactivated": deactivated,
        }

    def _compute_next_trigger(self, trigger_details: dict) -> datetime | None:
        """Compute the next expected trigger datetime from pattern details."""
        day_of_week = trigger_details.get("day_of_week")
        hour_range = trigger_details.get("hour_range", [9, 11])

        if day_of_week is None:
            return None

        now = datetime.utcnow()
        # Find the next occurrence of this day_of_week
        days_ahead = day_of_week - now.weekday()
        if days_ahead <= 0:
            days_ahead += 7

        next_date = now + timedelta(days=days_ahead)
        return next_date.replace(
            hour=hour_range[0] if hour_range else 9,
            minute=0,
            second=0,
            microsecond=0,
        )

    async def _deactivate_pattern(self, pattern_id: str) -> None:
        """Deactivate a poorly performing pattern."""
        assert self.postgres.pool is not None
        async with self.postgres.pool.acquire() as conn:
            await conn.execute(
                "UPDATE predictive_patterns SET is_active = FALSE WHERE pattern_id = $1",
                pattern_id,
            )

    async def _update_confidence(self, pattern_id: str, confidence: float) -> None:
        """Update a pattern's confidence score."""
        assert self.postgres.pool is not None
        async with self.postgres.pool.acquire() as conn:
            await conn.execute(
                "UPDATE predictive_patterns SET confidence = $1 WHERE pattern_id = $2",
                confidence,
                pattern_id,
            )
