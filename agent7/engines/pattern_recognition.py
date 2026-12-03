"""Pattern recognition — temporal clustering, sequence mining across sessions."""

from __future__ import annotations

import logging

from agent7.stores.postgres_store import PostgresStore

logger = logging.getLogger(__name__)


class PatternRecognitionEngine:
    """Identifies recurring patterns across user interactions.

    Runs periodically to discover:
    - Temporal patterns (weekly Monday morning check-ins)
    - Sequence patterns (deploy check → test run → merge)
    - Co-occurrence patterns (topics that appear together)
    """

    def __init__(self, postgres: PostgresStore):
        self.postgres = postgres

    async def mine_user_patterns(self, user_id: str, lookback_days: int = 30) -> list[dict]:
        """Analyze patterns for a single user."""
        episodes = await self.postgres.get_episodes_by_user(
            user_id, since_days=lookback_days, limit=200
        )

        if len(episodes) < 3:
            return []  # Not enough data

        patterns = []

        # 1. Temporal clustering — group by day-of-week and hour
        temporal = self._find_temporal_patterns(episodes)
        patterns.extend(temporal)

        return patterns

    def _find_temporal_patterns(self, episodes: list[dict]) -> list[dict]:
        """Find recurring temporal patterns using simple frequency analysis."""
        from collections import Counter

        # Count episodes by (day_of_week, hour_bucket)
        time_buckets = Counter()
        for ep in episodes:
            ts = ep.get("timestamp")
            if ts:
                day = ts.weekday()
                hour_bucket = ts.hour // 3  # 3-hour buckets (0-7)
                time_buckets[(day, hour_bucket)] += 1

        patterns = []
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

        for (day, hour_bucket), count in time_buckets.items():
            if count >= 3:  # At least 3 occurrences
                hour_start = hour_bucket * 3
                hour_end = hour_start + 2
                patterns.append({
                    "type": "temporal",
                    "description": f"Recurring activity on {days[day]}s between {hour_start}:00-{hour_end}:59",
                    "trigger_details": {
                        "day_of_week": day,
                        "hour_range": [hour_start, hour_end],
                    },
                    "observation_count": count,
                    "confidence": min(1.0, count / 10.0),
                })

        return patterns
