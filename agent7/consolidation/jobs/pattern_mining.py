"""Pattern mining job — cross-session pattern recognition.

Runs daily at 4 AM. Analyzes recent episodes across all users to find:
- Temporal patterns (recurring activities at specific times)
- Sequence patterns (common workflows)
- Co-occurrence patterns (topics that appear together)
"""

import logging

from agent7.engines.pattern_recognition import PatternRecognitionEngine
from agent7.models.predictive import PredictivePattern, TemporalPattern
from agent7.stores.postgres_store import PostgresStore

logger = logging.getLogger(__name__)


class PatternMiningJob:
    """Mines interaction patterns across all users."""

    def __init__(self, postgres: PostgresStore):
        self.postgres = postgres
        self.pattern_engine = PatternRecognitionEngine(postgres)

    async def run(self) -> dict:
        """Mine patterns for all active users."""
        patterns_found = 0
        users_processed = 0

        # Get distinct active users from recent episodes
        active_users = await self._get_active_users(days=30)

        for user_id in active_users:
            try:
                patterns = await self.pattern_engine.mine_user_patterns(
                    user_id=user_id, lookback_days=30
                )

                for pattern_data in patterns:
                    # Convert discovered pattern to a PredictivePattern
                    pred = PredictivePattern(
                        user_id=user_id,
                        trigger_type=TemporalPattern.WEEKLY,
                        trigger_details=pattern_data.get("trigger_details", {}),
                        predicted_action=pattern_data.get("description", ""),
                        description=pattern_data.get("description", ""),
                        confidence=pattern_data.get("confidence", 0.3),
                        observation_count=pattern_data.get("observation_count", 1),
                    )

                    await self.postgres.save_predictive_pattern(pred)
                    patterns_found += 1

                users_processed += 1

            except Exception:
                logger.exception("Pattern mining failed for user %s", user_id)

        return {
            "users_processed": users_processed,
            "patterns_found": patterns_found,
        }

    async def _get_active_users(self, days: int = 30) -> list[str]:
        """Get distinct user IDs from recent episodes."""
        assert self.postgres.pool is not None
        async with self.postgres.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT DISTINCT user_id FROM episodic_memories
                WHERE timestamp > NOW() - ($1 || ' days')::INTERVAL
                """,
                str(days),
            )
            return [row["user_id"] for row in rows]
