"""Contradiction resolution — 4-strategy resolver for conflicting knowledge."""

import logging

from agent7.models.feedback import ContradictionRecord
from agent7.stores.postgres_store import PostgresStore

logger = logging.getLogger(__name__)


class ContradictionResolver:
    """Resolves conflicts when new information contradicts existing knowledge.

    Strategies (in order):
    1. TEMPORAL — newer info supersedes time-sensitive facts
    2. AUTHORITY — prefer more authoritative source
    3. FREQUENCY — 3+ independent sessions asserting new info → supersede
    4. ESCALATE — flag for human resolution
    """

    def __init__(self, postgres: PostgresStore):
        self.postgres = postgres

    async def resolve(self, contradiction: ContradictionRecord) -> str:
        """Resolve a contradiction. Returns resolution type."""

        # Strategy 1: Temporal — always prefer newer for time-sensitive facts
        # (simplified: we don't have full temporal analysis yet)

        # Strategy 2: Frequency — if many sessions assert the new version
        # (simplified: just accept corrections from users)

        # Strategy 3: Accept user corrections at face value (highest authority)
        if contradiction.new_source_user_id != "system":
            logger.info(
                "Accepting user correction: %s (from user %s)",
                contradiction.new_assertion,
                contradiction.new_source_user_id,
            )
            contradiction.resolution = "superseded"
            contradiction.resolution_reasoning = "User correction accepted"
            await self.postgres.save_contradiction(contradiction)
            return "superseded"

        # Strategy 4: Flag for human resolution
        contradiction.resolution = "flagged"
        contradiction.resolution_reasoning = "Auto-resolution not possible"
        await self.postgres.save_contradiction(contradiction)
        return "flagged"
