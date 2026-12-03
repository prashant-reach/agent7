"""Confidence recalculation job — recalculates all semantic fact confidence scores.

Runs daily at 2 AM. Iterates through all active facts and recomputes their
confidence using the multi-factor formula, accounting for new confirmations,
contradictions, and time decay.

Supports two backends:
- Legacy: Neo4j (read/write facts)
- Memory store: Qdrant memory store (read/update metadata)
"""

import logging
from datetime import datetime

from agent7.engines.confidence_scorer import ConfidenceScorer
from agent7.stores.postgres_store import PostgresStore

logger = logging.getLogger(__name__)


class ConfidenceRecalculationJob:
    """Recalculates confidence scores for all active semantic facts."""

    def __init__(self, postgres: PostgresStore, neo4j=None, memory_store=None):
        self.postgres = postgres
        self.neo4j = neo4j
        self.memory = memory_store

    async def run(self) -> dict:
        """Recalculate confidence for all non-superseded facts."""
        if self.memory and self.memory.is_available:
            return await self._run_memory()
        if self.neo4j:
            return await self._run_legacy()
        return {"facts_evaluated": 0, "facts_updated": 0, "low_confidence_facts": 0}

    async def _run_legacy(self) -> dict:
        """Legacy path: Neo4j-backed confidence recalculation."""
        updated = 0
        low_confidence = 0

        facts = await self._get_all_active_facts_neo4j()

        for fact in facts:
            try:
                old_confidence = fact.get("confidence", 0.5)
                days_since = self._parse_days_since(fact.get("last_confirmed", ""))

                new_confidence = ConfidenceScorer.compute(
                    base_confidence=0.7,
                    confirmation_count=fact.get("confirmation_count", 0),
                    contradiction_count=fact.get("contradiction_count", 0),
                    days_since_last_confirmation=days_since,
                    source_reliability=0.8,
                )

                if abs(new_confidence - old_confidence) > 0.01:
                    await self._update_fact_confidence_neo4j(
                        fact["fact_id"], new_confidence
                    )
                    updated += 1
                    if new_confidence < 0.3:
                        low_confidence += 1

            except Exception:
                logger.exception(
                    "Failed to recalculate confidence for fact %s",
                    fact.get("fact_id"),
                )

        return {
            "facts_evaluated": len(facts),
            "facts_updated": updated,
            "low_confidence_facts": low_confidence,
        }

    async def _run_memory(self) -> dict:
        """Memory-store path: recalculate confidence on semantic memories via metadata.

        Deduplication/entity linking happened server-side under mem0 and is
        not replicated by the Qdrant store, but confidence scoring is our
        custom logic either way, so we still need to run it.
        """
        updated = 0
        low_confidence = 0

        # Get all semantic memories across users
        # We iterate known users from PostgreSQL metadata/state tables.
        assert self.postgres.pool is not None
        async with self.postgres.pool.acquire() as conn:
            user_rows = await conn.fetch(
                """
                SELECT DISTINCT user_id
                FROM (
                    SELECT user_id FROM episodic_memories
                    WHERE created_at > NOW() - INTERVAL '90 days'
                    UNION
                    SELECT user_id FROM user_profiles
                    UNION
                    SELECT user_id FROM memory_source_index
                    WHERE user_id IS NOT NULL
                ) users
                WHERE user_id IS NOT NULL AND user_id <> ''
                """
            )

        all_users = [r["user_id"] for r in user_rows]
        facts_evaluated = 0

        for user_id in all_users:
            memories = await self.memory.get_all(
                user_id=user_id,
                memory_type="semantic_memory",
                page_size=100,
            )

            for mem in memories:
                facts_evaluated += 1
                metadata = mem.get("metadata", {})
                old_confidence = metadata.get("confidence", 0.5)
                days_since = self._parse_days_since(mem.get("updated_at", ""))

                new_confidence = ConfidenceScorer.compute(
                    base_confidence=0.7,
                    confirmation_count=metadata.get("confirmation_count", 0),
                    contradiction_count=metadata.get("contradiction_count", 0),
                    days_since_last_confirmation=days_since,
                    source_reliability=0.8,
                )
                stale = days_since > 30

                await self.postgres.upsert_memory_semantic_state(
                    memory_id=mem.get("id", ""),
                    user_id=user_id,
                    confidence=new_confidence,
                    confirmation_count=metadata.get("confirmation_count", 0),
                    contradiction_count=metadata.get("contradiction_count", 0),
                    stale=stale,
                    confidence_recalculated_at=datetime.utcnow(),
                )

                if abs(new_confidence - old_confidence) > 0.01:
                    updated += 1
                    if new_confidence < 0.3:
                        low_confidence += 1

        return {
            "facts_evaluated": facts_evaluated,
            "facts_updated": updated,
            "low_confidence_facts": low_confidence,
        }

    @staticmethod
    def _parse_days_since(timestamp_str: str) -> float:
        """Parse a timestamp string and return days since then."""
        if not timestamp_str:
            return 90.0
        try:
            ts = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
            return (datetime.utcnow() - ts.replace(tzinfo=None)).total_seconds() / 86400
        except (ValueError, TypeError):
            return 30.0

    async def _get_all_active_facts_neo4j(self) -> list[dict]:
        """Get all non-superseded facts from Neo4j."""
        async with self.neo4j.driver.session() as session:
            result = await session.run(
                """
                MATCH (f:Fact)
                WHERE NOT f.is_superseded
                RETURN f.fact_id AS fact_id,
                       f.confidence AS confidence,
                       f.confirmation_count AS confirmation_count,
                       f.contradiction_count AS contradiction_count,
                       f.last_confirmed AS last_confirmed
                """
            )
            return [dict(record) async for record in result]

    async def _update_fact_confidence_neo4j(
        self, fact_id: str, confidence: float
    ) -> None:
        """Update a fact's confidence in Neo4j."""
        async with self.neo4j.driver.session() as session:
            await session.run(
                """
                MATCH (f:Fact {fact_id: $fact_id})
                SET f.confidence = $confidence
                """,
                fact_id=fact_id,
                confidence=confidence,
            )
