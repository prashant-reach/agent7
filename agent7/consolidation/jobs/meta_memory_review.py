"""Meta-memory review job — updates knowledge gaps, uncertainties, failure patterns.

Runs weekly (Sunday 6 AM). Analyzes recent feedback records and episode
patterns to identify where the agent is weak, uncertain, or lacking knowledge.
Updates Layer 5 (meta-memory).

Supports two backends:
- Legacy: Neo4j KnowledgeGap nodes
- Memory store: knowledge_gaps category memories
"""

import logging
from collections import Counter

from agent7.models.meta import MetaMemoryEntry, MetaMemoryType
from agent7.stores.postgres_store import PostgresStore

logger = logging.getLogger(__name__)


class MetaMemoryReviewJob:
    """Reviews agent performance and updates meta-memory entries."""

    def __init__(self, postgres: PostgresStore, neo4j=None, memory_store=None):
        self.neo4j = neo4j
        self.postgres = postgres
        self.memory = memory_store

    async def run(self) -> dict:
        """Analyze recent interactions for knowledge gaps and failures."""
        gaps_created = 0
        gaps_resolved = 0

        # 1. Analyze negative feedback to find failure patterns
        failures = await self._find_failure_patterns()
        for failure in failures:
            if self.memory and self.memory.is_available:
                await self.memory.add_user_memory(
                    user_id="agent7_system",
                    content=failure["description"],
                    memory_type="knowledge_gaps",
                    metadata={
                        "gap_type": "failure_pattern",
                        "domain": failure["domain"],
                        "severity": failure["severity"],
                        "occurrence_count": failure["count"],
                    },
                )
            elif self.neo4j:
                entry = MetaMemoryEntry(
                    meta_type=MetaMemoryType.FAILURE_PATTERN,
                    domain=failure["domain"],
                    description=failure["description"],
                    severity=failure["severity"],
                    occurrence_count=failure["count"],
                )
                await self.neo4j.upsert_knowledge_gap(entry)
            gaps_created += 1

        # 2. Find stale knowledge (facts not confirmed in 30+ days)
        if self.memory and self.memory.is_available:
            stale = await self._find_stale_knowledge_memory()
            for item in stale:
                await self.memory.add_user_memory(
                    user_id="agent7_system",
                    content=f"Stale fact: '{item.get('memory', '')}' "
                    f"not updated in {item.get('days_stale', 30)}+ days",
                    memory_type="knowledge_gaps",
                    metadata={
                        "gap_type": "stale_knowledge",
                        "domain": item.get("category", "general"),
                        "severity": 0.4,
                        "source_memory_id": item.get("id", ""),
                    },
                )
                gaps_created += 1

            # 3. Check if existing gaps have been resolved (memory-store mode)
            gaps_resolved = await self._check_resolved_gaps_memory()
        elif self.neo4j:
            stale = await self._find_stale_knowledge()
            for item in stale:
                entry = MetaMemoryEntry(
                    meta_type=MetaMemoryType.STALE_KNOWLEDGE,
                    domain=item.get("category", "general"),
                    description=f"Fact '{item.get('subject', '')} {item.get('predicate', '')}' "
                    f"not confirmed in {item.get('days_stale', 30)}+ days",
                    severity=0.4,
                    related_fact_ids=[item.get("fact_id", "")],
                )
                await self.neo4j.upsert_knowledge_gap(entry)
                gaps_created += 1

            # 3. Check if any existing gaps have been resolved
            gaps_resolved = await self._check_resolved_gaps()

        return {
            "gaps_created": gaps_created,
            "gaps_resolved": gaps_resolved,
        }

    async def _find_failure_patterns(self) -> list[dict]:
        """Identify topics where the agent repeatedly receives negative feedback."""
        assert self.postgres.pool is not None
        async with self.postgres.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT f.correction_content, e.topics
                FROM feedback_records f
                LEFT JOIN episodic_memories e ON f.session_id = e.session_id
                WHERE f.feedback_type IN ('explicit_negative', 'explicit_correction', 'implicit_rejection')
                  AND f.timestamp > NOW() - INTERVAL '7 days'
                """
            )

        # Count failure topics
        topic_failures: Counter = Counter()
        for row in rows:
            topics = row.get("topics") or []
            for topic in topics:
                topic_failures[topic] += 1

        patterns = []
        for topic, count in topic_failures.most_common(10):
            if count >= 2:
                patterns.append({
                    "domain": topic,
                    "description": f"Agent received {count} negative feedback signals about '{topic}' in the past week",
                    "severity": min(0.9, 0.3 + count * 0.15),
                    "count": count,
                })

        return patterns

    async def _find_stale_knowledge_memory(self) -> list[dict]:
        """Find semantic memories in the memory store that haven't been updated recently."""
        from datetime import datetime, timedelta

        stale = []
        cutoff = datetime.utcnow() - timedelta(days=30)

        # Get all semantic memories for known users
        assert self.postgres.pool is not None
        async with self.postgres.pool.acquire() as conn:
            user_rows = await conn.fetch(
                "SELECT DISTINCT user_id FROM episodic_memories "
                "WHERE created_at > NOW() - INTERVAL '90 days'"
            )

        for row in user_rows:
            memories = await self.memory.get_all(
                user_id=row["user_id"],
                memory_type="semantic_memory",
                page_size=50,
            )
            for mem in memories:
                updated_str = mem.get("updated_at", "")
                if not updated_str:
                    continue
                try:
                    updated_at = datetime.fromisoformat(updated_str.replace("Z", "+00:00"))
                    if updated_at.replace(tzinfo=None) < cutoff:
                        days_stale = (datetime.utcnow() - updated_at.replace(tzinfo=None)).days
                        stale.append({
                            **mem,
                            "days_stale": days_stale,
                            "category": mem.get("metadata", {}).get("category", "general"),
                        })
                except (ValueError, TypeError):
                    continue

        return stale[:20]

    async def _check_resolved_gaps_memory(self) -> int:
        """Check if knowledge gaps have been addressed by new high-confidence facts."""
        resolved = 0

        # Get all knowledge gap memories
        gaps = await self.memory.get_all(
            user_id="agent7_system",
            memory_type="knowledge_gaps",
            page_size=50,
        )

        for gap in gaps:
            domain = gap.get("metadata", {}).get("domain", "")
            if not domain:
                continue

            # Search for high-confidence facts about this domain
            facts = await self.memory.search_user_memory(
                user_id="agent7_system",
                query=domain,
                memory_type="semantic_memory",
                limit=3,
                rerank=False,
                include_org=True,
            )

            # If we found relevant high-confidence facts, the gap is resolved
            has_resolution = any(
                f.get("score", 0) > 0.7 and f.get("metadata", {}).get("confidence", 0) > 0.7
                for f in facts
            )
            if has_resolution:
                await self.memory.delete(gap["id"])
                resolved += 1

        return resolved

    async def _find_stale_knowledge(self) -> list[dict]:
        """Find facts in Neo4j that haven't been confirmed recently."""
        async with self.neo4j.driver.session() as session:
            result = await session.run(
                """
                MATCH (f:Fact)
                WHERE NOT f.is_superseded
                  AND f.last_confirmed < datetime() - duration('P30D')
                RETURN f.fact_id AS fact_id,
                       f.subject AS subject,
                       f.predicate AS predicate,
                       f.category AS category,
                       duration.between(f.last_confirmed, datetime()).days AS days_stale
                ORDER BY days_stale DESC
                LIMIT 20
                """
            )
            return [dict(record) async for record in result]

    async def _check_resolved_gaps(self) -> int:
        """Check if any knowledge gaps have been addressed by new facts."""
        resolved = 0
        async with self.neo4j.driver.session() as session:
            # Find gaps where the domain now has high-confidence facts
            result = await session.run(
                """
                MATCH (g:KnowledgeGap)
                WHERE NOT g.is_resolved
                  AND g.meta_type IN ('knowledge_gap', 'known_unknown')
                WITH g
                OPTIONAL MATCH (f:Fact)
                WHERE toLower(f.subject) CONTAINS toLower(g.domain)
                  AND f.confidence > 0.7
                  AND NOT f.is_superseded
                WITH g, count(f) AS matching_facts
                WHERE matching_facts > 0
                SET g.is_resolved = true
                RETURN count(g) AS resolved_count
                """
            )
            record = await result.single()
            if record:
                resolved = record["resolved_count"]

        return resolved
