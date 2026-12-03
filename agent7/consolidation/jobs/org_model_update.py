"""Org model update job — updates team structures, expertise mapping, collaboration graph.

Runs weekly (Sunday 1 AM). Analyzes cross-user interactions to infer:
- Collaboration frequency between people
- Expertise areas per person (based on topics they discuss)
- Team co-occurrence patterns

Supports two backends:
- Legacy: Neo4j graph (COLLABORATES_WITH, EXPERT_IN edges)
- Modern: PostgreSQL tables (collaborations, user_expertise) + optional memory-store org memories
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict

from agent7.stores.postgres_store import PostgresStore

logger = logging.getLogger(__name__)

MIN_COLLAB_MENTIONS = 2  # Minimum co-mentions to record a collaboration
MIN_EXPERTISE_EPISODES = 3  # Minimum episodes about a topic to infer expertise


class OrgModelUpdateJob:
    """Updates the organizational knowledge graph from interaction patterns."""

    def __init__(
        self,
        postgres: PostgresStore,
        neo4j=None,
        memory_store=None,
    ):
        self.postgres = postgres
        self.neo4j = neo4j
        self.memory = memory_store

    async def run(self) -> dict:
        """Run all org model updates."""
        collab_result = await self._update_collaborations()
        expertise_result = await self._update_expertise()

        return {
            "collaborations_updated": collab_result,
            "expertise_updated": expertise_result,
        }

    async def _update_collaborations(self) -> int:
        """Infer collaboration patterns from co-mentions in episodes."""
        updated = 0

        # Find episodes where multiple people are mentioned
        assert self.postgres.pool is not None
        async with self.postgres.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT participants, user_id
                FROM episodic_memories
                WHERE array_length(participants, 1) > 1
                  AND timestamp > NOW() - INTERVAL '30 days'
                """
            )

        # Count co-occurrences between pairs of people
        pair_counts: Counter = Counter()
        for row in rows:
            participants = row.get("participants") or []
            # Include the user who created the episode
            all_people = list(set(participants + [row["user_id"]]))

            for i, p1 in enumerate(all_people):
                for p2 in all_people[i + 1:]:
                    pair = tuple(sorted([p1, p2]))
                    pair_counts[pair] += 1

        use_memory = self.memory and self.memory.is_available

        for (person1, person2), count in pair_counts.items():
            if count < MIN_COLLAB_MENTIONS:
                continue

            try:
                # Always write to PostgreSQL (source of truth for org model)
                await self.postgres.update_collaboration(person1, person2, count)

                if use_memory:
                    await self.memory.upsert_source_memory(
                        external_key=f"collaboration:{person1}:{person2}",
                        scope="org",
                        content=f"{person1} and {person2} collaborate frequently "
                        f"({count} co-mentions in recent episodes)",
                        memory_type="org_knowledge",
                        metadata={
                            "person1": person1,
                            "person2": person2,
                            "interaction_count": count,
                        },
                        write_policy="best_effort",
                    )
                elif self.neo4j:
                    await self.neo4j.update_collaboration(person1, person2, count)

                updated += 1
            except Exception:
                logger.exception(
                    "Failed to update collaboration: %s <-> %s",
                    person1,
                    person2,
                )

        return updated

    async def _update_expertise(self) -> int:
        """Map expertise areas based on topics users frequently discuss."""
        updated = 0

        assert self.postgres.pool is not None
        async with self.postgres.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT user_id, topics
                FROM episodic_memories
                WHERE timestamp > NOW() - INTERVAL '60 days'
                """
            )

        # Count topic frequency per user
        user_topics: dict[str, Counter] = defaultdict(Counter)
        for row in rows:
            user_id = row["user_id"]
            topics = row.get("topics") or []
            for topic in topics:
                user_topics[user_id][topic.lower().strip()] += 1

        use_memory = self.memory and self.memory.is_available

        # Set expertise for users who discuss a topic frequently
        for user_id, topic_counts in user_topics.items():
            for topic, count in topic_counts.most_common(10):
                if count >= MIN_EXPERTISE_EPISODES:
                    # Confidence scales with frequency (capped at 0.9)
                    confidence = min(0.9, 0.3 + count * 0.05)
                    try:
                        # Always write to PostgreSQL
                        await self.postgres.set_expertise(
                            user_id, topic, confidence, episode_count=count
                        )

                        if use_memory:
                            await self.memory.upsert_source_memory(
                                external_key=f"expertise:{user_id}:{topic}",
                                scope="org",
                                content=f"{user_id} is knowledgeable about '{topic}' "
                                f"(discussed in {count} episodes, confidence={confidence:.2f})",
                                memory_type="org_knowledge",
                                metadata={
                                    "user_id": user_id,
                                    "topic": topic,
                                    "confidence": confidence,
                                    "episode_count": count,
                                },
                                write_policy="best_effort",
                            )
                        elif self.neo4j:
                            await self.neo4j.set_expertise(user_id, topic, confidence)

                        updated += 1
                    except Exception:
                        logger.exception(
                            "Failed to set expertise: %s -> %s", user_id, topic
                        )

        return updated
