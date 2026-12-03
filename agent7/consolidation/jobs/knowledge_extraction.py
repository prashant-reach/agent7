"""Knowledge extraction job — reinforces semantic facts from recurring episode topics.

Runs every 15 minutes. Scans recently created episodes and reinforces
existing semantic facts when the same subject/topic appears across
multiple episodes. This is distinct from the session-end extraction
(which creates NEW facts); this job strengthens EXISTING ones.

When a memory store is attached, explicit reinforcement writes are
skipped — a behavior inherited from mem0 (which deduplicated and promoted
facts server-side) and kept for the Qdrant store so this job doesn't
create synthetic duplicates. It still logs metrics but skips explicit
Neo4j calls.
"""

from __future__ import annotations

import logging

from agent7.engines.knowledge_extractor import KnowledgeExtractor
from agent7.stores.postgres_store import PostgresStore

logger = logging.getLogger(__name__)

REINFORCEMENT_THRESHOLD = 3


class KnowledgeExtractionJob:
    """Reinforces semantic facts from recurring episode topics."""

    def __init__(
        self,
        postgres: PostgresStore,
        knowledge_extractor: KnowledgeExtractor,
        neo4j=None,
        memory_store=None,
    ):
        self.postgres = postgres
        self.neo4j = neo4j
        self.memory = memory_store
        self.extractor = knowledge_extractor

    async def run(self) -> dict:
        """Process recent episodes for knowledge reinforcement."""
        facts_reinforced = 0
        episodes_processed = 0

        episodes = await self.postgres.get_unconsolidated_episodes(
            min_importance=0.4, min_age_days=0
        )

        topic_episode_count: dict[str, int] = {}
        topic_episodes: dict[str, list[str]] = {}

        for episode in episodes[:50]:
            episode_id = episode.get("episode_id", "")
            topics = episode.get("topics", [])

            for topic in topics:
                topic_lower = topic.lower()
                topic_episode_count[topic_lower] = topic_episode_count.get(topic_lower, 0) + 1
                if topic_lower not in topic_episodes:
                    topic_episodes[topic_lower] = []
                topic_episodes[topic_lower].append(episode_id)

            episodes_processed += 1

        use_memory = self.memory and self.memory.is_available

        for topic, count in topic_episode_count.items():
            if count < REINFORCEMENT_THRESHOLD:
                continue

            try:
                if use_memory:
                    # Skip synthetic reinforcement memories — inherited from
                    # mem0 (server-side dedup/promotion); recreating them against
                    # the Qdrant store would just duplicate content.
                    continue

                elif self.neo4j:
                    subject_facts = await self.neo4j.search_facts(
                        subject=topic, limit=5
                    )
                    all_facts = await self.neo4j.search_facts(limit=10)
                    object_facts = [
                        f for f in all_facts
                        if topic in f.get("object", "").lower()
                    ]

                    for fact in subject_facts + object_facts:
                        fact_id = fact.get("fact_id")
                        if fact_id:
                            await self.neo4j.reinforce_fact(fact_id)
                            facts_reinforced += 1

            except Exception:
                logger.exception(
                    "Failed to reinforce facts for topic '%s'", topic
                )

        logger.info(
            "Knowledge extraction complete: %d episodes, %d facts reinforced",
            episodes_processed, facts_reinforced,
        )

        return {
            "episodes_processed": episodes_processed,
            "facts_reinforced": facts_reinforced,
        }

    async def _get_episode_user(self, episode_id: str) -> str | None:
        """Look up the user_id for an episode from PostgreSQL."""
        assert self.postgres.pool is not None
        async with self.postgres.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT user_id FROM episodic_memories WHERE episode_id = $1",
                episode_id,
            )
            return row["user_id"] if row else None
