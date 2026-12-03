"""Episodic -> Semantic promotion job — promotes recurring observations to semantic facts.

Runs weekly (Sunday 5 AM). When the same concept appears in 3+ distinct
episodes, it graduates from episodic ("I saw this happen") to semantic
("this is a fact").

Under mem0 this promotion largely happened automatically via its built-in
fact extraction; the Qdrant memory store stores content verbatim, so this
job's pattern detection over PostgreSQL episode metadata is now the
promotion path.
"""

from __future__ import annotations

import logging

from agent7.models.semantic import SemanticFact
from agent7.stores.postgres_store import PostgresStore
from agent7.utils.embeddings import EmbeddingService

logger = logging.getLogger(__name__)

PROMOTION_THRESHOLD = 3  # Episodes needed before promoting to semantic fact


class EpisodicToSemanticJob:
    """Promotes recurring episodic patterns to semantic facts."""

    def __init__(
        self,
        postgres: PostgresStore,
        embeddings: EmbeddingService,
        neo4j=None,
        qdrant=None,
        memory_store=None,
    ):
        self.postgres = postgres
        self.neo4j = neo4j
        self.qdrant = qdrant
        self.embeddings = embeddings
        self.memory = memory_store

    async def run(self) -> dict:
        """Find recurring topics/patterns in episodes and promote to facts."""
        promoted = 0

        episodes = await self.postgres.get_unconsolidated_episodes(
            min_importance=0.3, min_age_days=1
        )

        if not episodes:
            return {"promoted": 0, "topics_evaluated": 0}

        # Count topic occurrences across episodes
        topic_episodes: dict[str, list[dict]] = {}
        for ep in episodes:
            for topic in ep.get("topics", []):
                topic_lower = topic.lower().strip()
                if topic_lower not in topic_episodes:
                    topic_episodes[topic_lower] = []
                topic_episodes[topic_lower].append(ep)

        use_memory = self.memory and self.memory.is_available

        for topic, related_episodes in topic_episodes.items():
            if len(related_episodes) < PROMOTION_THRESHOLD:
                continue

            summaries = [ep.get("summary", "") for ep in related_episodes[:5]]
            combined = "; ".join(s for s in summaries if s)
            # Determine user_id from episodes (use first available)
            user_id = related_episodes[0].get("user_id", "default")

            if use_memory:
                # Memory store: store as semantic memory with fact metadata
                memory_result = await self.memory.add_fact(
                    subject=topic,
                    predicate="is_recurring_topic",
                    obj=combined[:500],
                    user_id=user_id,
                    confidence=min(0.9, 0.3 + len(related_episodes) * 0.1),
                    category="observed_pattern",
                )
            elif self.neo4j:
                # Legacy: check existing, store in Neo4j + Qdrant
                existing = await self.neo4j.search_facts(subject=topic, limit=5)
                if existing:
                    for fact in existing:
                        fact_id = fact.get("fact_id")
                        if fact_id:
                            await self.neo4j.reinforce_fact(fact_id)
                    continue

                fact = SemanticFact(
                    subject=topic,
                    predicate="is_recurring_topic",
                    object=combined[:500],
                    category="observed_pattern",
                    confidence=min(0.9, 0.3 + len(related_episodes) * 0.1),
                    source_episode_ids=[
                        ep["episode_id"] for ep in related_episodes
                    ],
                )

                await self.neo4j.upsert_fact(fact)

                if self.qdrant:
                    fact_text = f"{topic}: {combined[:200]}"
                    embedding = await self.embeddings.embed(fact_text)
                    await self.qdrant.upsert(
                        collection="semantic",
                        point_id=fact.fact_id,
                        vector=embedding,
                        payload={
                            "fact_id": fact.fact_id,
                            "subject": fact.subject,
                            "predicate": fact.predicate,
                            "object": fact.object,
                            "category": fact.category,
                            "confidence": fact.confidence,
                        },
                    )

            # Mark source episodes as consolidated
            if use_memory:
                # Extract the actual memory ID from the add_fact result
                results_list = memory_result.get("results", []) if isinstance(memory_result, dict) else []
                consolidated_id = results_list[0].get("id", f"memory_{topic}") if results_list else f"memory_{topic}"
            elif self.neo4j:
                consolidated_id = fact.fact_id
            else:
                # No backend available — skip consolidation marking
                continue

            for ep in related_episodes:
                await self.postgres.mark_episode_consolidated(
                    ep["episode_id"], consolidated_id
                )

            promoted += 1
            logger.info(
                "Promoted topic '%s' to semantic fact (%d source episodes)",
                topic,
                len(related_episodes),
            )

        return {"promoted": promoted, "topics_evaluated": len(topic_episodes)}
