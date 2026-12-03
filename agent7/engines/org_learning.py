"""Org-wide learning — infers team structures, expertise, collaboration patterns."""

from __future__ import annotations

import logging
from collections import Counter
from itertools import combinations

from agent7.stores.postgres_store import PostgresStore

logger = logging.getLogger(__name__)

# Minimum co-mention count before we create a collaboration record
CO_MENTION_THRESHOLD = 2
# Minimum episodes about a topic before marking expertise
EXPERTISE_THRESHOLD = 3
EXPERTISE_CONFIDENCE = 0.6


class OrgLearningEngine:
    """Learns organizational patterns from aggregated interactions.

    Infers:
    - Collaboration patterns (who works together, co-mentions in episodes)
    - Expertise mapping (who knows about what topics)
    - Team structures (inferred from department + collaboration clusters)

    All data is stored in PostgreSQL (user_profiles, user_expertise,
    collaborations tables).
    """

    def __init__(self, postgres: PostgresStore):
        self.postgres = postgres

    async def update_org_model(self) -> dict:
        """Weekly job: update the organizational knowledge model.

        Scans all recent episodes across all users to extract
        collaboration patterns and expertise signals.
        """
        results = {"collaborations_updated": 0, "expertise_updated": 0}

        await self._update_collaborations(results)
        await self._update_expertise(results)

        logger.info(
            "Org model updated: %d collaborations, %d expertise mappings",
            results["collaborations_updated"],
            results["expertise_updated"],
        )
        return results

    async def _update_collaborations(self, results: dict) -> None:
        """Infer collaboration patterns from participant co-mentions in episodes."""
        episodes = await self.postgres.get_recent_episodes(days=30, limit=500)

        pair_counts: Counter = Counter()

        for ep in episodes:
            participants = ep.get("participants", [])
            if len(participants) < 2:
                continue
            for p1, p2 in combinations(sorted(set(participants)), 2):
                pair_counts[(p1, p2)] += 1

        for (p1, p2), count in pair_counts.items():
            if count >= CO_MENTION_THRESHOLD:
                try:
                    await self.postgres.update_collaboration(p1, p2, count)
                    results["collaborations_updated"] += 1
                except Exception:
                    logger.warning(
                        "Failed to update collaboration: %s <-> %s", p1, p2
                    )

    async def _update_expertise(self, results: dict) -> None:
        """Map expertise from topic frequency per user."""
        episodes = await self.postgres.get_recent_episodes(days=90, limit=1000)

        user_topics: dict = {}

        for ep in episodes:
            user_id = ep.get("user_id", "")
            topics = ep.get("topics", [])
            if user_id not in user_topics:
                user_topics[user_id] = {}
            for topic in topics:
                user_topics[user_id][topic] = user_topics[user_id].get(topic, 0) + 1

        for user_id, topic_counts in user_topics.items():
            for topic, count in topic_counts.items():
                if count >= EXPERTISE_THRESHOLD:
                    confidence = min(0.95, EXPERTISE_CONFIDENCE + 0.05 * (count - EXPERTISE_THRESHOLD))
                    try:
                        await self.postgres.set_expertise(user_id, topic, confidence)
                        results["expertise_updated"] += 1
                    except Exception:
                        logger.warning(
                            "Failed to set expertise: %s -> %s", user_id, topic
                        )

    async def get_experts_for_topic(self, topic: str) -> list[dict]:
        """Find people with expertise in a given topic."""
        return await self.postgres.find_experts(topic)
