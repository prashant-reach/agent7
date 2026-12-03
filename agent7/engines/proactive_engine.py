"""Proactive intelligence — generates context and action suggestions BEFORE Claude responds.

Unlike a reactive system that waits to be asked, the proactive engine
pre-fetches relevant context and surfaces actionable suggestions that
get injected into Claude's system prompt. This means Agent 7 naturally
weaves proactive insights into its responses rather than tacking them on.

Supports two backends:
- Legacy: Neo4j for entity/gap lookups
- Modern: memory-store (Qdrant) search + PostgreSQL for entity/gap lookups
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime

from agent7.models.working import WorkingMemoryState
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore

logger = logging.getLogger(__name__)


class ProactiveEngine:
    """Generates proactive suggestions based on temporal, contextual, and relational signals."""

    def __init__(
        self,
        redis: RedisStore,
        postgres: PostgresStore,
        neo4j=None,
        memory_store=None,
    ):
        self.redis = redis
        self.postgres = postgres
        self.neo4j = neo4j
        self.memory = memory_store

    @property
    def _use_memory(self) -> bool:
        return bool(self.memory and self.memory.is_available)

    async def generate_suggestions(
        self, user_id: str, session_context: WorkingMemoryState
    ) -> list[dict]:
        """Generate proactive suggestions for the current user and context.

        Memory-heavy operations (knowledge gaps, stale context) are rate-limited
        to once per user per 5 minutes to avoid hammering the backend.
        """
        suggestions: list[dict] = []

        # 1. Temporal predictions — "You usually do X around this time"
        temporal = await self._check_temporal_predictions(user_id)
        suggestions.extend(temporal)

        # 2. Follow-up tracking — "Last week you asked about X, here's an update"
        followups = await self._check_pending_followups(user_id)
        suggestions.extend(followups)

        # 3. Entity-triggered context — mentioned a person? Surface related info.
        # Filtered to PERSON entities and capped (see _person_entities) —
        # non-person entities rarely have meaningful memory "facts" and an
        # unfiltered loop over every entity type caused a real rate-limit
        # incident back when mem0 was the backend. Parallelized: each remaining
        # entity is an independent memory-store round-trip.
        entity_contexts = await asyncio.gather(
            *(self._get_entity_proactive_context(entity, user_id)
              for entity in self._person_entities(session_context))
        )
        for entity_context in entity_contexts:
            suggestions.extend(entity_context)

        # 4 & 5: Knowledge gaps + stale context (memory-heavy, rate-limited)
        # These make multiple memory search calls per topic. Only run once every 5 min.
        run_memory_checks = True
        try:
            cooldown_key = f"proactive_memory_check:{user_id}"
            if await self.redis.cache_get(cooldown_key):
                run_memory_checks = False
            else:
                await self.redis.cache_set(cooldown_key, "1", ttl=300)
        except Exception:
            pass  # If Redis is down, skip the expensive checks

        if run_memory_checks:
            # 4. Knowledge gaps — "I may not have complete info about this topic"
            for topic in session_context.active_topics[:2]:  # Cap at 2 topics
                gaps = await self._get_knowledge_gaps(topic)
                for gap in gaps:
                    suggestions.append({
                        "type": "knowledge_gap",
                        "confidence": self._normalize_confidence(gap.get("severity", 0.3)),
                        "message": f"Note: I may not have complete information about {topic}. "
                        f"{gap.get('description', '')}",
                    })

            # 5. Stale information warnings
            stale = await self._check_stale_context(session_context.active_topics)
            suggestions.extend(stale)

        # Rank by confidence, limit to top 5
        suggestions.sort(key=lambda s: s.get("confidence", 0), reverse=True)
        return suggestions[:5]

    async def generate_pre_context(
        self, user_id: str, session_context: WorkingMemoryState
    ) -> list[dict]:
        """Generate proactive context to inject BEFORE Claude's response.

        This is called during Phase 3 (ASSEMBLE) and injected into the system
        prompt so Claude can naturally incorporate proactive insights.
        Returns structured context blocks, not user-facing messages.
        """
        context_blocks: list[dict] = []

        # Temporal predictions for this user right now
        temporal = await self._check_temporal_predictions(user_id)
        for t in temporal:
            if t.get("confidence", 0) >= 0.6:
                context_blocks.append({
                    "type": "proactive_temporal",
                    "content": t["message"],
                    "confidence": t["confidence"],
                    "action_hint": t.get("action_hint", "suggest"),
                })

        # Pending follow-ups from past conversations
        followups = await self._check_pending_followups(user_id)
        for f in followups:
            context_blocks.append({
                "type": "proactive_followup",
                "content": f["message"],
                "confidence": f["confidence"],
                "action_hint": "surface",
            })

        # People mentioned — pull their context. Filtered to PERSON entities
        # and capped (see _person_entities) — an earlier unfiltered version
        # of this loop caused a real rate-limit incident under mem0 (~15 entities
        # of any type fanned out into ~45-60 concurrent mem0 calls). Fired in
        # parallel: each remaining entity is an independent memory-store round-trip.
        entity_contexts = await asyncio.gather(
            *(self._get_entity_proactive_context(entity, user_id)
              for entity in self._person_entities(session_context))
        )
        for person_context in entity_contexts:
            for pc in person_context:
                context_blocks.append({
                    "type": "proactive_entity",
                    "content": pc["message"],
                    "confidence": pc["confidence"],
                    "action_hint": "weave_in",
                })

        return context_blocks[:7]

    async def _check_temporal_predictions(self, user_id: str) -> list[dict]:
        """Check if any predictive patterns should fire now."""
        now = datetime.utcnow()

        cached = await self.redis.get_cached_predictions(user_id)
        if cached:
            patterns = cached
        else:
            patterns = await self.postgres.get_active_predictions(user_id)

        suggestions = []
        for pattern in patterns:
            trigger_details = pattern.get("trigger_details", {})
            if self._is_triggered(trigger_details, now):
                suggestions.append({
                    "type": "temporal_prediction",
                    "confidence": pattern.get("confidence", 0.5),
                    "message": pattern.get("proactive_message_template")
                    or f"Based on your usual routine, would you like me to {pattern.get('predicted_action', 'help')}?",
                    "pattern_id": pattern.get("pattern_id"),
                    "action_hint": pattern.get("action_type", "suggest"),
                })

        return suggestions

    async def _check_pending_followups(self, user_id: str) -> list[dict]:
        """Check for unresolved follow-ups from past conversations."""
        followups = []

        try:
            # Check Redis for flagged follow-ups
            key = f"agent7:followups:{user_id}"
            raw = await self.redis.redis.lrange(key, 0, 4)
            if raw:
                import json
                for item in raw:
                    data = json.loads(item) if isinstance(item, (str, bytes)) else item
                    followups.append({
                        "type": "pending_followup",
                        "confidence": 0.7,
                        "message": data.get("message", ""),
                        "created_at": data.get("created_at"),
                    })
        except Exception:
            logger.debug("No pending follow-ups for %s", user_id)

        return followups

    async def _get_entity_proactive_context(
        self, entity: str, user_id: str
    ) -> list[dict]:
        """Get proactive context about a mentioned entity (person, project, etc.)."""
        context = []
        entity_name = self._entity_name(entity)
        if not entity_name:
            return context

        try:
            if self._use_memory:
                results = await self.memory.search_user_memory(
                    user_id=user_id,
                    query=f"facts about {entity_name}",
                    limit=3,
                    include_org=True,
                )
                for mem in results:
                    memory_text = mem.get("memory", "")
                    if memory_text and entity_name.lower() in memory_text.lower():
                        context.append({
                            "type": "entity_context",
                            "confidence": mem.get("score", 0.5),
                            "message": f"About {entity_name}: {memory_text}",
                        })

                # Also check PostgreSQL for expertise data
                experts = await self.postgres.find_experts(entity_name, limit=2)
                if experts:
                    expert_names = [e.get("name") or e["user_id"] for e in experts]
                    context.append({
                        "type": "entity_context",
                        "confidence": 0.6,
                        "message": f"People knowledgeable about {entity_name}: {', '.join(expert_names)}",
                    })

            elif self.neo4j:
                # Legacy: Neo4j lookup
                person = await self.neo4j.get_person(entity_name)
                if person:
                    facts = await self.neo4j.get_facts_about_entity(entity_name, limit=3)
                    if facts:
                        fact_summaries = "; ".join(
                            f.get("summary", f.get("description", ""))
                            for f in facts[:3]
                            if f.get("summary") or f.get("description")
                        )
                        if fact_summaries:
                            context.append({
                                "type": "entity_context",
                                "confidence": 0.6,
                                "message": f"About {entity_name}: {fact_summaries}",
                            })
        except Exception:
            logger.debug("Could not fetch entity context for %s", entity_name)

        return context

    async def _get_knowledge_gaps(self, topic: str) -> list[dict]:
        """Get knowledge gaps related to a topic."""
        if self._use_memory:
            results = await self.memory.search_user_memory(
                user_id="agent7_system",
                query=f"knowledge gap about {topic}",
                memory_type="knowledge_gaps",
                limit=1,
                include_org=False,
            )
            return [
                {
                    "description": m.get("memory", ""),
                    "severity": m.get("metadata", {}).get("severity", 0.3),
                }
                for m in results
                if topic.lower() in m.get("memory", "").lower()
            ]
        elif self.neo4j:
            return await self.neo4j.get_relevant_gaps(topic, limit=1)
        return []

    async def _check_stale_context(self, topics: list[str]) -> list[dict]:
        """Check if any active topics have stale information that might need refreshing."""
        stale = []

        if self._use_memory:
            # The memory store has no per-fact staleness tracking.
            # Instead, search for knowledge gaps flagged as stale.
            for topic in topics[:3]:
                try:
                    results = await self.memory.search_user_memory(
                        user_id="agent7_system",
                        query=f"stale or outdated information about {topic}",
                        memory_type="knowledge_gaps",
                        limit=1,
                        include_org=False,
                    )
                    for m in results:
                        if "stale" in m.get("memory", "").lower() or "outdated" in m.get("memory", "").lower():
                            stale.append({
                                "type": "stale_warning",
                                "confidence": 0.4,
                                "message": f"My information about '{topic}' may be outdated. "
                                f"{m.get('memory', '')}",
                            })
                except Exception:
                    pass
        elif self.neo4j:
            for topic in topics[:3]:
                try:
                    gaps = await self.neo4j.get_relevant_gaps(topic, limit=1)
                    for gap in gaps:
                        days_old = gap.get("days_since_confirmed", 0)
                        if days_old > 30:
                            stale.append({
                                "type": "stale_warning",
                                "confidence": 0.4,
                                "message": f"My information about '{topic}' hasn't been "
                                f"confirmed in {days_old} days — it may be outdated.",
                            })
                except Exception:
                    pass

        return stale

    async def flag_followup(self, user_id: str, message: str) -> None:
        """Flag something for proactive follow-up in a future conversation."""
        import json
        key = f"agent7:followups:{user_id}"
        data = json.dumps({
            "message": message,
            "created_at": datetime.utcnow().isoformat(),
        })
        await self.redis.redis.lpush(key, data)
        # Keep max 10 follow-ups per user
        await self.redis.redis.ltrim(key, 0, 9)
        # Expire after 30 days
        await self.redis.redis.expire(key, 30 * 86400)

    async def clear_followup(self, user_id: str, message: str) -> None:
        """Clear a follow-up once it's been addressed."""
        import json
        key = f"agent7:followups:{user_id}"
        data = json.dumps({"message": message})
        await self.redis.redis.lrem(key, 1, data)

    @staticmethod
    def _entity_name(entity) -> str:
        if isinstance(entity, dict):
            return str(entity.get("value", "") or "").strip()
        return str(entity or "").strip()

    # Cap on how many entities trigger their own memory "facts about X" search.
    # Real incident (2026-07-02, when mem0 was the backend): with no filter/cap,
    # a message mentioning ~15 entities of any type (people, emails, JIRA
    # tickets, dates) fanned out into ~45-60 concurrent mem0 calls, overwhelming
    # mem0's own rate limit even with a local circuit breaker in place.
    # Non-person entities rarely have meaningful "facts" anyway — mirrors the
    # PERSON-only, capped-at-2 filter that the since-removed
    # retrieval/strategies/mem0_strategy.py used for the same reason.
    _MAX_ENTITY_CONTEXT_LOOKUPS = 5

    @classmethod
    def _person_entities(cls, session_context: WorkingMemoryState) -> list:
        return [
            entity for entity in session_context.active_entities
            if isinstance(entity, dict) and entity.get("type") == "PERSON" and entity.get("value")
        ][:cls._MAX_ENTITY_CONTEXT_LOOKUPS]

    @staticmethod
    def _normalize_confidence(value) -> float:
        if isinstance(value, (int, float)):
            return float(value)
        normalized = str(value or "").strip().lower()
        return {"high": 0.85, "medium": 0.55, "low": 0.3}.get(normalized, 0.3)

    @staticmethod
    def _is_triggered(trigger_details: dict, now: datetime) -> bool:
        """Check if a temporal pattern's trigger conditions are met."""
        day = trigger_details.get("day_of_week")
        hour_range = trigger_details.get("hour_range")

        if day is not None and now.weekday() != day:
            return False
        if hour_range and not (hour_range[0] <= now.hour <= hour_range[1]):
            return False

        return True
