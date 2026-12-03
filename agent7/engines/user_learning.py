"""User learning engine — builds and updates per-user profiles from interactions.

Supports two backends:
- Legacy: Neo4j Person nodes
- Modern: PostgreSQL user_profiles table + optional memory-store user summaries
"""

import logging
from datetime import datetime

from agent7.models.user import CommunicationStyle, UserProfile
from agent7.models.working import WorkingMemoryState
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore

logger = logging.getLogger(__name__)


class UserLearningEngine:
    """Continuously learns about each user from their interactions."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        neo4j=None,
        memory_store=None,
    ):
        self.postgres = postgres
        self.redis = redis
        self.neo4j = neo4j
        self.memory = memory_store

    async def get_or_create_profile(self, user_id: str, name: str = "") -> UserProfile:
        """Get existing profile from cache/DB or create a new one."""
        # Try Redis cache first
        cached = await self.redis.cache_get(f"user_profile:{user_id}")
        if cached:
            return UserProfile.model_validate_json(cached)

        # Try PostgreSQL
        row = await self.postgres.get_user_profile(user_id)
        if row:
            # Parse frequent_entities — may be a list, a JSON string, or None
            raw_entities = row.get("frequent_entities")
            if isinstance(raw_entities, str):
                import json
                try:
                    raw_entities = json.loads(raw_entities)
                except (json.JSONDecodeError, TypeError):
                    raw_entities = []
            frequent_entities = raw_entities if isinstance(raw_entities, list) else []

            profile = UserProfile(
                user_id=user_id,
                name=row.get("name") or user_id,
                communication_style=CommunicationStyle(
                    row.get("communication_style", "neutral")
                ),
                total_sessions=row.get("total_sessions", 0),
                avg_session_duration_minutes=row.get("avg_session_duration_minutes", 0.0),
                avg_turns_per_session=row.get("avg_turns_per_session", 0.0),
                peak_activity_hours=list(row.get("peak_activity_hours") or []),
                frequent_entities=frequent_entities,
                first_interaction=row.get("first_interaction"),
                last_interaction=row.get("last_interaction"),
            )
            await self._enrich_profile_from_identity(profile)
            # Cache for subsequent lookups
            await self.redis.cache_set(
                f"user_profile:{user_id}", profile.model_dump_json(), ttl=3600
            )
            return profile

        # Create new profile
        profile = UserProfile(user_id=user_id, name=name or user_id)
        await self._enrich_profile_from_identity(profile)
        return profile

    async def update_from_session(
        self, user_id: str, session: WorkingMemoryState
    ) -> UserProfile:
        """Update user profile after a session ends."""
        profile = await self.get_or_create_profile(user_id)

        # Update basic stats
        profile.total_sessions += 1
        profile.last_interaction = datetime.utcnow()
        if not profile.first_interaction:
            profile.first_interaction = session.started_at

        # Update average session metrics
        duration = (session.last_activity - session.started_at).total_seconds() / 60.0
        if profile.avg_session_duration_minutes == 0:
            profile.avg_session_duration_minutes = duration
        else:
            profile.avg_session_duration_minutes = (
                0.9 * profile.avg_session_duration_minutes + 0.1 * duration
            )

        if profile.avg_turns_per_session == 0:
            profile.avg_turns_per_session = float(session.turn_count)
        else:
            profile.avg_turns_per_session = (
                0.9 * profile.avg_turns_per_session + 0.1 * session.turn_count
            )

        # Infer communication style from message lengths
        if session.recent_turns:
            avg_length = sum(
                len(t.get("user", "")) for t in session.recent_turns
            ) / len(session.recent_turns)

            if avg_length < 50:
                profile.communication_style = CommunicationStyle.CONCISE
            elif avg_length > 200:
                profile.communication_style = CommunicationStyle.DETAILED

        # Update peak activity
        hour = session.started_at.hour
        if hour not in profile.peak_activity_hours:
            profile.peak_activity_hours.append(hour)
            # Keep only top 5 most frequent hours
            profile.peak_activity_hours = profile.peak_activity_hours[-5:]

        # Update frequent entities
        for entity in session.active_entities:
            self._increment_entity(profile, entity)

        # Save to PostgreSQL (always — source of truth)
        await self.postgres.upsert_user_profile({
            "user_id": profile.user_id,
            "name": profile.name,
            "communication_style": profile.communication_style.value,
            "total_sessions": profile.total_sessions,
            "avg_session_duration_minutes": profile.avg_session_duration_minutes,
            "avg_turns_per_session": profile.avg_turns_per_session,
            "peak_activity_hours": profile.peak_activity_hours,
            "frequent_entities": profile.frequent_entities,
            "first_interaction": profile.first_interaction,
            "last_interaction": profile.last_interaction,
        })

        # Also persist to the memory store for semantic retrieval of user preferences
        if self.memory and self.memory.is_available:
            top_entities = [
                e["entity"] for e in profile.frequent_entities[:5]
            ]
            cooldown_key = f"user_profile_memory_sync:{user_id}"
            if not await self.redis.cache_get(cooldown_key):
                await self.memory.upsert_source_memory(
                    external_key=f"user_profile:{user_id}",
                    scope="user",
                    user_id=user_id,
                    content=(
                        f"User {profile.name} ({user_id}): "
                        f"{profile.communication_style.value} communicator, "
                        f"{profile.total_sessions} total sessions, "
                        f"frequently discusses: "
                        f"{', '.join(top_entities) if top_entities else 'various topics'}"
                    ),
                    memory_type="user_context",
                    metadata={
                        "communication_style": profile.communication_style.value,
                        "total_sessions": profile.total_sessions,
                        "frequent_entities": top_entities,
                    },
                    write_policy="best_effort",
                )
                await self.redis.cache_set(cooldown_key, "1", ttl=600)
        elif self.neo4j:
            # Legacy: also write to Neo4j
            await self.neo4j.upsert_person(profile)

        # Update Redis cache
        await self.redis.cache_set(
            f"user_profile:{user_id}",
            profile.model_dump_json(),
            ttl=3600,
        )

        return profile

    async def build_operating_manual(
        self,
        user_id: str,
        profile: UserProfile,
    ) -> list[str]:
        """Build a compact 'how this user works' guide for personalization."""
        await self._enrich_profile_from_identity(profile)

        manual: list[str] = []

        if profile.role:
            manual.append(f"Role: {profile.role}")
        if profile.department:
            manual.append(f"Department: {profile.department}")
        if profile.timezone:
            manual.append(f"Timezone: {profile.timezone}")

        if profile.communication_style != CommunicationStyle.NEUTRAL:
            manual.append(
                f"Communication preference: usually {profile.communication_style.value.replace('_', ' ')}."
            )

        if profile.preferred_detail_level >= 0.7:
            manual.append("Prefers richer detail when the topic is important.")
        elif profile.preferred_detail_level <= 0.3:
            manual.append("Prefers concise, to-the-point answers.")

        if profile.peak_activity_hours:
            hours = ", ".join(str(hour) for hour in profile.peak_activity_hours[:4])
            manual.append(f"Often active around these hours: {hours}.")

        top_entities = [
            entity.get("entity", "")
            for entity in profile.frequent_entities[:5]
            if entity.get("entity")
        ]
        if top_entities:
            manual.append(f"Frequently works around: {', '.join(top_entities)}.")

        try:
            expertise = await self.postgres.get_user_expertise(user_id, limit=3)
            if expertise:
                expertise_topics = [
                    topic.get("topic", "")
                    for topic in expertise
                    if topic.get("topic")
                ]
                if expertise_topics:
                    manual.append(
                        f"Likely strong on: {', '.join(expertise_topics)}."
                    )
        except Exception:
            logger.debug("Could not fetch expertise for %s", user_id, exc_info=True)

        try:
            collaborators = await self.postgres.get_collaborators(user_id, limit=3)
            collaborator_names = [
                collab.get("collaborator", "")
                for collab in collaborators
                if collab.get("collaborator")
            ]
            if collaborator_names:
                manual.append(
                    f"Often collaborates with: {', '.join(collaborator_names)}."
                )
        except Exception:
            logger.debug("Could not fetch collaborators for %s", user_id, exc_info=True)

        if self.memory and self.memory.is_available:
            try:
                summary = await self.memory.get_user_summary(user_id)
                if summary:
                    manual.append(f"Long-term context: {summary[:300]}")
            except Exception:
                logger.debug("Could not fetch memory-store user summary for %s", user_id, exc_info=True)

        return manual[:8]

    async def _enrich_profile_from_identity(self, profile: UserProfile) -> None:
        """Fill in role/name/email/timezone from the Slack identity table when present."""
        try:
            identity = await self.postgres.get_user_identity(profile.user_id)
        except Exception:
            logger.debug("Could not fetch identity for %s", profile.user_id, exc_info=True)
            return

        if not identity:
            return

        if (not profile.name or profile.name == profile.user_id) and identity.get("real_name"):
            profile.name = identity["real_name"]
        if not profile.email and identity.get("email"):
            profile.email = identity["email"]
        if not profile.role and identity.get("title"):
            profile.role = identity["title"]
        if not profile.timezone and identity.get("timezone"):
            profile.timezone = identity["timezone"]
        if not profile.department and identity.get("department"):
            profile.department = identity["department"]

    @staticmethod
    def _increment_entity(profile: UserProfile, entity: dict) -> None:
        """Track frequently mentioned entities."""
        entity_name = entity.get("value", "")
        if not entity_name:
            return

        for existing in profile.frequent_entities:
            if existing.get("entity") == entity_name:
                existing["count"] = existing.get("count", 0) + 1
                return

        profile.frequent_entities.append({"entity": entity_name, "count": 1})
        # Keep top 20 entities
        profile.frequent_entities.sort(key=lambda e: e.get("count", 0), reverse=True)
        profile.frequent_entities = profile.frequent_entities[:20]
