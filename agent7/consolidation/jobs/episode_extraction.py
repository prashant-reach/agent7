"""Episode extraction job — extracts episodic memories from closed sessions.

Runs every 5 minutes. Finds sessions that have ended (no activity for >10 min)
but haven't been processed yet, and uses Claude to extract 1-5 episodic memories
from each transcript.
"""

import logging

from agent7.engines.knowledge_extractor import KnowledgeExtractor
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore

logger = logging.getLogger(__name__)

SESSION_INACTIVITY_SECONDS = 600  # 10 min = session considered closed


class EpisodeExtractionJob:
    """Extracts episodic memories from recently closed sessions."""

    def __init__(
        self,
        redis: RedisStore,
        postgres: PostgresStore,
        knowledge_extractor: KnowledgeExtractor,
        memory_store=None,
    ):
        self.redis = redis
        self.postgres = postgres
        self.extractor = knowledge_extractor
        self.memory = memory_store

    async def run(self) -> dict:
        """Find closed sessions and extract episodes."""
        processed = 0
        errors = 0

        # Get sessions that have been inactive long enough to be considered closed
        closed_sessions = await self.redis.get_expired_sessions(
            inactivity_seconds=SESSION_INACTIVITY_SECONDS
        )

        for session_info in closed_sessions:
            session_id = session_info["session_id"]
            user_id = session_info["user_id"]

            try:
                # Get the working memory (conversation turns) for this session
                working_memory = await self.redis.get_working_memory(session_id)
                if not working_memory:
                    continue

                turns = working_memory.recent_turns
                if len(turns) < 2:
                    await self.redis.mark_session_extracted(session_id)
                    continue  # Not enough conversation to extract from

                # Run knowledge extraction
                result = await self.extractor.extract_from_session(
                    session_id=session_id,
                    user_id=user_id,
                    turns=turns,
                )

                try:
                    await self._persist_session_summary(working_memory, user_id)
                except Exception:
                    logger.debug(
                        "Failed to persist session summary for %s",
                        session_id,
                        exc_info=True,
                    )

                episode_count = len(result.get("episodes", []))
                fact_count = len(result.get("facts", []))
                logger.info(
                    "Extracted %d episodes, %d facts from session %s",
                    episode_count,
                    fact_count,
                    session_id,
                )

                # Mark session as processed so we don't re-extract
                await self.redis.mark_session_extracted(session_id)
                processed += 1

            except Exception:
                logger.exception("Failed to extract from session %s", session_id)
                errors += 1

        return {"sessions_processed": processed, "errors": errors}

    async def _persist_session_summary(self, working_memory, user_id: str) -> None:
        """Write a single distilled cross-session summary when a session closes."""
        if not self.memory or not self.memory.is_available:
            return

        turns = working_memory.recent_turns[-6:]
        if len(turns) < 2:
            return

        summary_lines = ["Conversation recap:"]
        topics = [topic for topic in (working_memory.active_topics or []) if topic][:5]
        if topics:
            summary_lines.append(f"Topics: {', '.join(topics)}")

        for turn in turns:
            user_text = (turn.get("user") or "").strip()
            assistant_text = (turn.get("assistant") or "").strip()
            if user_text:
                summary_lines.append(f"User: {user_text[:220]}")
            if assistant_text:
                summary_lines.append(f"Agent 7: {assistant_text[:320]}")

        content = "\n".join(summary_lines)
        scope = (working_memory.scratchpad or {}).get("conversation_scope", "user")
        metadata = {
            "source": "conversation",
            "session_id": working_memory.session_id,
            "channel_id": (working_memory.scratchpad or {}).get("channel_id"),
            "channel_type": (working_memory.scratchpad or {}).get("channel_type", ""),
            "topics": topics,
            "turn_count": working_memory.turn_count,
            "session_closed": True,
        }
        external_key = f"conversation:{scope}:{working_memory.session_id}"

        if scope == "org":
            await self.memory.upsert_source_memory(
                external_key=external_key,
                scope="org",
                content=content,
                memory_type="conversation_context",
                metadata=metadata,
                write_policy="critical",
            )
            return

        await self.memory.upsert_source_memory(
            external_key=external_key,
            scope="user",
            user_id=user_id,
            content=content,
            memory_type="conversation_context",
            metadata=metadata,
            write_policy="critical",
        )
