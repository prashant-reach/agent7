"""Decision log — extracts and indexes organizational decisions.

Runs every 2 hours. Scans recent episodic memories and meeting notes for
decisions. Stores them in PostgreSQL and the memory store for searchability.
"""

import json
import logging
import uuid
from datetime import datetime

from agent7.engine.agent import Agent7Engine
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore

logger = logging.getLogger(__name__)

DECISION_EXTRACTION_PROMPT = """You are extracting decisions from organizational conversations and meeting notes.

A "decision" is a choice or conclusion that was explicitly agreed upon. Not a discussion, not a proposal, not a question — a final decision.

For each decision found, return:
- "summary": concise statement of what was decided (one sentence)
- "context": 1-sentence background (why it was decided)
- "decided_by": ["list of names who participated"]
- "topics": ["relevant topic tags"]
- "confidence": 0.0-1.0 (how clearly this was stated as a final decision)

Only extract clear, explicitly stated decisions. Skip:
- Proposals still under discussion
- Opinions or preferences without group agreement
- Action items (those are tracked separately)
- Vague statements ("we should probably...")

Return a valid JSON array. If no decisions found, return []."""


class DecisionLogJob:
    """Extracts and logs organizational decisions."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        agent_engine: Agent7Engine,
        memory_store=None,
    ):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine
        self.memory = memory_store

    async def run(self) -> dict:
        """Scan recent episodes and meeting notes for decisions."""
        decisions_logged = 0

        # 1. Scan recent episodic memories (last 24h)
        recent_episodes = await self.postgres.get_recent_episodes(days=1, limit=100)
        unscanned = []
        for ep in recent_episodes:
            ep_id = ep.get("episode_id", "")
            if not ep_id:
                continue
            cache_key = f"decision_scan:{ep_id}"
            if not await self.redis.cache_get(cache_key):
                unscanned.append(ep)

        if unscanned:
            # Batch episodes for extraction
            batch_size = 10
            for i in range(0, len(unscanned), batch_size):
                batch = unscanned[i:i + batch_size]
                lines = []
                for ep in batch:
                    summary = ep.get("summary", "")
                    user_id = ep.get("user_id", "")
                    if summary:
                        lines.append(f"[{user_id}] {summary[:400]}")

                if not lines:
                    continue

                context = "\n\n".join(lines)
                try:
                    decisions = await self._extract_decisions(context, "slack")
                    for d in decisions:
                        await self._save_decision(d, "slack")
                        decisions_logged += 1
                except Exception:
                    logger.exception("Decision extraction failed for episode batch")

                # Mark episodes as scanned
                for ep in batch:
                    ep_id = ep.get("episode_id", "")
                    if ep_id:
                        await self.redis.cache_set(f"decision_scan:{ep_id}", "done", ttl=86400 * 3)

        # 2. Scan recent meeting memories from the memory store
        if self.memory and self.memory.is_available:
            try:
                meeting_memories = await self.memory.search_org_memory(
                    query="decided agreed concluded approved finalized",
                    limit=20,
                )

                for mem in (meeting_memories or []):
                    mem_id = mem.get("id", "")
                    if not mem_id:
                        continue

                    cache_key = f"decision_scan_mem:{mem_id}"
                    if await self.redis.cache_get(cache_key):
                        continue

                    content = mem.get("memory", mem.get("content", ""))
                    if not content or len(content) < 30:
                        await self.redis.cache_set(cache_key, "too_short", ttl=86400)
                        continue

                    try:
                        decisions = await self._extract_decisions(content, "meeting")
                        for d in decisions:
                            source_id = mem.get("metadata", {}).get("note_id", mem.get("metadata", {}).get("file_id", mem_id))
                            d["source_id"] = source_id
                            await self._save_decision(d, "meeting")
                            decisions_logged += 1
                    except Exception:
                        logger.exception("Decision extraction failed for memory %s", mem_id)

                    await self.redis.cache_set(cache_key, "done", ttl=86400 * 7)

            except Exception:
                logger.info("Decision log: memory search failed", exc_info=True)

        logger.info("Decision log: %d decisions logged", decisions_logged)
        return {"decisions_logged": decisions_logged}

    async def _extract_decisions(self, context: str, source_type: str) -> list[dict]:
        """Use Claude to extract decisions from text."""
        result_text = (await self.agent.run_agentic_loop(
            system_prompt=DECISION_EXTRACTION_PROMPT,
            messages=[{"role": "user", "content": context[:8000]}],
            tool_schemas=[],
            max_iterations=1,
            user_id="system",
        )).text

        decisions = self._parse_json_array(result_text)
        # Filter to high-confidence decisions
        return [d for d in decisions if d.get("confidence", 0) >= 0.6 and d.get("summary")]

    async def _save_decision(self, decision: dict, source_type: str) -> None:
        """Save decision to PostgreSQL and the memory store."""
        decision_id = str(uuid.uuid4())

        decision["source_type"] = source_type
        decision.setdefault("source_id", "")
        decision.setdefault("decided_at", datetime.utcnow())

        await self.postgres.save_decision(decision_id, decision)
        logger.info("Decision log: saved — %s", decision.get("summary", "")[:80])

        # Also store in the memory store for searchability
        if self.memory and self.memory.is_available:
            topics = decision.get("topics", [])
            decided_by = decision.get("decided_by", [])

            content = f"Decision: {decision['summary']}"
            if decision.get("context"):
                content += f". Context: {decision['context']}"

            try:
                await self.memory.upsert_source_memory(
                    external_key=f"decision:{decision_id}",
                    scope="org",
                    content=content,
                    memory_type="org_knowledge",
                    metadata={
                        "type": "decision",
                        "decision_id": decision_id,
                        "topics": topics,
                        "decided_by": decided_by,
                    },
                    write_policy="best_effort",
                )
            except Exception:
                logger.debug("Decision log: memory write failed", exc_info=True)

    @staticmethod
    def _parse_json_array(text: str) -> list[dict]:
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [line for line in lines if not line.strip().startswith("```")]
            text = "\n".join(lines)
        try:
            result = json.loads(text)
            if isinstance(result, list):
                return result
            if isinstance(result, dict) and "decisions" in result:
                return result["decisions"]
            return []
        except json.JSONDecodeError:
            start = text.find("[")
            end = text.rfind("]") + 1
            if start >= 0 and end > start:
                try:
                    result = json.loads(text[start:end])
                    return result if isinstance(result, list) else []
                except json.JSONDecodeError:
                    pass
        return []
