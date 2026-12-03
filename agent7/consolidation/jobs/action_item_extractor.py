"""Action item extractor — scans recent episodes for untracked commitments.

Runs every 10 minutes. Looks at recent episodic memories and checks
if there are action items that haven't been extracted yet. Uses Claude
to find commitments and stores them in PostgreSQL.
"""

import json
import logging
import uuid
from datetime import datetime

from agent7.engine.agent import Agent7Engine
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore
from agent7.utils.proactive_guardrails import looks_like_meeting_only_item

logger = logging.getLogger(__name__)

ACTION_ITEM_SCAN_PROMPT = """You are scanning conversation summaries for action items — tasks someone committed to do.

Look for:
- "I'll do X", "I'll send X by Friday"
- "Can you do X?" followed by agreement
- "[Person] needs to do X by [date]"
- Deadlines mentioned for deliverables

Return a JSON array of action items:
[{"assignee": "person name", "assigned_by": "person name or null", "description": "what they committed to do", "due_date": "ISO date or null", "confidence": 0.0-1.0, "source_text": "relevant quote"}]

Rules:
- Only extract clear commitments, not vague intentions.
- Confidence 0.9+ for explicit "I will do X by date" statements.
- Confidence 0.6-0.8 for implied commitments.
- Skip anything below 0.5 confidence.
- If the task clearly came from a person asking or assigning it, fill `assigned_by`.
- Return empty array [] if no action items found.

Return valid JSON only."""


class ActionItemExtractorJob:
    """Extracts action items from recent episodic memories."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        agent_engine: Agent7Engine,
    ):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine

    async def run(self) -> dict:
        """Scan recent episodes for unextracted action items."""
        items_extracted = 0
        episodes_scanned = 0

        # Get recent episodes (last 1 day)
        episodes = await self.postgres.get_recent_episodes(days=1, limit=50)
        if not episodes:
            return {"episodes_scanned": 0, "items_extracted": 0}

        # Filter to episodes not yet scanned
        unscanned = []
        for ep in episodes:
            ep_id = ep.get("episode_id", "")
            if not ep_id:
                continue
            cache_key = f"action_scan:{ep_id}"
            if not await self.redis.cache_get(cache_key):
                unscanned.append(ep)

        if not unscanned:
            return {"episodes_scanned": 0, "items_extracted": 0, "note": "all recent episodes already scanned"}

        # Batch episodes into groups for efficiency
        batch_size = 10
        for i in range(0, len(unscanned), batch_size):
            batch = unscanned[i:i + batch_size]

            # Build context
            lines = []
            for ep in batch:
                summary = ep.get("summary", "")
                user_id = ep.get("user_id", "")
                session_id = ep.get("session_id", "")
                if summary:
                    lines.append(f"[User: {user_id}, Session: {session_id}]\n{summary}")

            if not lines:
                continue

            context = "\n\n---\n\n".join(lines)

            try:
                result_text = (await self.agent.run_agentic_loop(
                    system_prompt=ACTION_ITEM_SCAN_PROMPT,
                    messages=[{"role": "user", "content": context[:10000]}],
                    tool_schemas=[],
                    max_iterations=1,
                    user_id="system",
                )).text

                items = self._parse_json_array(result_text)
                for item in items:
                    if item.get("confidence", 0) < 0.5:
                        continue

                    # Validate: skip items with empty or very short descriptions
                    description = (item.get("description") or "").strip()
                    if len(description) < 10:
                        logger.info(
                            "Action item extractor: skipping item with short/empty description: %r",
                            description[:50],
                        )
                        continue
                    if looks_like_meeting_only_item(description):
                        logger.info(
                            "Action item extractor: skipping meeting-like item: %r",
                            description[:80],
                        )
                        continue

                    assignee = (item.get("assignee") or "unknown").strip() or "unknown"
                    # Store the SLACK ID as user_id so every downstream lookup
                    # (brief, nudger, dropped-ball, completion) finds it — they
                    # all query by Slack id. Keep the extracted name for
                    # display. Unresolvable names fall back to the name so the
                    # item isn't lost. (Root fix for the 2026-07-09 bug: items
                    # were keyed by name and never matched any Slack-id query.)
                    owner = await self.postgres.resolve_name_to_slack_id(assignee) or assignee
                    assigned_by_name = (item.get("assigned_by") or "").strip()
                    assigned_by = (
                        await self.postgres.resolve_name_to_slack_id(assigned_by_name)
                        or assigned_by_name or "conversation"
                    )

                    due_date = None
                    if item.get("due_date"):
                        try:
                            due_date = datetime.fromisoformat(item["due_date"])
                        except (ValueError, TypeError):
                            pass

                    source_text = (item.get("source_text") or "").strip()

                    logger.info(
                        "Action item extractor: saving item — assignee=%s, desc=%s, confidence=%.2f",
                        assignee, description[:80], item.get("confidence", 0.6),
                    )

                    await self.postgres.save_action_item({
                        "item_id": str(uuid.uuid4()),
                        "user_id": owner,
                        "assignee_name": assignee,
                        "assigned_by": assigned_by,
                        "description": description,
                        "source_type": "slack",
                        "source_id": "",
                        "due_date": due_date,
                        "confidence": item.get("confidence", 0.6),
                        "extracted_text": source_text,
                    })
                    items_extracted += 1

            except Exception:
                logger.exception("Action item extraction failed for batch")

            # Mark episodes as scanned
            for ep in batch:
                ep_id = ep.get("episode_id", "")
                if ep_id:
                    await self.redis.cache_set(f"action_scan:{ep_id}", "done", ttl=86400 * 3)
            episodes_scanned += len(batch)

        return {"episodes_scanned": episodes_scanned, "items_extracted": items_extracted}

    @staticmethod
    def _parse_json_array(text: str) -> list[dict]:
        """Parse a JSON array from Claude's response."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines)
        try:
            result = json.loads(text)
            if isinstance(result, list):
                return result
            if isinstance(result, dict) and "action_items" in result:
                return result["action_items"]
            return []
        except json.JSONDecodeError:
            # Try to find array
            start = text.find("[")
            end = text.rfind("]") + 1
            if start >= 0 and end > start:
                try:
                    result = json.loads(text[start:end])
                    return result if isinstance(result, list) else []
                except json.JSONDecodeError:
                    pass
        return []
