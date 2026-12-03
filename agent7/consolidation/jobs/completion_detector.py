"""Completion detector — auto-closes action items when done signals are found.

Runs every 10 minutes. Scans recent episodic memories for signals that open
action items have been completed ("done", "sent it", "shipped", etc.).
Uses Claude to match signals to items. Auto-marks completed items and
sends a confirmation DM.
"""

import json
import logging
import uuid

from agent7.engine.agent import Agent7Engine
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore
from agent7.utils.identity_resolver import IdentityResolver
from agent7.utils.proactive_guardrails import is_quiet_hours

logger = logging.getLogger(__name__)

COMPLETION_CONFIRM_DAILY_LIMIT = 3
COMPLETION_CONFIRM_FAMILY_COOLDOWN_SECONDS = 24 * 3600
COMPLETION_CONFIRM_ITEM_COOLDOWN_SECONDS = 48 * 3600

COMPLETION_DETECTION_PROMPT = """You are analyzing whether action items have been completed based on recent activity.

Given a set of open action items and recent conversation summaries, determine if any items appear to have been completed.

For each item that looks completed, return a JSON object in the array:
- "item_id": the action item ID
- "completed": true
- "confidence": 0.0-1.0
- "evidence": brief explanation of what signal indicates completion

Only mark items as completed if you are highly confident (0.85+). Look for:
- Direct statements: "Done", "Sent it", "Finished the proposal", "It's shipped"
- Contextual evidence: someone sent an email about the same topic, a PR was merged
- Meeting notes saying the deliverable was reviewed or approved

If no items appear completed, return an empty array [].

Return valid JSON array only."""


class CompletionDetectorJob:
    """Auto-detects and closes completed action items."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        agent_engine: Agent7Engine,
        identity_resolver: IdentityResolver,
    ):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine
        self.resolver = identity_resolver

    async def run(self) -> dict:
        """Scan for completion signals and auto-close items."""
        from agent7.tools.mcp_servers.internal_tools import send_proactive_dm

        items_completed = 0

        open_items = await self.postgres.get_all_open_action_items(limit=100)
        if not open_items:
            return {"items_completed": 0}

        # Filter out items already checked recently (10 min cooldown)
        unchecked = []
        for item in open_items:
            item_id = item.get("item_id", "")
            cache_key = f"completion_check:{item_id}"
            if not await self.redis.cache_get(cache_key):
                unchecked.append(item)

        if not unchecked:
            return {"items_completed": 0, "note": "all items recently checked"}

        # Get recent episodes as completion signal source
        recent_episodes = await self.postgres.get_recent_episodes(days=1, limit=100)
        if not recent_episodes:
            return {"items_completed": 0, "note": "no recent episodes"}

        # Build activity context from episodes
        activity_lines = []
        for ep in recent_episodes[:50]:
            summary = ep.get("summary", "")
            user_id = ep.get("user_id", "")
            if summary:
                activity_lines.append(f"[{user_id}] {summary[:300]}")

        activity_context = "\n".join(activity_lines)
        if not activity_context.strip():
            return {"items_completed": 0, "note": "no activity context"}

        # Batch items for Claude analysis
        batch_size = 10
        for i in range(0, len(unchecked), batch_size):
            batch = unchecked[i:i + batch_size]

            # Build context
            items_text = "\n".join(
                f"- ID: {it['item_id']} | Assignee: {it.get('user_id', '?')} | "
                f"Desc: {it.get('description', '')[:150]} | Due: {it.get('due_date', 'none')}"
                for it in batch
            )

            context = (
                f"Open action items:\n{items_text}\n\n"
                f"Recent activity (last 24h):\n{activity_context[:5000]}"
            )

            try:
                result_text = (await self.agent.run_agentic_loop(
                    system_prompt=COMPLETION_DETECTION_PROMPT,
                    messages=[{"role": "user", "content": context}],
                    tool_schemas=[],
                    max_iterations=1,
                    user_id="system",
                )).text

                completions = self._parse_json_array(result_text)
                for c in completions:
                    if not c.get("completed") or c.get("confidence", 0) < 0.85:
                        continue

                    item_id = c.get("item_id", "")
                    if not item_id:
                        continue

                    # Find the original item
                    original = next((it for it in batch if it["item_id"] == item_id), None)
                    if not original:
                        continue

                    await self.postgres.mark_action_item_completed(item_id)
                    items_completed += 1
                    logger.info(
                        "Completion detector: marked item %s as completed (confidence=%.2f, evidence=%s)",
                        item_id, c.get("confidence", 0), c.get("evidence", "")[:80],
                    )

                    # Send confirmation DM
                    assignee = original.get("user_id", "")
                    slack_id = await self.resolver.resolve_name(assignee)
                    if slack_id:
                        user_info = await self.resolver.get_user_info(slack_id)
                        timezone_name = (
                            str(user_info.get("timezone", "") or "").strip()
                            if user_info else None
                        ) or None
                        if is_quiet_hours(timezone_name=timezone_name):
                            continue
                        cooldown_key = f"completion_confirm:{item_id}"
                        if (
                            await self.redis.can_send_proactive_message(
                                slack_id,
                                daily_limit=COMPLETION_CONFIRM_DAILY_LIMIT,
                                family="completion_confirm",
                                family_cooldown_seconds=COMPLETION_CONFIRM_FAMILY_COOLDOWN_SECONDS,
                            )
                            and not await self.redis.check_proactive_cooldown(
                                slack_id,
                                cooldown_key,
                                COMPLETION_CONFIRM_ITEM_COOLDOWN_SECONDS,
                            )
                        ):
                            desc = original.get("description", "")[:80]
                            await send_proactive_dm(
                                slack_id,
                                f"Looks like you completed: _{desc}_. Marked it done.",
                            )
                            await self.redis.set_proactive_cooldown(
                                slack_id,
                                cooldown_key,
                                COMPLETION_CONFIRM_ITEM_COOLDOWN_SECONDS,
                            )
                            await self.redis.record_proactive_message_sent(
                                slack_id,
                                family="completion_confirm",
                                family_cooldown_seconds=COMPLETION_CONFIRM_FAMILY_COOLDOWN_SECONDS,
                            )
                            await self.postgres.log_proactive_message(
                                message_id=str(uuid.uuid4()),
                                user_id=slack_id,
                                message_type="completion_confirm",
                                channel_id="",
                                content_summary=f"Completed: {desc}",
                            )

            except Exception:
                logger.exception("Completion detection failed for batch")

            # Mark items as checked (10 min cooldown)
            for item in batch:
                await self.redis.cache_set(f"completion_check:{item['item_id']}", "done", ttl=600)

        logger.info("Completion detector: %d items auto-completed", items_completed)
        return {"items_completed": items_completed}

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
