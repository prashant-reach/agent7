
from agent7.org import ORG_NAME

"""Weekly digest — Friday summary of the week's key events.

Runs Fridays at 5 PM IST (30 11 * * 5 UTC). Compiles the week's key
decisions, completed/open action items, and next week preview.
Sends a digest DM to each active user.
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone

from agent7.engine.agent import Agent7Engine
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore
from agent7.tools.registry import ToolRegistry
from agent7.utils.proactive_guardrails import format_local_datetime, looks_like_meeting_only_item

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))

DIGEST_PROMPT = """You are Agent 7, Chief of Staff at __ORG_NAME__. Write a concise end-of-week digest.

CRITICAL RULE: Only include information that is explicitly present in the data provided below.
Do NOT invent, infer, or add anything not directly in the data. If a section has no data, skip it entirely.
If the data is sparse, write a short honest summary. Never make up meetings, decisions, or action items.

Style rules:
- Write like Paul Graham. Short sentences. Clear thinking.
- Use Slack mrkdwn: *bold* for names, dates, key items.
- No emojis. No exclamation marks. No "Happy Friday!" or "Great week!"
- No markdown headers (##). Bold section labels instead.

Structure (ONLY include a section if there is actual data for it below):
- *This week* — decisions or milestones from the data below only
- *Still open* — action items listed in the data below only
- *Next week* — meetings listed in the data below only

Keep it under 15 lines total. A busy person should scan this in 20 seconds.
If there is very little data, one or two lines is fine. Do not pad.

Return just the message text.""".replace("__ORG_NAME__", ORG_NAME)


class WeeklyDigestJob:
    """Sends weekly digest to active users on Friday evening."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        agent_engine: Agent7Engine,
        tool_registry: ToolRegistry,
        memory_store=None,
    ):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine
        self.tools = tool_registry
        self.memory = memory_store

    async def run(self) -> dict:
        """Send weekly digests to all active users."""
        from agent7.tools.mcp_servers.internal_tools import send_proactive_dm

        digests_sent = 0
        active_users = await self._get_active_users()

        for user_id in active_users:
            try:
                # One digest per user per week
                if await self.redis.check_proactive_cooldown(user_id, "weekly_digest", 86400 * 6):
                    continue

                context, data_points = await self._gather_week_context(user_id)
                if not context.strip():
                    logger.info("Weekly digest: no context for %s, skipping", user_id)
                    continue

                # Require at least 2 real data points before sending
                # (prevents hallucination from sending with only one sparse source)
                if data_points < 2:
                    logger.info(
                        "Weekly digest: only %d data point(s) for %s, skipping to avoid hallucination",
                        data_points, user_id,
                    )
                    continue

                digest = (await self.agent.run_agentic_loop(
                    system_prompt=DIGEST_PROMPT,
                    messages=[{"role": "user", "content": context}],
                    tool_schemas=[],
                    max_iterations=1,
                    user_id=user_id,
                )).text

                if not digest or len(digest.strip()) < 20:
                    continue

                result = await send_proactive_dm(user_id, digest.strip())
                if result.get("ok") or result.get("channel"):
                    await self.redis.set_proactive_cooldown(user_id, "weekly_digest", 86400 * 6)
                    await self.postgres.log_proactive_message(
                        message_id=str(uuid.uuid4()),
                        user_id=user_id,
                        message_type="weekly_digest",
                        channel_id=result.get("channel", ""),
                        content_summary=digest[:200],
                    )
                    digests_sent += 1

            except Exception:
                logger.exception("Weekly digest failed for user %s", user_id)

        return {"digests_sent": digests_sent}

    async def _get_active_users(self) -> list[str]:
        """Get users from the org roster (domain-wide delegation reaches all)."""
        try:
            identities = await self.tools.postgres.get_all_user_identities()
            return [i["slack_id"] for i in identities if i.get("slack_id")]
        except Exception:
            logger.debug("Could not fetch org roster from Postgres")
        return []

    async def _gather_week_context(self, user_id: str) -> tuple[str, int]:
        """Gather this week's data for the digest.

        Returns (context_string, data_points_count).
        data_points_count is the number of sections with real data — used to
        decide whether we have enough to send without hallucinating.
        """
        parts = []
        data_points = 0

        # 1. Important episodes from the past week (memory store with PostgreSQL fallback)
        memories_found = False
        if self.memory and self.memory.is_available:
            try:
                memories = await self.memory.search_user_memory(
                    user_id=user_id,
                    query="decisions milestones important this week",
                    limit=10,
                )
                if memories:
                    lines = ["Key events/decisions this week (from memory):"]
                    for mem in memories[:10]:
                        content = mem.get("memory", mem.get("content", ""))
                        if content:
                            lines.append(f"- {content[:400]}")
                    if len(lines) > 1:
                        parts.append("\n".join(lines))
                        data_points += 1
                        memories_found = True
            except Exception:
                pass

        # Fallback: PostgreSQL episodic memories when the memory store is unavailable
        if not memories_found:
            try:
                week_ago = datetime.now(IST) - timedelta(days=7)
                episodes = await self.postgres.get_recent_episodes(
                    user_id=user_id, since=week_ago, limit=10
                )
                if episodes:
                    lines = ["Key conversations this week (from episode history):"]
                    for ep in episodes[:8]:
                        summary = ep.get("summary", "")
                        if summary and len(summary) > 20:
                            lines.append(f"- {summary[:400]}")
                    if len(lines) > 1:
                        parts.append("\n".join(lines))
                        data_points += 1
            except Exception:
                pass

        # 2. Action items — only include items with meaningful descriptions
        try:
            open_items = await self.postgres.get_open_action_items(user_id)
            # Filter out low-confidence items (likely hallucinated by quick regex extractor)
            real_items = [
                item for item in (open_items or [])
                if item.get("confidence", 0) >= 0.6
                and len(item.get("description", "")) > 15
                and not looks_like_meeting_only_item(item.get("description", ""))
            ]
            if real_items:
                lines = ["Open action items:"]
                for item in real_items[:8]:
                    due = (
                        f" (due {format_local_datetime(item['due_date'], include_day=False)})"
                        if item.get("due_date") else ""
                    )
                    lines.append(f"- {item.get('description', '')}{due}")
                parts.append("\n".join(lines))
                data_points += 1
        except Exception:
            pass

        # 3. Next week's calendar — only if API returns real events
        try:
            now = datetime.now(IST)
            days_until_monday = (7 - now.weekday()) % 7
            if days_until_monday == 0:
                days_until_monday = 7
            next_monday = (now + timedelta(days=days_until_monday)).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            next_friday = next_monday + timedelta(days=5)

            events_result = None
            try:
                events_result = await self.tools.execute_tool(
                    "calendar_find_events",
                    {"time_min": next_monday.isoformat(), "time_max": next_friday.isoformat(), "max_results": 15},
                    entity_id=user_id,
                )
            except Exception:
                events_result = None

            events = []
            if events_result:
                events = events_result if isinstance(events_result, list) else (
                    events_result.get("items", events_result.get("data", []))
                    if isinstance(events_result, dict) else []
                )
            if events:
                lines = ["Next week's meetings:"]
                for ev in events[:8]:
                    if isinstance(ev, dict):
                        if str(ev.get("status", "") or "").lower() == "cancelled":
                            continue
                        summary = ev.get("summary", "Untitled")
                        start = ev.get("start", {})
                        start_value = start.get("dateTime", start.get("date", "")) if isinstance(start, dict) else str(start)
                        time_str = format_local_datetime(start_value, include_day=True, include_date=True)
                        lines.append(f"- {time_str}: {summary}")
                if len(lines) > 1:
                    parts.append("\n".join(lines))
                    data_points += 1
        except Exception:
            pass

        if not parts:
            return "", 0

        context = (
            f"Write a Friday end-of-week digest for user {user_id}. "
            f"Use ONLY the data below. Do not add or infer anything else.\n\n"
            + "\n\n".join(parts)
        )
        return context, data_points
