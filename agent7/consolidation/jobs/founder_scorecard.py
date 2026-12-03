"""Founder scorecard — one Monday-morning DM with the whole company pulse.

Requested 2026-07-21 (Alex). Every Monday 9:00 IST, the founder gets a
single scannable DM assembled from sources Agent 7 already owns:
- shipped last week      (GitHub PR/commit stats + contributors)
- decisions made         (decision log)
- action-item follow-through  (created vs completed, who's carrying open ones)
- meetings recorded      (tl;dv)
- AWS spend              (Cost Explorer via the aws_cost_report tool)
- the week ahead         (the founder's calendar)

Numbers are gathered deterministically; the model only words the message
(same doctrine as the changelog/news jobs — prose from the model, facts
from code).
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta, timezone

from agent7.org import ORG_NAME

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))

SCORECARD_PROMPT = """You are Agent 7, Chief of Staff at __ORG_NAME__.
Write the founder's Monday-morning scorecard.

CRITICAL: Only use information explicitly present in the data below. Never
invent numbers, meetings, or names. Skip any section with no data.

Style:
- Slack mrkdwn. *Bold* section labels, no markdown headers, no emojis
  except a single :bar_chart: in the title line.
- Short lines. A founder should scan this in 30 seconds.
- Lead with the single most important fact of the week (your judgment,
  from the data only).
- Sections in this order when data exists: Shipped, Decisions,
  Follow-through, Meetings, Spend, This week.
- For follow-through, name who is carrying the most open items.
- End with one sharp sentence: the thing most worth the founder's
  attention this week (from the data only).

Return just the message text.""".replace("__ORG_NAME__", ORG_NAME)


class FounderScorecardJob:
    def __init__(
        self,
        postgres,
        redis,
        agent_engine,
        tool_registry,
        github_stats=None,
        tldv_client=None,
        recipient_email: str = "",
    ):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine
        self.tools = tool_registry
        self.github = github_stats
        self.tldv = tldv_client
        self.recipient_email = (recipient_email or "").strip().lower()

    async def run(self) -> dict:
        from agent7.tools.mcp_servers.internal_tools import send_proactive_dm

        if not self.recipient_email:
            return {"error": "not_configured", "sent": False}
        from agent7.utils.slack_identity import resolve_to_slack_id

        slack_id = await resolve_to_slack_id(self.postgres, self.recipient_email)
        if not slack_id:
            logger.warning("Scorecard: no Slack identity for %s", self.recipient_email)
            return {"error": "recipient_not_found", "sent": False}

        sections = await self._gather()
        if not sections:
            return {"sent": False, "note": "no data"}

        text = (await self.agent.run_agentic_loop(
            system_prompt=SCORECARD_PROMPT,
            messages=[{"role": "user", "content": "\n\n".join(sections)}],
            tool_schemas=[],
            max_iterations=1,
            user_id=slack_id,
        )).text
        if not text or len(text.strip()) < 40:
            return {"sent": False, "note": "empty compose"}

        result = await send_proactive_dm(slack_id, text.strip())
        sent = bool(result.get("ok") or result.get("channel"))
        if sent:
            await self.postgres.log_proactive_message(
                message_id=str(uuid.uuid4()),
                user_id=slack_id,
                message_type="founder_scorecard",
                channel_id=result.get("channel", ""),
                content_summary=text[:200],
            )
        logger.info("Founder scorecard sent=%s (%d sections)", sent, len(sections))
        return {"sent": sent, "sections": len(sections)}

    async def _gather(self) -> list[str]:
        sections: list[str] = []

        # Shipped (GitHub)
        try:
            if self.github:
                stats = await self.github.weekly_stats(days=7)
                if stats:
                    sections.append(f"GitHub last 7 days (deterministic):\n{stats}")
        except Exception:
            logger.debug("scorecard: github stats failed", exc_info=True)

        # Decisions
        try:
            decisions = await self.postgres.get_recent_decisions(7)
            if decisions:
                lines = [f"- {d.get('summary', '')} ({str(d.get('decided_at') or '')[:10]})"
                         for d in decisions[:10]]
                sections.append("Decisions logged last 7 days:\n" + "\n".join(lines))
        except Exception:
            logger.debug("scorecard: decisions failed", exc_info=True)

        # Action-item follow-through
        try:
            stats = await self.postgres.get_action_item_week_stats(days=7)
            if stats:
                lines = [
                    f"created last 7d: {stats.get('created', 0)}",
                    f"completed last 7d: {stats.get('completed', 0)}",
                    f"open total: {stats.get('open_total', 0)}",
                ]
                for owner in stats.get("open_by_owner", [])[:5]:
                    lines.append(
                        f"open for {owner.get('name') or owner.get('user_id')}: "
                        f"{owner.get('count')}"
                    )
                sections.append("Action-item follow-through:\n" + "\n".join(lines))
        except Exception:
            logger.debug("scorecard: item stats failed", exc_info=True)

        # Meetings recorded (tl;dv)
        try:
            if self.tldv and self.tldv.is_configured:
                week_ago = (datetime.now(UTC) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
                meetings = await self.tldv.list_meetings(from_iso=week_ago)
                if meetings:
                    titles = ", ".join(m["name"][:40] for m in meetings[:8])
                    sections.append(
                        f"Meetings recorded last 7 days: {len(meetings)} ({titles})"
                    )
        except Exception:
            logger.debug("scorecard: tldv failed", exc_info=True)

        # Spend (AWS Cost Explorer via the existing tool)
        try:
            cost = await self.tools.execute_tool("aws_cost_report", {"days": 7})
            if cost and "Error" not in str(cost)[:20]:
                sections.append(f"AWS spend last 7 days (deterministic):\n{str(cost)[:1200]}")
        except Exception:
            logger.debug("scorecard: cost failed", exc_info=True)

        # Week ahead (founder's calendar)
        try:
            from agent7.utils.slack_identity import resolve_to_slack_id

            slack_id = await resolve_to_slack_id(self.postgres, self.recipient_email)
            now = datetime.now(IST)
            events = await self.tools.execute_tool(
                "calendar_find_events",
                {"time_min": now.isoformat(),
                 "time_max": (now + timedelta(days=7)).isoformat(),
                 "max_results": 15},
                entity_id=slack_id,
            )
            raw = events.get("events", []) if isinstance(events, dict) else []
            lines = []
            for e in raw[:12]:
                if not isinstance(e, dict) or e.get("status") == "cancelled":
                    continue
                start = e.get("start", {})
                when = (start.get("dateTime", start.get("date", ""))
                        if isinstance(start, dict) else "")
                lines.append(f"- {e.get('summary', 'Untitled')} ({str(when)[:16]})")
            if lines:
                sections.append("Founder's week ahead:\n" + "\n".join(lines))
        except Exception:
            logger.debug("scorecard: calendar failed", exc_info=True)

        return sections
