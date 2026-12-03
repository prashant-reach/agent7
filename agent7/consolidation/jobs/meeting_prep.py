
from agent7.org import ORG_NAME

"""Meeting prep job — sends context DM 15 minutes before meetings.

Runs every 5 minutes. Checks each user's calendar for meetings starting
in the next 15 minutes, gathers relevant context (past meeting notes,
action items, attendee info), and sends a prep DM via Slack.
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone

from agent7.engine.agent import Agent7Engine
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore
from agent7.tools.registry import ToolRegistry
from agent7.utils.proactive_guardrails import parse_datetime_like

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))

PREP_PROMPT = """You are Agent 7, Chief of Staff at __ORG_NAME__. Write a quick meeting prep note.

Rules:
- 3-5 bullet points max. Short, scannable.
- Use Slack mrkdwn: *bold* for names and key items.
- No emojis. No "Here's your prep" opener. Just the content.
- Treat this as prep for an upcoming scheduled meeting. Do not imply the user missed or skipped anything.
- Include: why the meeting matters, who's attending, relevant action items, and last meeting or decision context if available.
- EXTERNAL meetings (data marked "EXTERNAL MEETING"): open with one line on
  who the external party is (from the provided company/web context only)
  and note where the email thread with them stands if provided.
- If there is an obvious decision to make, risk to watch, or missing owner, say it plainly.
- If there's an agenda or description, summarize the key points.
- End with one line on the best use of this meeting.

Return just the message text.""".replace("__ORG_NAME__", ORG_NAME)


class MeetingPrepJob:
    """Sends pre-meeting context DMs."""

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
        """Check for upcoming meetings and send prep DMs."""
        from agent7.tools.mcp_servers.internal_tools import send_proactive_dm

        preps_sent = 0
        active_users = await self._get_calendar_users()

        for user_id in active_users:
            try:
                # Get events starting in the next 15 minutes
                events = await self._get_upcoming_events(user_id)
                if not events:
                    continue

                for event in events[:3]:
                    event_id = event.get("event_id", event.get("id", ""))
                    if not event_id:
                        continue

                    # Deduplicate: only one prep per event
                    cache_key = f"meeting_prep:{user_id}:{event_id}"
                    if await self.redis.check_proactive_cooldown(user_id, cache_key, 86400):
                        continue

                    # Daily cap
                    daily_count = await self.redis.increment_daily_proactive_count(user_id)
                    if daily_count > 5:
                        break

                    # Gather context
                    context = await self._gather_meeting_context(user_id, event)
                    if not context:
                        continue

                    # Claude composes the prep
                    prep_text = (await self.agent.run_agentic_loop(
                        system_prompt=PREP_PROMPT,
                        messages=[{"role": "user", "content": context}],
                        tool_schemas=[],
                        max_iterations=1,
                        user_id=user_id,
                    )).text

                    if not prep_text or len(prep_text.strip()) < 15:
                        continue

                    summary = event.get("summary", "your meeting")
                    header = f"*Prep for {summary}:*\n\n"

                    result = await send_proactive_dm(user_id, header + prep_text.strip())
                    if result.get("ok") or result.get("channel"):
                        await self.redis.set_proactive_cooldown(user_id, cache_key, 86400)
                        await self.postgres.log_proactive_message(
                            message_id=str(uuid.uuid4()),
                            user_id=user_id,
                            message_type="meeting_prep",
                            channel_id=result.get("channel", ""),
                            content_summary=f"Prep for: {summary}",
                        )
                        preps_sent += 1

            except Exception:
                logger.exception("Meeting prep failed for user %s", user_id)

        return {"preps_sent": preps_sent}

    async def _get_calendar_users(self) -> list[str]:
        """Get user IDs from the org roster (domain-wide delegation reaches all)."""
        try:
            identities = await self.tools.postgres.get_all_user_identities()
            return [i["slack_id"] for i in identities if i.get("slack_id")]
        except Exception:
            logger.debug("Could not fetch org roster from Postgres")
        return []

    async def _get_upcoming_events(self, user_id: str) -> list[dict]:
        """Get events starting in the next 10-20 minutes."""
        now = datetime.now(IST)
        window_start = now + timedelta(minutes=10)
        window_end = now + timedelta(minutes=20)

        try:
            events_result = await self.tools.execute_tool(
                "calendar_find_events",
                {
                    "time_min": window_start.isoformat(),
                    "time_max": window_end.isoformat(),
                    "max_results": 5,
                },
                entity_id=user_id,
            )
        except Exception:
            return []

        if not events_result:
            return []

        if isinstance(events_result, list):
            raw_events = events_result
        elif isinstance(events_result, dict):
            raw_events = events_result.get("items", events_result.get("events", events_result.get("data", [])))
        else:
            raw_events = []

        filtered = []
        for event in raw_events:
            if not isinstance(event, dict):
                continue
            if str(event.get("status", "") or "").lower() == "cancelled":
                continue
            attendee_status = ""
            for attendee in event.get("attendees", []) or []:
                if isinstance(attendee, dict) and attendee.get("self"):
                    attendee_status = str(attendee.get("responseStatus", "") or "").lower()
                    break
            if attendee_status == "declined":
                continue

            start_raw = event.get("start", {})
            end_raw = event.get("end", {})
            start_value = start_raw.get("dateTime", start_raw.get("date", "")) if isinstance(start_raw, dict) else str(start_raw)
            end_value = end_raw.get("dateTime", end_raw.get("date", "")) if isinstance(end_raw, dict) else str(end_raw)
            start_dt = parse_datetime_like(start_value)
            end_dt = parse_datetime_like(end_value)
            if not start_dt or not end_dt or end_dt <= start_dt:
                continue
            if isinstance(start_raw, dict) and not start_raw.get("dateTime"):
                continue
            start_ist = start_dt.astimezone(IST)
            if window_start <= start_ist <= window_end:
                filtered.append(event)

        return filtered

    async def _gather_meeting_context(self, user_id: str, event: dict) -> str:
        """Gather relevant context for a meeting."""
        parts = []
        summary = event.get("summary", "Untitled meeting")
        description = event.get("description", "")
        attendees = event.get("attendees", [])
        attendee_names = self._extract_attendee_names(attendees)

        parts.append(f"Meeting: {summary}")
        if description:
            parts.append(f"Description/Agenda: {description[:500]}")

        # Format attendees
        if attendee_names:
            parts.append(f"Attendees: {', '.join(attendee_names[:10])}")

        # External meeting? Add who-they-are + email-thread state — the
        # highest-value prep for VC/partner/vendor calls (2026-07-21 ask).
        external = self._external_emails(attendees)
        if external:
            parts.append("EXTERNAL MEETING with: " + ", ".join(sorted(external)[:5]))
            domain = sorted(external)[0].split("@")[-1]
            try:
                web = await self.tools.execute_tool(
                    "web_search",
                    {"query": f"{domain} company what they do recent news"},
                )
                if web:
                    parts.append(f"Company/web context for {domain}:\n{str(web)[:900]}")
            except Exception:
                logger.debug("prep: web context failed for %s", domain)
            try:
                addr_query = " OR ".join(
                    f"from:{e} OR to:{e}" for e in sorted(external)[:3]
                )
                mails = await self.tools.execute_tool(
                    "gmail_fetch_emails",
                    {"query": f"({addr_query}) newer_than:30d", "max_results": 5},
                    entity_id=user_id,
                )
                msgs = mails.get("messages", []) if isinstance(mails, dict) else []
                if msgs:
                    lines = ["Recent email thread with them:"]
                    for m in msgs[:4]:
                        lines.append(
                            f"- {str(m.get('date', ''))[:16]} {m.get('from', '')[:40]}: "
                            f"{m.get('subject', '')[:60]} — {m.get('snippet', '')[:100]}"
                        )
                    parts.append("\n".join(lines))
            except Exception:
                logger.debug("prep: email recap failed", exc_info=True)

        attendee_context = await self._build_attendee_context(attendees)
        if attendee_context:
            parts.append(attendee_context)

        # Get action items involving these attendees
        try:
            open_items = await self.postgres.get_open_action_items(user_id)
            if open_items:
                relevant = [
                    item for item in open_items
                    if self._item_matches_meeting(item, summary, attendee_names)
                ][:5]
                if relevant:
                    lines = ["Related open action items:"]
                    for item in relevant:
                        lines.append(f"- {item.get('description', '')} (assigned to {item.get('user_id', '')})")
                    parts.append("\n".join(lines))
        except Exception:
            pass

        try:
            recent_decisions = await self.postgres.get_recent_decisions(days=14)
            matching_decisions = [
                decision for decision in recent_decisions
                if self._decision_matches_meeting(decision, summary, attendee_names)
            ][:4]
            if matching_decisions:
                lines = ["Recent decisions tied to this meeting:"]
                for decision in matching_decisions:
                    lines.append(f"- {decision.get('summary', '')}")
                parts.append("\n".join(lines))
        except Exception:
            pass

        # Search the memory store for related context
        if self.memory and self.memory.is_available:
            try:
                memories = await self.memory.search_user_memory(
                    user_id=user_id,
                    query=f"{summary} {' '.join(attendee_names[:4])} meeting context decisions action items",
                    limit=5,
                )
                if memories:
                    lines = ["Related context from previous interactions:"]
                    for mem in memories[:5]:
                        content = mem.get("memory", mem.get("content", ""))
                        if content:
                            lines.append(f"- {content[:150]}")
                    parts.append("\n".join(lines))
            except Exception:
                pass

        if len(parts) <= 1:
            return ""

        return "Write a meeting prep note based on this data:\n\n" + "\n\n".join(parts)

    @staticmethod
    def _external_emails(attendees: list, org_domain: str = "example.com") -> set[str]:
        """Attendee addresses outside the org (excluding resources/rooms)."""
        out: set[str] = set()
        for attendee in attendees or []:
            if not isinstance(attendee, dict) or attendee.get("resource"):
                continue
            email = str(attendee.get("email", "")).lower()
            if email and "@" in email and not email.endswith("@" + org_domain) \
                    and not email.endswith("resource.calendar.google.com"):
                out.add(email)
        return out

    @staticmethod
    def _extract_attendee_names(attendees: list) -> list[str]:
        names: list[str] = []
        for attendee in attendees:
            if isinstance(attendee, dict):
                name = attendee.get("displayName") or attendee.get("email") or ""
            else:
                name = str(attendee or "")
            if name:
                names.append(name)
        return names

    async def _build_attendee_context(self, attendees: list) -> str:
        lines = []
        for attendee in attendees[:6]:
            if not isinstance(attendee, dict):
                continue
            email = str(attendee.get("email", "") or "").strip().lower()
            display_name = attendee.get("displayName") or email
            if not email:
                continue
            try:
                slack_id = await self.postgres.find_identity_by_email(email)
                if not slack_id:
                    continue
                identity = await self.postgres.get_user_identity(slack_id)
                if not identity:
                    continue
                title = identity.get("title", "")
                if title:
                    lines.append(f"- {display_name}: {title}")
            except Exception:
                continue

        if not lines:
            return ""
        return "Who is in the room:\n" + "\n".join(lines)

    @staticmethod
    def _item_matches_meeting(item: dict, summary: str, attendee_names: list[str]) -> bool:
        haystack = " ".join(
            [
                summary.lower(),
                str(item.get("description", "") or "").lower(),
                str(item.get("user_id", "") or "").lower(),
            ]
        )
        keywords = [word.lower() for word in summary.split() if len(word) > 3]
        attendee_keywords = [
            name.lower().split("@")[0].split()[0]
            for name in attendee_names
            if name
        ]
        return any(keyword in haystack for keyword in keywords + attendee_keywords)

    @staticmethod
    def _decision_matches_meeting(decision: dict, summary: str, attendee_names: list[str]) -> bool:
        haystack = " ".join(
            [
                str(decision.get("summary", "") or "").lower(),
                str(decision.get("context", "") or "").lower(),
            ]
        )
        keywords = [word.lower() for word in summary.split() if len(word) > 3]
        attendee_keywords = [
            name.lower().split("@")[0].split()[0]
            for name in attendee_names
            if name
        ]
        return any(keyword in haystack for keyword in keywords + attendee_keywords)
