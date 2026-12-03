
from agent7.org import ORG_NAME

"""Morning briefing job — daily DM to each active user.

Runs every day at 9:30 AM IST (0 4 * * * UTC). Compiles today's calendar,
important unread email, this week's goals and follow-through, and sends a
natural Chief of Staff style briefing via Slack DM.
"""

import logging
import re
import uuid
from datetime import datetime, timedelta, timezone

from agent7.engine.agent import Agent7Engine
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore
from agent7.tools.registry import ToolRegistry
from agent7.utils.proactive_guardrails import (
    format_local_datetime,
    looks_like_meeting_only_item,
    parse_datetime_like,
)

logger = logging.getLogger(__name__)


def _as_dict(result) -> dict:
    """ToolRegistry.execute_tool stringifies results — turn one back into a
    dict. Handles both an actual dict and its repr (str). Empty dict on
    anything else."""
    if isinstance(result, dict):
        return result
    if isinstance(result, str) and result.lstrip().startswith("{"):
        import ast

        try:
            parsed = ast.literal_eval(result)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, SyntaxError):
            return {}
    return {}

# Anti-double-brief cooldown. MUST be comfortably shorter than the 24h run
# cadence, or it races its own expiry: a 24h (86400s) cooldown stamped at
# 04:01 UTC yesterday was still active when today's run fired at 04:00 UTC,
# so everyone briefed yesterday got skipped (real incident 2026-07-09 —
# only 1 of 7 briefed). 20h prevents a same-morning double-send while always
# expiring well before the next day's run.
_BRIEF_COOLDOWN_SECONDS = 20 * 3600

# Google Calendar sends invite/RSVP emails that Gmail flags "important" — they
# have these subject prefixes. They are NOT inbox items needing attention, so
# they're dropped from the brief's Inbox (real junk brief 2026-07-09: five
# "updated invite / accepted" lines).
_CAL_NOTICE_RE = re.compile(
    r"^\s*(invitation|updated invitation|accepted|declined|tentative(?:ly)?"
    r"|canceled|cancelled|canceled event|new time proposed|note|re:\s*invitation)"
    r"\b|(@ \w+ \d| via google calendar)",
    re.IGNORECASE,
)

IST = timezone(timedelta(hours=5, minutes=30))

BRIEFING_PROMPT = """You are Agent 7, Chief of Staff at __ORG_NAME__. Write a morning briefing for a team member.

CRITICAL RULE: Only include information explicitly present in the data provided below.
Do NOT invent meetings, action items, or context not in the data. If a section has no data, skip it.
If the data is sparse, be honest about it — one or two lines is fine.
Never say the user missed, skipped, or rescheduled a meeting unless the data explicitly says that.
Calendar data shows scheduled time, not attendance.

QUALITY BAR — this is a Chief of Staff briefing, not a data dump:
- Every line must be worth a busy person's attention. If a line isn't
  useful, DELETE it. A short brief beats a padded one.
- NEVER include calendar invite/RSVP notifications ("accepted", "declined",
  "updated invite", "no reply needed"). Those are noise, not inbox.
- NEVER write filler like "Reply not stated", "No reply needed", "Status
  unknown". If you don't know, say nothing.
- Deduplicate ruthlessly. If two lines say the same thing, keep one. Never
  repeat a fact.
- Context-free scraps ("Meeting time changed from 4 to 2 PM" — which
  meeting? whose?) are useless — drop them unless you can say what they
  refer to from the data.

Style rules:
- Write like Paul Graham. Short sentences. Clear thinking. No fluff.
- Use Slack mrkdwn: *bold* (single asterisk), _italic_, bullet points.
- No emojis. No exclamation marks. No "Good morning!" or "Here's your briefing."
- No markdown headers (##). Bold section labels instead.
- A busy person should get everything that matters in 10 seconds.

Structure (ONLY include a section if it has genuinely useful data):
- *Today* — real meetings from the calendar (skip all-day noise, declined events)
- *Inbox* — genuine unread emails needing attention: who + what, one line
  each. If the only "emails" are calendar notifications, OMIT this section
  entirely.
- *This week* — the week's goals and due-this-week items
- *Your follow-through* — action items, overdue replies, owners to chase
- *Worth knowing* — real context/decisions (deduped, with enough detail to
  be meaningful)
- *Watch-outs* — blockers, overdue items, risks

If after filtering there's little to say, a two-line brief is perfect — do
not pad. End with one line on what to do first. No sign-off.""".replace("__ORG_NAME__", ORG_NAME)


class MorningBriefingJob:
    """Sends daily morning briefings to active users."""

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
        """Send morning briefings to all active users."""
        from agent7.tools.mcp_servers.internal_tools import send_proactive_dm

        users_briefed = 0
        active_users = await self._get_active_users()
        logger.info("Morning briefing: found %d active users", len(active_users))

        if not active_users:
            logger.info("Morning briefing: no active users found, skipping")
            return {"users_briefed": 0, "note": "no active users"}

        for user_id in active_users:
            try:
                # Rate limit: one briefing per user per 24h
                if await self.redis.check_proactive_cooldown(user_id, "morning_briefing", _BRIEF_COOLDOWN_SECONDS):
                    logger.info("Morning briefing: skipping %s (cooldown active)", user_id)
                    continue

                # Daily cap: max 5 proactive messages per user per day
                daily_count = await self.redis.increment_daily_proactive_count(user_id)
                if daily_count > 5:
                    continue

                # Gather context
                context, data_points = await self._gather_briefing_context(user_id)
                if not context.strip():
                    logger.info("Morning briefing: no context for %s, skipping", user_id)
                    continue

                # Need at least one real data source to avoid hallucinated briefings
                if data_points < 1:
                    logger.info(
                        "Morning briefing: no real data for %s (data_points=%d), skipping",
                        user_id, data_points,
                    )
                    continue

                logger.info("Morning briefing: composing briefing for %s", user_id)

                # Use Claude to compose the briefing
                briefing = (await self.agent.run_agentic_loop(
                    system_prompt=BRIEFING_PROMPT,
                    messages=[{"role": "user", "content": context}],
                    tool_schemas=[],
                    max_iterations=1,
                    user_id=user_id,
                )).text

                if not briefing or len(briefing.strip()) < 20:
                    logger.info("Morning briefing: Claude returned empty briefing for %s", user_id)
                    continue

                # Send DM
                result = await send_proactive_dm(user_id, briefing.strip())
                if result.get("ok") or result.get("channel"):
                    await self.redis.set_proactive_cooldown(user_id, "morning_briefing", _BRIEF_COOLDOWN_SECONDS)
                    await self.postgres.log_proactive_message(
                        message_id=str(uuid.uuid4()),
                        user_id=user_id,
                        message_type="morning_briefing",
                        channel_id=result.get("channel", ""),
                        content_summary=briefing[:200],
                    )
                    users_briefed += 1
                    logger.info("Morning briefing: sent to %s", user_id)
                else:
                    logger.warning(
                        "Morning briefing: DM send failed for %s: %s",
                        user_id, result.get("error", "unknown"),
                    )

            except Exception:
                logger.exception("Morning briefing failed for user %s", user_id)

        return {"users_briefed": users_briefed}

    async def _get_active_users(self) -> list[str]:
        """Get users from the org roster (domain-wide delegation reaches all)."""
        users = set()
        try:
            identities = await self.tools.postgres.get_all_user_identities()
            for i in identities:
                slack_id = i.get("slack_id")
                if slack_id:
                    users.add(slack_id)
        except Exception:
            logger.warning("Could not fetch org roster for active users", exc_info=True)
        return list(users)

    async def _gather_briefing_context(self, user_id: str) -> tuple[str, int]:
        """Gather calendar, action items, and recent context for one user.

        Returns (context_string, data_points_count).
        """
        parts = []
        data_points = 0
        identity = await self.postgres.get_user_identity(user_id) or {}
        timezone_name = identity.get("timezone")
        # Action items / goals are stored keyed by the person's NAME (the
        # extractor pulls it from conversation), not their Slack id — so a
        # brief looked up by Slack id found nothing (found 2026-07-09: 22 items
        # in the system, 0 ever shown). Query by every identifier we have.
        id_variants = {
            v for v in (
                user_id,
                (identity.get("real_name") or "").strip(),
                (identity.get("display_name") or "").strip(),
            ) if v
        }

        async def open_items_for_user() -> list[dict]:
            merged: dict[str, dict] = {}
            for ident in id_variants:
                try:
                    for it in await self.postgres.get_open_action_items(ident) or []:
                        merged[str(it.get("item_id", id(it)))] = it
                except Exception:
                    logger.debug("action item lookup failed for %r", ident, exc_info=True)
            return list(merged.values())

        # 1. Today's calendar
        try:
            now = datetime.now(IST)
            today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            today_end = today_start + timedelta(days=1)

            events_result = await self.tools.execute_tool(
                "calendar_find_events",
                {"time_min": today_start.isoformat(), "time_max": today_end.isoformat(), "max_results": 15},
                entity_id=user_id,
            )
            if events_result:
                # execute_tool returns a STRINGIFIED dict; calendar_find_events
                # returns {"now_ist", "events", "count"}. The old parse looked
                # for a dict with "items"/"data" and silently got [] every time
                # — which is why briefs showed no meetings (real bug found
                # 2026-07-09: Alex had an 11 AM meeting, brief showed
                # nothing).
                if isinstance(events_result, list):
                    events = events_result
                else:
                    parsed = _as_dict(events_result)
                    events = parsed.get("events", parsed.get("items", parsed.get("data", []))) or []
                if events:
                    lines = ["Today's calendar:"]
                    for ev in events[:10]:
                        if isinstance(ev, dict):
                            if str(ev.get("status", "") or "").lower() == "cancelled":
                                continue
                            summary = ev.get("summary", "Untitled")
                            start = ev.get("start", {})
                            if isinstance(start, dict):
                                start_value = start.get("dateTime", start.get("date", ""))
                            else:
                                start_value = str(start)

                            attendee_status = ""
                            for attendee in ev.get("attendees", []) or []:
                                if isinstance(attendee, dict) and attendee.get("self"):
                                    attendee_status = str(attendee.get("responseStatus", "") or "").lower()
                                    break
                            if attendee_status == "declined":
                                continue

                            start_dt = parse_datetime_like(start_value)
                            if start_dt and (
                                start_dt.hour == 0 and start_dt.minute == 0
                                and isinstance(start, dict) and not start.get("dateTime")
                            ):
                                continue

                            time_str = format_local_datetime(
                                start_value,
                                timezone_name=timezone_name,
                                include_date=False,
                                include_day=False,
                            )
                            lines.append(f"- {time_str}: {summary}")
                    if len(lines) == 1:
                        lines = []
                    if lines:
                        parts.append("\n".join(lines))
                        data_points += 1
        except Exception:
            logger.info("Could not fetch calendar for briefing for %s", user_id, exc_info=True)

        # 1b. Important unread email (native Gmail via domain-wide delegation)
        try:
            # NOT is:important — Gmail rarely auto-flags real mail important, so
            # that filter returned nothing (found 2026-07-09: a real "VC Setup"
            # email from a colleague was invisible). Instead: recent unread,
            # minus bulk/automated noise (promotions, social, no-reply senders,
            # calendar invites).
            emails_result = await self.tools.execute_tool(
                "gmail_fetch_emails",
                {"query": (
                    "is:unread newer_than:2d "
                    "-category:promotions -category:social -category:forums "
                    "-from:calendar-notification@google.com "
                    "-from:no-reply -from:noreply -from:notifications "
                    '-subject:(invitation OR accepted OR declined OR canceled OR tentative)'
                ), "max_results": 10},
                entity_id=user_id,
            )
            messages = _as_dict(emails_result).get("messages", []) or []
            if messages:
                lines = ["Important unread email (last 24h) — real emails only, NOT calendar invites:"]
                seen_subjects: set[str] = set()
                for msg in messages[:8]:
                    if not isinstance(msg, dict):
                        continue
                    subject = str(msg.get("subject", "")).strip()
                    # Belt-and-suspenders: the query excludes calendar mail, but
                    # some slip through as forwards/replies — drop by subject.
                    if _CAL_NOTICE_RE.search(subject):
                        continue
                    key = subject.lower()[:60]
                    if key in seen_subjects:
                        continue
                    seen_subjects.add(key)
                    sender = str(msg.get("from", ""))[:60]
                    snippet = str(msg.get("snippet", ""))[:120]
                    lines.append(f"- From {sender}: {subject[:90]} — {snippet}")
                if len(lines) > 1:
                    parts.append("\n".join(lines))
                    data_points += 1
        except Exception:
            logger.info("Could not fetch inbox for briefing for %s", user_id, exc_info=True)

        # 1c. This week's goals + due-this-week items
        try:
            week_lines = []
            try:
                goals = await self.postgres.list_active_goal_threads(user_id, limit=5)
            except Exception:
                goals = []
            for goal in goals or []:
                desc = str(goal.get("goal", goal.get("description", "")) or "").strip()
                if desc:
                    week_lines.append(f"- Goal: {desc}")

            own_items = await open_items_for_user()
            now_ist = datetime.now(IST)
            week_end = now_ist + timedelta(days=(7 - now_ist.weekday()))
            for item in own_items or []:
                due = item.get("due_date")
                due_dt = parse_datetime_like(due) if due else None
                if due_dt is not None and due_dt.tzinfo is None:
                    due_dt = due_dt.replace(tzinfo=IST)
                if due_dt and now_ist <= due_dt <= week_end:
                    desc = str(item.get("description", "")).strip()
                    if desc:
                        due_str = format_local_datetime(
                            due, timezone_name=timezone_name, include_day=True,
                        )
                        week_lines.append(f"- Due this week: {desc} ({due_str})")

            if week_lines:
                parts.append("This week's goals and deadlines:\n" + "\n".join(week_lines[:8]))
                data_points += 1
        except Exception:
            logger.info("Could not gather week goals for briefing for %s", user_id, exc_info=True)

        # 2. Personalized follow-through: user's own open items + items they assigned
        try:
            own_open = await open_items_for_user()
            overdue = await self.postgres.get_overdue_action_items()
            all_open = await self.postgres.get_all_open_action_items(limit=50)

            # Only include items with confidence >= 0.6 and meaningful descriptions
            def is_real(item: dict) -> bool:
                return (
                    item.get("confidence", 0) >= 0.6
                    and len(item.get("description", "").strip()) > 15
                    and not looks_like_meeting_only_item(item.get("description", ""))
                )

            real_overdue = [i for i in (overdue or []) if is_real(i)]
            real_open = [i for i in (own_open or []) if is_real(i)]
            assigned_by_user = [
                item for item in (all_open or [])
                if is_real(item) and str(item.get("assigned_by", "") or "") in id_variants
            ][:5]

            if real_overdue or real_open or assigned_by_user:
                lines = ["Personal follow-through:"]
                seen_ids: set[str] = set()
                for item in real_open[:8]:
                    item_id = item.get("item_id", "")
                    desc = item.get("description", "").strip()
                    if desc and item_id not in seen_ids:
                        due = (
                            f" (due {format_local_datetime(item['due_date'], timezone_name=timezone_name, include_day=False)})"
                            if item.get("due_date") else ""
                        )
                        lines.append(f"- You own: {desc}{due}")
                        seen_ids.add(item_id)
                for item in real_overdue:
                    item_id = item.get("item_id", "")
                    desc = item.get("description", "").strip()
                    if desc and item_id not in seen_ids and item.get("user_id") in id_variants:
                        due = format_local_datetime(
                            item.get("due_date", "unknown"),
                            timezone_name=timezone_name,
                            include_day=False,
                        ) if item.get("due_date") else "unknown"
                        lines.append(f"- OVERDUE for you: {desc} (due {due})")
                        seen_ids.add(item_id)
                for item in assigned_by_user:
                    item_id = item.get("item_id", "")
                    desc = item.get("description", "").strip()
                    if desc and item_id not in seen_ids:
                        assignee = item.get("user_id", "someone")
                        due = (
                            f" (due {format_local_datetime(item['due_date'], timezone_name=timezone_name, include_day=False)})"
                            if item.get("due_date") else ""
                        )
                        lines.append(f"- Waiting on {assignee}: {desc}{due}")
                        seen_ids.add(item_id)
                if len(lines) > 1:
                    parts.append("\n".join(lines))
                    data_points += 1
        except Exception:
            logger.info("Could not fetch action items for briefing for %s", user_id, exc_info=True)

        # 3. Watch-outs: unanswered communications
        try:
            overdue_comms = [
                comm for comm in await self.postgres.get_overdue_communications()
                if comm.get("user_id") == user_id
            ][:5]
            if overdue_comms:
                lines = ["Watch-outs:"]
                for comm in overdue_comms:
                    sender = comm.get("sender", "someone")
                    subject = comm.get("subject", "") or comm.get("snippet", "")
                    lines.append(f"- Reply may be overdue to {sender}: {subject[:120]}")
                if len(lines) > 1:
                    parts.append("\n".join(lines))
                    data_points += 1
        except Exception:
            logger.info("Could not fetch overdue communications for briefing for %s", user_id, exc_info=True)

        # 4. Recent decisions from the PostgreSQL decision log
        try:
            recent_decisions = await self.postgres.get_recent_decisions(days=7)
            decision_lines = ["Recent decisions worth knowing:"]
            seen_dec: set[str] = set()
            for decision in recent_decisions[:8]:
                summary = str(decision.get("summary", "") or "").strip()
                # The decision log can hold identical entries (e.g. a meeting
                # moved twice logged the same line) — dedup on a normalized
                # key. (Don't length-filter: real decisions can be short, and
                # the prompt already drops context-free scraps.)
                norm = re.sub(r"[^a-z0-9]+", " ", summary.lower()).strip()
                if not norm or norm in seen_dec:
                    continue
                seen_dec.add(norm)
                decision_lines.append(f"- {summary}")
                if len(decision_lines) > 6:
                    break
            if len(decision_lines) > 1:
                parts.append("\n".join(decision_lines))
                data_points += 1
        except Exception:
            logger.info("Could not fetch recent decisions for briefing for %s", user_id, exc_info=True)

        # 5. Recent context from the memory store — single search (search() already includes org via include_org=True)
        if self.memory and self.memory.is_available:
            try:
                all_memories = await self.memory.search_user_memory(
                    user_id=user_id,
                    query="important updates decisions blockers follow ups today",
                    limit=8,
                )
                if all_memories:
                    lines = ["Recent context worth knowing:"]
                    seen_mem: set[str] = set()
                    for mem in (all_memories or [])[:8]:
                        content = str(mem.get("memory", mem.get("content", "")) or "").strip()
                        # Semantic search returns near-duplicates ("Meeting time
                        # changed 4->2 PM" twice) — dedup on a normalized key and
                        # drop context-free scraps that read as noise.
                        norm = re.sub(r"[^a-z0-9]+", " ", content.lower()).strip()
                        if not norm or norm in seen_mem:
                            continue
                        seen_mem.add(norm)
                        lines.append(f"- {content[:400]}")
                    if len(lines) > 1:
                        parts.append("\n".join(lines))
                        data_points += 1
            except Exception:
                logger.info("Could not search memory for briefing for %s", user_id, exc_info=True)

        if not parts:
            return "", 0

        context = (
            f"Compile a morning briefing for user {user_id}. "
            f"Use ONLY the data below. Do not add or infer anything else.\n\n"
            + "\n\n".join(parts)
        )
        return context, data_points

    async def _timezone_for_user(self, user_id: str) -> str | None:
        try:
            identity = await self.postgres.get_user_identity(user_id)
            if not identity:
                return None
            timezone_name = str(identity.get("timezone", "") or "").strip()
            return timezone_name or None
        except Exception:
            return None
