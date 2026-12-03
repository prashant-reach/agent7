"""Shared guardrails for proactive jobs.

These helpers keep calendar- and reminder-driven outreach sane:
- parse calendar timestamps consistently
- format dates in the user's local timezone
- suppress low-value nudges during quiet hours
- avoid treating plain meeting titles as actionable tasks
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_LOCAL_TZ = IST
QUIET_HOURS_START = 8
QUIET_HOURS_END = 21

_ACTION_MARKERS = (
    "send", "draft", "share", "prepare", "follow up", "follow-up", "reschedule",
    "book", "invite", "confirm", "finalize", "finalise", "write", "review",
    "summarize", "summarise", "compile", "deliver", "finish", "complete",
    "wrap up", "close", "check in", "check-in", "update", "decide",
    "create", "organize", "organise", "plan", "set up", "arrange", "schedule",
)
_MEETING_ONLY_MARKERS = (
    "meeting", "standup", "stand-up", "sync", "1:1", "one on one", "one-on-one",
    "retro", "call", "check-in", "catch-up", "touch base",
    # Calendar events are not tasks either — "The Founders Dinner event" was
    # extracted as an action item and nudged as overdue work (2026-07-21).
    "event", "dinner", "lunch", "offsite", "party", "town hall", "happy hour",
    "celebration", "birthday",
)


def get_timezone(timezone_name: str | None, fallback=DEFAULT_LOCAL_TZ):
    """Resolve a timezone name, falling back to IST when unknown."""
    if not timezone_name:
        return fallback
    try:
        return ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError:
        return fallback


def parse_datetime_like(value, default_tz=DEFAULT_LOCAL_TZ) -> datetime | None:
    """Parse a calendar/action-item timestamp into a timezone-aware datetime."""
    if value is None:
        return None

    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
                dt = datetime.fromisoformat(text)
            else:
                return None

    if dt.tzinfo is None:
        return dt.replace(tzinfo=default_tz)
    return dt


def is_date_only(value) -> bool:
    """True when a timestamp is really just a DATE with no intentional time.

    The action-item extractor stores 'YYYY-MM-DD' due dates as naive
    midnight, which Postgres keeps as midnight UTC. Rendering that as a
    wall-clock time fabricates '5:30 AM IST'-style artifacts (real incident
    2026-07-21: a 6:30 PM event nudged as 'was due at 5:30 AM')."""
    dt = parse_datetime_like(value, default_tz=UTC)
    if not dt:
        return False
    for tz in (UTC, IST):
        local = dt.astimezone(tz)
        if local.hour == 0 and local.minute == 0 and local.second == 0:
            return True
    return False


def effective_due_datetime(
    value,
    *,
    timezone_name: str | None = None,
    fallback_tz=DEFAULT_LOCAL_TZ,
) -> datetime | None:
    """The moment something is actually LATE.

    A date-only due date means 'by end of that day' in the user's local
    timezone — not midnight UTC, which is 5:30 AM IST and made same-day
    items 'overdue' at breakfast."""
    dt = parse_datetime_like(value, default_tz=UTC)
    if not dt:
        return None
    if not is_date_only(value):
        return dt
    tz = get_timezone(timezone_name, fallback=fallback_tz)
    local = dt.astimezone(tz)
    return local.replace(hour=23, minute=59, second=59)


def format_local_datetime(
    value,
    *,
    timezone_name: str | None = None,
    fallback_tz=DEFAULT_LOCAL_TZ,
    include_date: bool = True,
    include_day: bool = True,
) -> str:
    """Format a timestamp in the user's local timezone for humans.

    Date-only values render WITHOUT a time — never invent a wall-clock time
    the source didn't have."""
    dt = parse_datetime_like(value, default_tz=fallback_tz)
    if not dt:
        return str(value or "")

    tz = get_timezone(timezone_name, fallback=fallback_tz)
    local = dt.astimezone(tz)

    if is_date_only(value):
        if include_day and include_date:
            return local.strftime("%A, %b %d")
        if include_day:
            return local.strftime("%A")
        return local.strftime("%b %d")

    if include_day and include_date:
        return local.strftime("%A, %b %d at %-I:%M %p")
    if include_day:
        return local.strftime("%A at %-I:%M %p")
    if include_date:
        return local.strftime("%b %d, %-I:%M %p")
    return local.strftime("%-I:%M %p")


def is_quiet_hours(
    *,
    now: datetime | None = None,
    timezone_name: str | None = None,
    fallback_tz=DEFAULT_LOCAL_TZ,
    start_hour: int = QUIET_HOURS_START,
    end_hour: int = QUIET_HOURS_END,
) -> bool:
    """Return True when non-urgent proactive outreach should stay quiet."""
    tz = get_timezone(timezone_name, fallback=fallback_tz)
    local_now = now.astimezone(tz) if now else datetime.now(tz)
    return local_now.hour < start_hour or local_now.hour >= end_hour


def normalize_action_description(description: str) -> str:
    """Normalize an action description for conservative dedupe checks."""
    lowered = re.sub(r"[^a-z0-9\s]", " ", (description or "").lower())
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def action_item_fingerprint(description: str, due_date=None) -> str:
    """Build a stable, conservative fingerprint for deduping near-identical items."""
    normalized = normalize_action_description(description)
    if not normalized:
        return ""

    due_dt = parse_datetime_like(due_date, default_tz=UTC)
    due_part = due_dt.astimezone(UTC).strftime("%Y-%m-%d") if due_dt else "no-due"
    return f"{normalized}|{due_part}"


def mom_channel_fingerprint(meeting_title: str, when: datetime) -> str:
    """One-MoM-per-meeting key for the shared meeting-notes channel.

    Two independent jobs can produce a MoM for the same meeting (tl;dv sync
    from the recording, post-meeting followup from the calendar event) —
    both must check/set the Redis key ``mom_channel_posted:<fingerprint>``
    before posting so the channel gets exactly one."""
    normalized = normalize_action_description(meeting_title) or "untitled"
    return f"{normalized}|{when.astimezone(IST).strftime('%Y-%m-%d')}"


def looks_like_meeting_only_item(description: str) -> bool:
    """Return True when a task is probably just a meeting title, not real work."""
    normalized = normalize_action_description(description)
    if not normalized:
        return False

    if any(marker in normalized for marker in _ACTION_MARKERS):
        return False

    has_meeting_marker = any(marker in normalized for marker in _MEETING_ONLY_MARKERS)
    if not has_meeting_marker:
        return False

    word_count = len(normalized.split())
    return word_count <= 8
