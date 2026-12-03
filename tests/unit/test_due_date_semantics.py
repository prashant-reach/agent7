"""Date-only due dates + event-only items — the Founders Dinner incident.

Real incident (2026-07-21, 9:00 AM IST): Jordan got "The Founders Dinner event
was due Tuesday, Jul 21 at 5:30 AM. Need a recap of what was covered?" —
about a social event happening that evening at 6:30 PM. Three stacked bugs:
1. the extractor stored the date-only due as midnight UTC, and the
   formatter rendered that as a fabricated "5:30 AM" IST wall-clock time;
2. `due_date < NOW()` made a due-TODAY item "overdue" at breakfast;
3. a calendar event isn't work at all — the meeting-only filter didn't
   know "event"/"dinner"/etc., and verification only asked "is it done?".
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.consolidation.jobs.follow_up_nudger import FollowUpNudgerJob
from agent7.utils.proactive_guardrails import (
    effective_due_datetime,
    format_local_datetime,
    is_date_only,
    looks_like_meeting_only_item,
)

IST = timezone(timedelta(hours=5, minutes=30))


class TestDateOnlyDetection:
    def test_midnight_utc_is_date_only(self):
        assert is_date_only(datetime(2026, 7, 21, 0, 0, 0, tzinfo=UTC))
        assert is_date_only("2026-07-21T00:00:00+00:00")
        assert is_date_only("2026-07-21")

    def test_real_times_are_not_date_only(self):
        assert not is_date_only(datetime(2026, 7, 21, 13, 0, tzinfo=UTC))
        assert not is_date_only("2026-07-21T18:30:00+05:30")


class TestFormatting:
    def test_date_only_never_fabricates_a_time(self):
        """Midnight UTC used to render as 'Tuesday, Jul 21 at 5:30 AM'."""
        out = format_local_datetime(
            datetime(2026, 7, 21, 0, 0, tzinfo=UTC),
            timezone_name="Asia/Kolkata",
        )
        assert out == "Tuesday, Jul 21"
        assert "5:30" not in out and "AM" not in out

    def test_real_times_still_render_with_time(self):
        out = format_local_datetime(
            "2026-07-21T13:00:00+00:00", timezone_name="Asia/Kolkata",
        )
        assert "6:30 PM" in out


class TestEffectiveDue:
    def test_date_only_due_means_end_of_local_day(self):
        eff = effective_due_datetime(
            datetime(2026, 7, 21, 0, 0, tzinfo=UTC),
            timezone_name="Asia/Kolkata",
        )
        local = eff.astimezone(IST)
        assert (local.year, local.month, local.day) == (2026, 7, 21)
        assert (local.hour, local.minute) == (23, 59)

    def test_explicit_times_pass_through(self):
        dt = datetime(2026, 7, 21, 13, 0, tzinfo=UTC)
        assert effective_due_datetime(dt, timezone_name="Asia/Kolkata") == dt

    def test_not_overdue_at_breakfast_on_the_due_day(self):
        """9:00 AM IST on the due day: SQL says overdue (midnight UTC passed),
        effective due says it isn't late yet."""
        eff = effective_due_datetime(
            datetime(2026, 7, 21, 0, 0, tzinfo=UTC),
            timezone_name="Asia/Kolkata",
        )
        breakfast = datetime(2026, 7, 21, 9, 0, tzinfo=IST)
        assert eff > breakfast


class TestEventOnlyFilter:
    def test_calendar_events_are_not_tasks(self):
        assert looks_like_meeting_only_item("The Founders Dinner event")
        assert looks_like_meeting_only_item("Team dinner at Olive")
        assert looks_like_meeting_only_item("Q3 offsite")

    def test_real_work_about_events_survives(self):
        assert not looks_like_meeting_only_item("Book the offsite venue")
        assert not looks_like_meeting_only_item("Organize the launch event")
        assert not looks_like_meeting_only_item(
            "Send the recap of the Founders Dinner event to the team"
        )


class TestNudgerReclassification:
    def test_prioritize_orders_overdue_then_due_today(self):
        items = [
            {"item_id": "a", "_urgency": "due_soon"},
            {"item_id": "b", "_urgency": "overdue"},
            {"item_id": "c", "_urgency": "due_today"},
        ]
        ordered = FollowUpNudgerJob._prioritize_items(items)
        assert [i["item_id"] for i in ordered] == ["b", "c", "a"]

    def test_tier_uses_effective_due_not_midnight_utc(self):
        """An item 'overdue' only because midnight UTC passed must not
        escalate tiers."""
        job = FollowUpNudgerJob(
            postgres=MagicMock(), redis=MagicMock(), agent_engine=MagicMock(),
        )
        future_eff = datetime.now(UTC) + timedelta(hours=8)
        tier = job._determine_tier([
            {"item_id": "x", "reminder_count": 2,
             "due_date": datetime.now(UTC) - timedelta(days=5),
             "_effective_due": future_eff},
        ])
        assert tier == 1


@pytest.mark.asyncio
class TestVerifyNotYet:
    async def test_not_yet_items_are_skipped_but_not_closed(self):
        postgres = MagicMock()
        postgres.mark_action_item_completed = AsyncMock()
        agent = MagicMock()
        r = MagicMock()
        r.text = (
            '[{"item_id": "e1", "status": "not_yet",'
            ' "evidence": "calendar shows the event at 6:30 PM today"}]'
        )
        agent.run_agentic_loop = AsyncMock(return_value=r)
        tools = MagicMock()
        tools.get_all_tool_schemas = MagicMock(return_value=[
            {"name": "calendar_find_events"},
        ])
        job = FollowUpNudgerJob(
            postgres=postgres, redis=MagicMock(), agent_engine=agent,
            tool_registry=tools,
        )
        remaining = await job._verify_items(
            "U1", "Jordan",
            [{"item_id": "e1", "description": "Founders Dinner event attendance"}],
        )
        assert remaining == []
        postgres.mark_action_item_completed.assert_not_awaited()
