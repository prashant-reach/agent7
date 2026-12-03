"""Unit tests for super-employee style response and follow-through helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.channels.onboarding import OnboardingManager
from agent7.channels.slack_adapter import SlackAdapter
from agent7.consolidation.jobs.follow_up_nudger import FollowUpNudgerJob
from agent7.consolidation.jobs.meeting_prep import MeetingPrepJob
from agent7.consolidation.jobs.morning_briefing import MorningBriefingJob
from agent7.consolidation.jobs.post_meeting_followup import PostMeetingFollowupJob
from agent7.handler import Agent7RequestHandler
from agent7.models.working import WorkingMemoryState
from agent7.utils.proactive_guardrails import (
    format_local_datetime,
    looks_like_meeting_only_item,
)


class TestSystemPromptEnhancements:
    def test_build_system_prompt_includes_operating_manual_and_response_contract(self):
        handler = object.__new__(Agent7RequestHandler)
        user_profile = SimpleNamespace(
            name="Test User",
            role="Operator",
            communication_style=SimpleNamespace(value="concise"),
        )
        session_state = WorkingMemoryState(session_id="sess-1", user_id="U123")

        prompt = handler._build_system_prompt(
            attention_slots=[],
            user_profile=user_profile,
            session_state=session_state,
            proactive_context=[],
            actual_tools=[],
            connected_toolkits=set(),
            operating_manual=["Role: Operator", "Prefers concise answers."],
            follow_through_context=["You currently own 2 open action items."],
            coordination_context=["For roadmap, likely people to loop in: Jake, Sarah."],
            goal_context=["The thread is driving toward: close the launch plan."],
            change_context=["Recently finished: finalize the launch brief."],
            draft_guidance=["Produce a ready-to-send email, not notes about one."],
        )

        assert "## Personal operating manual" in prompt
        assert "## Follow-through to watch" in prompt
        assert "## Coordination context" in prompt
        assert "## Current focus" in prompt
        assert "## Recent movement that may matter" in prompt
        assert "## Drafting guidance" in prompt
        assert "## Response expectations" in prompt
        assert "action-shaped replies" in prompt

    def test_goal_and_change_helpers_detect_cos_signals(self):
        assert Agent7RequestHandler._extract_goal_candidate(
            "Help me close the onboarding rollout this week"
        ) == "close the onboarding rollout this week"
        assert Agent7RequestHandler._looks_like_change_query(
            "What changed since yesterday on onboarding?"
        )
        guidance = Agent7RequestHandler._build_draft_guidance(
            "Draft the update for the exec team",
            "concise",
            True,
        )
        assert guidance
        assert "ready-to-send" in guidance[0]
        assert any("active goal" in line for line in guidance)


class TestMeetingPrepHelpers:
    def test_item_matches_meeting_by_attendee(self):
        item = {"description": "Review budget draft with Sarah", "user_id": "U123"}
        assert MeetingPrepJob._item_matches_meeting(
            item,
            "Budget review",
            ["Sarah Chen", "Jake Doe"],
        )

    @pytest.mark.asyncio
    async def test_gather_meeting_context_includes_attendees_decisions_and_memory(self):
        postgres = MagicMock()
        postgres.get_open_action_items = AsyncMock(return_value=[
            {
                "description": "Finalize pricing doc with Sarah",
                "user_id": "U123",
            }
        ])
        postgres.get_recent_decisions = AsyncMock(return_value=[
            {"summary": "Use annual pricing for enterprise pilots", "context": "Pricing review with Sarah"}
        ])
        postgres.find_identity_by_email = AsyncMock(return_value="U456")
        postgres.get_user_identity = AsyncMock(return_value={
            "title": "Finance Lead",
        })
        memory = MagicMock()
        memory.is_available = True
        memory.search_user_memory = AsyncMock(return_value=[
            {"memory": "Sarah asked for a final recommendation before Friday."}
        ])

        job = MeetingPrepJob(
            postgres=postgres,
            redis=MagicMock(),
            agent_engine=MagicMock(),
            tool_registry=MagicMock(),
            memory_store=memory,
        )

        event = {
            "summary": "Pricing review",
            "description": "Decide final launch pricing",
            "attendees": [
                {"displayName": "Sarah Chen", "email": "sarah@example.com"},
                {"displayName": "Jake Doe", "email": "jake@example.com"},
            ],
        }

        context = await job._gather_meeting_context("U123", event)

        assert "Meeting: Pricing review" in context
        assert "Who is in the room" in context
        assert "Sarah Chen: Finance Lead" in context
        assert "Recent decisions tied to this meeting" in context
        assert "Related context from previous interactions" in context

    @pytest.mark.asyncio
    async def test_get_upcoming_events_filters_cancelled_declined_and_all_day(self):
        start_dt = datetime.now(UTC) + timedelta(minutes=12)
        end_dt = start_dt + timedelta(minutes=30)
        tools = MagicMock()
        tools.execute_tool = AsyncMock(return_value=[
            {
                "id": "evt-valid",
                "summary": "Northwind team meeting",
                "start": {"dateTime": start_dt.isoformat()},
                "end": {"dateTime": end_dt.isoformat()},
                "attendees": [{"self": True, "responseStatus": "accepted"}],
            },
            {
                "id": "evt-cancelled",
                "summary": "Cancelled",
                "status": "cancelled",
                "start": {"dateTime": start_dt.isoformat()},
                "end": {"dateTime": end_dt.isoformat()},
            },
            {
                "id": "evt-declined",
                "summary": "Declined",
                "start": {"dateTime": start_dt.isoformat()},
                "end": {"dateTime": end_dt.isoformat()},
                "attendees": [{"self": True, "responseStatus": "declined"}],
            },
            {
                "id": "evt-all-day",
                "summary": "All day",
                "start": {"date": "2026-04-27"},
                "end": {"date": "2026-04-28"},
            },
        ])

        job = MeetingPrepJob(
            postgres=MagicMock(),
            redis=MagicMock(),
            agent_engine=MagicMock(),
            tool_registry=tools,
        )

        events = await job._get_upcoming_events("U123")

        assert [event["id"] for event in events] == ["evt-valid"]


class TestPostMeetingFollowupParsing:
    def test_extract_decisions_from_mom(self):
        mom = """
*Key Decisions*
- Launch the onboarding flow next Tuesday
- No formal decisions — discussion only.

*Action Items*
- Jake: Draft the rollout note
"""
        decisions = PostMeetingFollowupJob._extract_decisions_from_mom(mom)
        assert decisions == ["Launch the onboarding flow next Tuesday"]

    def test_extract_action_items_from_mom(self):
        mom = """
*Action Items*
- Jake: Draft the rollout note (by 2026-05-01)
- Sarah: Confirm the customer list
"""
        items = PostMeetingFollowupJob._extract_action_items_from_mom(mom)
        assert len(items) == 2
        assert items[0]["assignee"] == "Jake"
        assert items[0]["description"] == "Draft the rollout note"
        assert items[1]["assignee"] == "Sarah"

    def test_extract_action_items_skips_meeting_title_placeholders(self):
        mom = """
*Action Items*
- Jake: Northwind team meeting
- Sarah: Draft the rollout note
"""
        items = PostMeetingFollowupJob._extract_action_items_from_mom(mom)
        assert len(items) == 1
        assert items[0]["description"] == "Draft the rollout note"

    def test_safe_followup_message_does_not_imply_missed_meeting(self):
        msg = PostMeetingFollowupJob._build_safe_followup_message({
            "summary": "Northwind team meeting",
            "attendees": ["Jake", "Sarah"],
        })
        lowered = msg.lower()
        assert "missed" not in lowered
        assert "reschedule" not in lowered
        assert "capture" in lowered

    @pytest.mark.asyncio
    async def test_capture_meeting_follow_through_persists_decisions_and_actions(self):
        postgres = MagicMock()
        postgres.save_decision = AsyncMock()
        postgres.save_action_item = AsyncMock()
        job = PostMeetingFollowupJob(
            postgres=postgres,
            redis=MagicMock(),
            agent_engine=MagicMock(),
            tool_registry=MagicMock(),
        )

        event = {
            "summary": "Roadmap review",
            "event_id": "evt-123",
            "attendees": ["Jake", "Sarah"],
        }
        mom_text = """
*Key Decisions*
- Ship the analytics dashboard in May

*Action Items*
- Jake: Draft the rollout plan
- Sarah: Confirm the customer pilot list
"""

        await job._capture_meeting_follow_through(
            organizer_id="U123",
            event=event,
            mom_text=mom_text,
        )

        postgres.save_decision.assert_awaited_once()
        assert postgres.save_action_item.await_count == 2


class TestFollowUpNudgerIdentity:
    @pytest.mark.asyncio
    async def test_resolve_slack_id_handles_email_and_display_name(self):
        resolver = MagicMock()
        resolver.resolve_email = AsyncMock(return_value="UEMAIL")
        resolver.resolve_name = AsyncMock(return_value="UNAME")
        resolver.get_user_info = AsyncMock(return_value={
            "display_name": "Jake",
            "real_name": "Jake Doe",
        })

        job = FollowUpNudgerJob(
            postgres=MagicMock(),
            redis=MagicMock(),
            agent_engine=MagicMock(),
            identity_resolver=resolver,
        )

        email_id = await job._resolve_slack_id("jake@example.com")
        name_id = await job._resolve_slack_id("Jake Doe")
        display_name = await job._display_name_for_user("UNAME", "Fallback")

        assert email_id == "UEMAIL"
        assert name_id == "UNAME"
        assert display_name == "Jake"

    def test_dedupe_and_filter_items_skips_meeting_titles(self):
        kept = FollowUpNudgerJob._dedupe_and_filter_items([
            {
                "item_id": "1",
                "description": "Northwind team meeting",
                "due_date": "2026-04-27T07:30:00+00:00",
            },
            {
                "item_id": "2",
                "description": "Send the board update",
                "due_date": "2026-04-27T07:30:00+00:00",
            },
            {
                "item_id": "3",
                "description": "Send the board update",
                "due_date": "2026-04-27T18:00:00+00:00",
            },
        ])

        assert len(kept) == 1
        assert kept[0]["description"] == "Send the board update"

    def test_prioritize_items_prefers_overdue_and_limits_noise(self):
        prioritized = FollowUpNudgerJob._prioritize_items([
            {
                "item_id": "1",
                "description": "Due soon task",
                "_urgency": "due_soon",
                "reminder_count": 0,
                "due_date": "2026-05-02T12:00:00+00:00",
            },
            {
                "item_id": "2",
                "description": "Older overdue task",
                "_urgency": "overdue",
                "reminder_count": 2,
                "due_date": "2026-04-29T12:00:00+00:00",
            },
            {
                "item_id": "3",
                "description": "Fresh overdue task",
                "_urgency": "overdue",
                "reminder_count": 0,
                "due_date": "2026-05-01T12:00:00+00:00",
            },
        ])

        assert [item["item_id"] for item in prioritized] == ["2", "3", "1"]


class TestMorningBriefingContext:
    @pytest.mark.asyncio
    async def test_gather_briefing_context_personalizes_follow_through(self):
        postgres = MagicMock()
        postgres.get_open_action_items = AsyncMock(return_value=[
            {
                "item_id": "item-1",
                "description": "Send the board update by noon",
                "due_date": "2026-05-01",
                "confidence": 0.9,
                "assigned_by": "U999",
            }
        ])
        postgres.get_overdue_action_items = AsyncMock(return_value=[])
        postgres.get_all_open_action_items = AsyncMock(return_value=[
            {
                "item_id": "item-2",
                "description": "Share the launch checklist",
                "due_date": None,
                "confidence": 0.8,
                "assigned_by": "U123",
                "user_id": "Jake",
            }
        ])
        postgres.get_overdue_communications = AsyncMock(return_value=[
            {
                "user_id": "U123",
                "sender": "Maya",
                "subject": "Need approval on vendor quote",
            }
        ])
        postgres.get_recent_decisions = AsyncMock(return_value=[
            {"summary": "Push launch by one week"}
        ])
        postgres.get_user_identity = AsyncMock(return_value={"timezone": "Asia/Kolkata"})
        redis = MagicMock()
        tools = MagicMock()
        memory = MagicMock()
        memory.is_available = True
        memory.search_user_memory = AsyncMock(return_value=[
            {"memory": "The finance review moved to Friday."}
        ])

        job = MorningBriefingJob(
            postgres=postgres,
            redis=redis,
            agent_engine=MagicMock(),
            tool_registry=tools,
            memory_store=memory,
        )
        job.tools.execute_tool = AsyncMock(return_value={"items": [
            {
                "summary": "Northwind team meeting",
                "start": {"dateTime": "2026-04-27T07:30:00+00:00"},
                "attendees": [{"self": True, "responseStatus": "accepted"}],
            }
        ]})

        context, data_points = await job._gather_briefing_context("U123")

        assert "Today's calendar:" in context
        assert "- 1:00 PM: Northwind team meeting" in context
        assert "You own: Send the board update by noon" in context
        assert "Waiting on Jake: Share the launch checklist" in context
        assert "Reply may be overdue to Maya" in context
        assert "Push launch by one week" in context
        assert data_points >= 3

    @pytest.mark.asyncio
    async def test_gather_briefing_context_filters_meeting_title_action_items(self):
        postgres = MagicMock()
        postgres.get_open_action_items = AsyncMock(return_value=[
            {
                "item_id": "item-1",
                "description": "Northwind team meeting",
                "due_date": "2026-04-27T07:30:00+00:00",
                "confidence": 0.9,
                "assigned_by": "U999",
            }
        ])
        postgres.get_overdue_action_items = AsyncMock(return_value=[])
        postgres.get_all_open_action_items = AsyncMock(return_value=[])
        postgres.get_overdue_communications = AsyncMock(return_value=[])
        postgres.get_recent_decisions = AsyncMock(return_value=[])
        postgres.get_user_identity = AsyncMock(return_value={"timezone": "Asia/Kolkata"})
        job = MorningBriefingJob(
            postgres=postgres,
            redis=MagicMock(),
            agent_engine=MagicMock(),
            tool_registry=MagicMock(),
            memory_store=None,
        )
        job.tools.execute_tool = AsyncMock(return_value={"items": []})

        context, _ = await job._gather_briefing_context("U123")

        assert "Northwind team meeting" not in context


class TestProactiveGuardrails:
    def test_meeting_only_detection_and_local_time_formatting(self):
        assert looks_like_meeting_only_item("Northwind team meeting")
        assert not looks_like_meeting_only_item("Reschedule the Northwind team meeting")
        assert (
            format_local_datetime(
                "2026-04-27T07:30:00+00:00",
                timezone_name="Asia/Kolkata",
                include_date=False,
                include_day=False,
            )
            == "1:00 PM"
        )


class TestSlackOnboardingAndCommandCenter:
    def test_onboarding_welcome_needs_no_connection_step(self):
        """Under domain-wide delegation there's nothing to connect — the
        welcome note just says Google Workspace already works, with no
        connect button."""
        manager = OnboardingManager(redis=MagicMock())

        blocks = manager._build_welcome_blocks()
        text_blob = " ".join(
            block.get("text", {}).get("text", "")
            for block in blocks
            if isinstance(block, dict)
        )
        assert "Google Workspace" in text_blob
        # No connect accessory anywhere.
        connect_blocks = [
            block for block in blocks
            if isinstance(block, dict)
            and str(block.get("accessory", {}).get("action_id", "")).startswith("agent7_connect")
        ]
        assert connect_blocks == []

    def test_slack_adapter_has_command_center(self):
        assert hasattr(SlackAdapter, "_build_command_center_blocks")
