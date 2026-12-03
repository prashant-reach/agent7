"""Verify-before-nudge (follow_up_nudger._verify_items).

Real complaint (2026-07-10): Jordan was reminded about action items he had
already finished — the bot never checked Slack/Gmail/Calendar/Drive for
completion evidence before pinging him.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.consolidation.jobs.follow_up_nudger import FollowUpNudgerJob

pytestmark = [pytest.mark.asyncio]


def _job(verdict_text: str | None = "[]"):
    postgres = MagicMock()
    postgres.mark_action_item_completed = AsyncMock()
    agent = MagicMock()
    r = MagicMock()
    r.text = verdict_text
    agent.run_agentic_loop = AsyncMock(return_value=r)
    tools = MagicMock()
    tools.get_all_tool_schemas = MagicMock(return_value=[
        {"name": "slack_search_messages"}, {"name": "gmail_fetch_emails"},
        {"name": "calendar_find_events"}, {"name": "drive_list_files"},
        {"name": "gmail_send_email"},  # write tool — must NOT be handed over
    ])
    job = FollowUpNudgerJob(
        postgres=postgres, redis=MagicMock(), agent_engine=agent,
        tool_registry=tools,
    )
    return job, postgres, agent


ITEMS = [
    {"item_id": "i1", "description": "Send the VC setup doc to Ravi"},
    {"item_id": "i2", "description": "Book the offsite venue"},
]


class TestVerifyBeforeNudge:
    async def test_verified_done_items_are_closed_and_not_nudged(self):
        job, postgres, _ = _job(
            '[{"item_id": "i1", "status": "done", "evidence": "doc sent in #general"},'
            ' {"item_id": "i2", "status": "open", "evidence": ""}]'
        )
        remaining = await job._verify_items("U1", "Jordan", list(ITEMS))
        assert [i["item_id"] for i in remaining] == ["i2"]
        postgres.mark_action_item_completed.assert_awaited_once_with("i1")

    async def test_all_done_means_no_nudge_at_all(self):
        job, postgres, _ = _job(
            '[{"item_id": "i1", "status": "done", "evidence": "x"},'
            ' {"item_id": "i2", "status": "done", "evidence": "y"}]'
        )
        remaining = await job._verify_items("U1", "Jordan", list(ITEMS))
        assert remaining == []
        assert postgres.mark_action_item_completed.await_count == 2

    async def test_only_read_tools_are_offered_to_the_verifier(self):
        job, _, agent = _job("[]")
        await job._verify_items("U1", "Jordan", list(ITEMS))
        schemas = agent.run_agentic_loop.call_args.kwargs["tool_schemas"]
        names = {s["name"] for s in schemas}
        assert "gmail_send_email" not in names
        assert names <= {"slack_search_messages", "gmail_fetch_emails",
                         "calendar_find_events", "drive_list_files"}

    async def test_no_tools_or_failure_degrades_to_nudging(self):
        # No registry -> passthrough
        job, _, _ = _job()
        job.tools = None
        assert await job._verify_items("U1", "H", list(ITEMS)) == ITEMS
        # Model junk -> passthrough
        job2, postgres2, _ = _job("not json at all")
        remaining = await job2._verify_items("U1", "H", list(ITEMS))
        assert remaining == ITEMS
        postgres2.mark_action_item_completed.assert_not_awaited()

    async def test_never_guesses_done_without_status_field(self):
        job, postgres, _ = _job('[{"item_id": "i1", "evidence": "maybe?"}]')
        remaining = await job._verify_items("U1", "H", list(ITEMS))
        assert len(remaining) == 2
        postgres.mark_action_item_completed.assert_not_awaited()
