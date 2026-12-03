"""tl;dv sync — transcripts → MoM in #meeting-notes + org context.

Polling design (no webhooks): agent7 runs Socket-Mode-only with no public
endpoint, so the job pulls from the tl;dv API instead of receiving pushes.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.consolidation.jobs.post_meeting_followup import PostMeetingFollowupJob
from agent7.consolidation.jobs.tldv_sync import TldvSyncJob
from agent7.tools.tldv_client import TldvClient

pytestmark = [pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def _clear_identity_cache():
    import agent7.utils.slack_identity as si

    si._cache.clear()
    yield
    si._cache.clear()

MEETING = {
    "id": "m1",
    "name": "Acme x Globex partnership sync",
    # Recent, relative timestamp: a fixed date here aged past the 24h
    # no-transcript give-up threshold and made the retry test time-bomb.
    "happened_at": (datetime.now(UTC) - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "organizer_email": "alex.morgan@example.com",
    "organizer_name": "Alex",
    "invitees": [{"name": "Alex", "email": "p@example.com"},
                 {"name": "Jordan", "email": "h@example.com"}],
    "url": "https://tldv.io/app/meetings/m1",
}

EXTRACTION = json.dumps({
    "action_items": [{"assignee": "Jordan", "description": "Send Acme the revised pricing sheet",
                      "due_date": "2026-07-23", "confidence": 0.9}],
    "decisions": [{"decision": "Go with the usage-based pricing model",
                   "context": "Acme prefers it", "participants": ["Alex"]}],
    "key_topics": ["pricing", "partnership"],
    "summary": "Discussed Acme partnership pricing.",
    "follow_up_needed": False,
})


def _fake_redis(preloaded: dict | None = None):
    store = dict(preloaded or {})
    r = MagicMock()
    r.cache_get = AsyncMock(side_effect=lambda k: store.get(k))

    async def _set(k, v, ttl=None):
        store[k] = v
    r.cache_set = AsyncMock(side_effect=_set)
    return r, store


def _job(redis=None, transcript="Alex: welcome.\n" + "x" * 300):
    tldv = MagicMock(spec=TldvClient)
    tldv.is_configured = True
    tldv.list_meetings = AsyncMock(return_value=[dict(MEETING)])
    tldv.get_transcript_text = AsyncMock(return_value=transcript)

    pg = MagicMock()
    pg.resolve_name_to_slack_id = AsyncMock(return_value="UHARSH")
    pg.save_action_item = AsyncMock()
    pg.save_decision = AsyncMock()
    pg.update_sync_state = AsyncMock()

    agent = MagicMock()
    mom = MagicMock()
    mom.text = "*Acme x Globex partnership sync* — Jul 21\n*Key Decisions*\n- usage-based pricing"
    extraction = MagicMock()
    extraction.text = EXTRACTION
    agent.run_agentic_loop = AsyncMock(side_effect=[mom, extraction])

    memory = MagicMock()
    memory.is_available = True
    memory.upsert_source_memory = AsyncMock()

    if redis is None:
        redis, _ = _fake_redis()
    return TldvSyncJob(
        postgres=pg, redis=redis, agent_engine=agent, tldv_client=tldv,
        memory_store=memory, mom_slack_channel="C0AAAAAAAA1",
    ), pg, memory


class TestTldvSync:
    async def test_full_pipeline_mom_items_decisions_memory(self):
        job, pg, memory = _job()
        with patch("agent7.tools.mcp_servers.internal_tools.slack_send_message",
                   AsyncMock(return_value={"ok": True, "ts": "1"})) as send:
            out = await job.run()
        assert out == {"meetings_processed": 1, "moms_posted": 1, "items_extracted": 1}
        # MoM went to the meeting-notes channel
        assert send.await_args.kwargs["channel"] == "C0AAAAAAAA1"
        assert "Acme" in send.await_args.kwargs["text"]
        # Action item stored with the resolved Slack id + name kept
        saved = pg.save_action_item.await_args.args[0]
        assert saved["user_id"] == "UHARSH" and saved["assignee_name"] == "Jordan"
        assert saved["source_type"] == "tldv"
        # Decision + memory context stored
        pg.save_decision.assert_awaited_once()
        memory.upsert_source_memory.assert_awaited_once()
        assert memory.upsert_source_memory.await_args.kwargs["external_key"] == "tldv:m1"

    async def test_transcript_not_ready_retries_without_marker(self):
        redis, store = _fake_redis()
        job, pg, _ = _job(redis=redis, transcript="")
        out = await job.run()
        assert out["meetings_processed"] == 0
        # No processed marker -> retried next tick (meeting is recent)
        assert "tldv:processed:m1" not in store
        pg.save_action_item.assert_not_awaited()

    async def test_processed_meetings_are_skipped(self):
        redis, _ = _fake_redis({"tldv:processed:m1": "done"})
        job, pg, _ = _job(redis=redis)
        out = await job.run()
        assert out["meetings_processed"] == 0
        pg.save_action_item.assert_not_awaited()

    async def test_channel_dedup_skips_mom_but_still_extracts(self):
        """If the post-meeting job already posted this meeting's MoM, the
        channel gets nothing — but knowledge extraction still runs."""
        from zoneinfo import ZoneInfo

        today_ist = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")
        redis, _ = _fake_redis(
            {f"mom_channel_posted:acme x globex partnership sync|{today_ist}": "post_meeting"})
        job, pg, memory = _job(redis=redis)
        extraction = MagicMock()
        extraction.text = EXTRACTION
        # With the MoM skipped, the only model call is the extraction one.
        job.agent.run_agentic_loop = AsyncMock(return_value=extraction)
        with patch("agent7.tools.mcp_servers.internal_tools.slack_send_message",
                   AsyncMock(return_value={"ok": True})) as send:
            out = await job.run()
        assert out["moms_posted"] == 0 and out["items_extracted"] == 1
        send.assert_not_awaited()
        memory.upsert_source_memory.assert_awaited_once()

    async def test_approver_configured_queues_mom_instead_of_posting(self):
        job, pg, _ = _job()
        job.mom_approver_email = "hello@example.com"
        pg.find_identity_by_email = AsyncMock(return_value="UALEX")
        with patch("agent7.tools.mcp_servers.internal_tools.slack_send_message",
                   AsyncMock()) as send, \
             patch("agent7.tools.mcp_servers.internal_tools.send_proactive_dm",
                   AsyncMock(return_value={"ok": True})) as dm:
            out = await job.run()
        send.assert_not_awaited()  # nothing went to the channel
        assert dm.await_args.args[0] == "UALEX"
        assert "post it" in dm.await_args.args[1]
        assert out["moms_posted"] == 1  # queued counts as handled

    async def test_unresolvable_approver_holds_mom_instead_of_posting(self):
        """Approver configured but identity unresolvable (e.g. a calendar
        alias like hello@) — the MoM must be HELD in the queue, never
        posted directly (live incident 2026-07-22: OWLED MoM bypassed
        approval)."""
        redis, store = _fake_redis()
        job, pg, _ = _job(redis=redis)
        job.mom_approver_email = "hello@example.com"
        pg.find_identity_by_email = AsyncMock(return_value=None)
        with patch("agent7.tools.mcp_servers.internal_tools.slack_send_message",
                   AsyncMock()) as send, \
             patch("agent7.tools.mcp_servers.internal_tools.send_proactive_dm",
                   AsyncMock()) as dm:
            await job.run()
        send.assert_not_awaited()
        dm.assert_not_awaited()
        # Held in the pending queue, recoverable via list_pending_moms
        assert any(k.startswith("pending_mom:") and v for k, v in store.items())

    async def test_no_api_key_is_a_clean_noop(self):
        job, _, _ = _job()
        job.tldv.is_configured = False
        out = await job.run()
        assert out["error"] == "not_configured"


class TestPostMeetingChannelDedup:
    async def test_channel_post_skipped_when_tldv_already_posted(self):
        redis, _ = _fake_redis(
            {"mom_channel_posted:standup|2026-07-21": "tldv"})
        tools = MagicMock()
        tools.execute_tool = AsyncMock()
        job = PostMeetingFollowupJob(
            postgres=MagicMock(), redis=redis, agent_engine=MagicMock(),
            tool_registry=tools, mom_slack_channel="C0AAAAAAAA1",
        )
        from datetime import datetime, timedelta, timezone
        with patch("agent7.consolidation.jobs.post_meeting_followup.datetime") as dt:
            dt.now.return_value = datetime(2026, 7, 21, 12, 0,
                                           tzinfo=timezone(timedelta(hours=5, minutes=30)))
            sent = await job._distribute_mom(
                "U1", {"summary": "Standup", "attendee_emails": []},
                "*Standup* notes", "mom",
                AsyncMock(return_value={"ok": True}),
            )
        assert sent  # organizer DM still went out
        tools.execute_tool.assert_not_awaited()  # but no duplicate channel post


class TestTldvClientParsing:
    async def test_list_meetings_normalizes_results_envelope(self):
        client = TldvClient("key")
        client._get = AsyncMock(return_value={"results": [
            {"id": "a1", "name": "Sync", "happenedAt": "2026-07-21T10:00:00Z",
             "organizer": {"name": "P", "email": "p@x.com"},
             "invitees": [{"name": "H", "email": "h@x.com"}]},
        ]})
        meetings = await client.list_meetings()
        assert meetings[0]["id"] == "a1"
        assert meetings[0]["organizer_email"] == "p@x.com"
        assert meetings[0]["invitees"] == [{"name": "H", "email": "h@x.com"}]

    async def test_transcript_joined_as_speaker_lines(self):
        client = TldvClient("key")
        resp = MagicMock()
        resp.status_code = 200
        resp.content = b"{}"
        resp.json = MagicMock(return_value={"data": [
            {"speaker": "Alex", "text": "Let's start."},
            {"speaker": "Jordan", "text": "Pricing first."},
            {"speaker": "", "text": "(noise)"},
        ]})
        client._raw_get = AsyncMock(return_value=resp)
        text = await client.get_transcript_text("a1")
        assert text == "Alex: Let's start.\nJordan: Pricing first.\n(noise)"

    async def test_free_plan_403_is_flagged_not_retried_as_pending(self):
        """tl;dv refuses transcripts of meetings organized by Free-plan
        users (live 403, 2026-07-22) — must be distinguishable from 'still
        processing'."""
        client = TldvClient("key")
        resp = MagicMock()
        resp.status_code = 403
        resp.text = '{"name":"ForbiddenError"}'
        client._raw_get = AsyncMock(return_value=resp)
        assert await client.get_transcript_text("a1") == "__forbidden__"

    async def test_unconfigured_client_reports_it(self):
        assert not TldvClient("").is_configured
        assert TldvClient("k").is_configured
