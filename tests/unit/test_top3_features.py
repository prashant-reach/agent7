"""Founder scorecard + external-thread tracker + external meeting prep.

The 2026-07-21 top-3 build: (1) Monday company-pulse DM to the founder,
(2) who-owes-whom-a-reply tracking for conversations with people outside
Acme, (3) meeting prep that knows who the external party is.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.consolidation.jobs.external_threads import ExternalThreadsJob
from agent7.consolidation.jobs.founder_scorecard import FounderScorecardJob
from agent7.consolidation.jobs.meeting_prep import MeetingPrepJob

pytestmark = [pytest.mark.asyncio]


def _fake_redis(preloaded=None):
    store = dict(preloaded or {})
    r = MagicMock()
    r.cache_get = AsyncMock(side_effect=lambda k: store.get(k))

    async def _set(k, v, ttl=None):
        store[k] = v
    r.cache_set = AsyncMock(side_effect=_set)
    r.can_send_proactive_message = AsyncMock(return_value=True)
    r.record_proactive_message_sent = AsyncMock()
    return r, store


# ── Founder scorecard ────────────────────────────────────────────────


def _scorecard_job():
    pg = MagicMock()
    pg.find_identity_by_email = AsyncMock(return_value="UALEX")
    pg.get_recent_decisions = AsyncMock(return_value=[
        {"summary": "Usage-based pricing for Acme", "decided_at": "2026-07-18"},
    ])
    pg.get_action_item_week_stats = AsyncMock(return_value={
        "created": 12, "completed": 9, "open_total": 7,
        "open_by_owner": [{"user_id": "UHARSH", "name": "Jordan", "count": 4}],
    })
    pg.log_proactive_message = AsyncMock()
    gh = MagicMock()
    gh.weekly_stats = AsyncMock(return_value={"merged_prs": 14, "top_authors": ["jordan"]})
    tldv = MagicMock()
    tldv.is_configured = True
    tldv.list_meetings = AsyncMock(return_value=[
        {"id": "m1", "name": "Acme sync", "happened_at": "", "invitees": []},
    ])
    tools = MagicMock()

    async def _exec(name, args, entity_id=None):
        if name == "aws_cost_report":
            return "Total: $42.10 (ECS $20, RDS $15, EC2 $7)"
        return {"events": [{"summary": "Board prep", "status": "confirmed",
                            "start": {"dateTime": "2026-07-22T10:00:00+05:30"}}]}
    tools.execute_tool = AsyncMock(side_effect=_exec)
    agent = MagicMock()
    r = MagicMock()
    r.text = "*Scorecard* — 14 PRs merged, 9/12 items done. Watch Jordan's load."
    agent.run_agentic_loop = AsyncMock(return_value=r)
    redis, _ = _fake_redis()
    return FounderScorecardJob(
        postgres=pg, redis=redis, agent_engine=agent, tool_registry=tools,
        github_stats=gh, tldv_client=tldv,
        recipient_email="hello@example.com",
    ), agent


class TestFounderScorecard:
    async def test_gathers_all_sections_and_dms_founder(self):
        job, agent = _scorecard_job()
        with patch("agent7.tools.mcp_servers.internal_tools.send_proactive_dm",
                   AsyncMock(return_value={"ok": True, "channel": "D1"})) as dm:
            out = await job.run()
        assert out["sent"] is True
        assert out["sections"] == 6  # github, decisions, items, tldv, spend, week ahead
        assert dm.await_args.args[0] == "UALEX"
        # The model saw the deterministic numbers
        context = agent.run_agentic_loop.await_args.kwargs["messages"][0]["content"]
        assert "completed last 7d: 9" in context and "$42.10" in context

    async def test_unconfigured_is_noop(self):
        job, _ = _scorecard_job()
        job.recipient_email = ""
        assert (await job.run())["error"] == "not_configured"


# ── External threads ─────────────────────────────────────────────────


def _mail(days_ago, sender, to, subject, thread):
    return {
        "threadId": thread, "from": sender, "to": to, "subject": subject,
        "date": format_datetime(datetime.now(UTC) - timedelta(days=days_ago)),
        "snippet": "…",
    }


def _threads_job(messages, redis=None):
    pg = MagicMock()
    pg.get_all_user_identities = AsyncMock(return_value=[
        {"slack_id": "UHARSH", "email": "jordan.lee@example.com"},
    ])
    pg.log_proactive_message = AsyncMock()
    google = MagicMock()
    google.gmail_fetch_emails = AsyncMock(return_value={"messages": messages})
    if redis is None:
        redis, _ = _fake_redis()
    return ExternalThreadsJob(
        postgres=pg, redis=redis, google_client=google,
        domain="example.com", bot_email="agent7@example.com",
    )


class TestExternalThreads:
    async def test_unanswered_external_mail_nudges_owner(self):
        job = _threads_job([
            _mail(4, "Ravi <ravi@acmevc.com>", "jordan.lee@example.com",
                  "Term sheet questions", "t1"),
        ])
        with patch("agent7.tools.mcp_servers.internal_tools.send_proactive_dm",
                   AsyncMock(return_value={"ok": True, "channel": "D1"})) as dm, \
             patch("agent7.consolidation.jobs.external_threads.is_quiet_hours",
                   return_value=False):
            out = await job.run()
        assert out == {"threads_flagged": 1, "nudges_sent": 1}
        text = dm.await_args.args[1]
        assert "Waiting on you" in text and "ravi@acmevc.com" in text and "4d" in text

    async def test_our_unanswered_mail_suggests_bump(self):
        job = _threads_job([
            _mail(6, "jordan.lee@example.com", "priya@partner.io",
                  "Pilot proposal", "t2"),
        ])
        with patch("agent7.tools.mcp_servers.internal_tools.send_proactive_dm",
                   AsyncMock(return_value={"ok": True, "channel": "D1"})) as dm, \
             patch("agent7.consolidation.jobs.external_threads.is_quiet_hours",
                   return_value=False):
            out = await job.run()
        assert out["nudges_sent"] == 1
        assert "Gone quiet" in dm.await_args.args[1]
        assert "draft a bump" in dm.await_args.args[1]

    async def test_recent_and_answered_threads_are_left_alone(self):
        job = _threads_job([
            # external wrote yesterday — not stale yet
            _mail(1, "Ravi <ravi@acmevc.com>", "jordan.lee@example.com",
                  "Quick q", "t3"),
            # we replied last, only 2 days ago
            _mail(2, "jordan.lee@example.com", "priya@partner.io",
                  "Pilot", "t4"),
        ])
        with patch("agent7.tools.mcp_servers.internal_tools.send_proactive_dm",
                   AsyncMock()) as dm, \
             patch("agent7.consolidation.jobs.external_threads.is_quiet_hours",
                   return_value=False):
            out = await job.run()
        assert out == {"threads_flagged": 0, "nudges_sent": 0}
        dm.assert_not_awaited()

    async def test_noise_and_internal_threads_are_filtered(self):
        job = _threads_job([
            _mail(5, "no-reply@notifications.stripe.com",
                  "jordan.lee@example.com", "Your invoice", "t5"),
            _mail(5, "alex.morgan@example.com",
                  "jordan.lee@example.com", "internal thing", "t6"),
            _mail(5, "Calendar <calendar-notification@google.com>",
                  "jordan.lee@example.com", "Invitation: sync", "t7"),
        ])
        with patch("agent7.tools.mcp_servers.internal_tools.send_proactive_dm",
                   AsyncMock()) as dm, \
             patch("agent7.consolidation.jobs.external_threads.is_quiet_hours",
                   return_value=False):
            out = await job.run()
        assert out["threads_flagged"] == 0
        dm.assert_not_awaited()

    async def test_nudged_threads_cool_down_72h(self):
        redis, store = _fake_redis({"extthread:UHARSH:t1": "nudged"})
        job = _threads_job([
            _mail(4, "ravi@acmevc.com", "jordan.lee@example.com",
                  "Term sheet", "t1"),
        ], redis=redis)
        with patch("agent7.tools.mcp_servers.internal_tools.send_proactive_dm",
                   AsyncMock()) as dm, \
             patch("agent7.consolidation.jobs.external_threads.is_quiet_hours",
                   return_value=False):
            out = await job.run()
        assert out["nudges_sent"] == 0
        dm.assert_not_awaited()


# ── Meeting prep: external awareness ─────────────────────────────────


class TestMeetingPrepExternal:
    async def test_external_attendees_detected(self):
        attendees = [
            {"email": "jordan.lee@example.com"},
            {"email": "ravi@acmevc.com"},
            {"email": "room-3@resource.calendar.google.com"},
        ]
        assert MeetingPrepJob._external_emails(attendees) == {"ravi@acmevc.com"}

    async def test_external_meeting_gets_web_and_email_context(self):
        job = MeetingPrepJob(
            postgres=MagicMock(), redis=MagicMock(), agent_engine=MagicMock(),
            tool_registry=MagicMock(),
        )
        job.postgres.get_open_action_items = AsyncMock(return_value=[])
        job.postgres.get_recent_decisions = AsyncMock(return_value=[])

        async def _exec(name, args, entity_id=None):
            if name == "web_search":
                return "AcmeVC is an early-stage fintech fund; raised Fund III in May."
            if name == "gmail_fetch_emails":
                return {"messages": [{"date": "Mon, 20 Jul 2026", "from": "ravi@acmevc.com",
                                      "subject": "Term sheet", "snippet": "sending redlines"}]}
            return {}
        job.tools.execute_tool = AsyncMock(side_effect=_exec)

        context = await job._gather_meeting_context("U1", {
            "summary": "Globex <> Acme", "description": "",
            "attendees": [{"email": "ravi@acmevc.com"},
                          {"email": "jordan.lee@example.com"}],
        })
        assert "EXTERNAL MEETING with: ravi@acmevc.com" in context
        assert "AcmeVC is an early-stage fintech fund" in context
        assert "Term sheet" in context

    async def test_internal_meeting_skips_web_search(self):
        job = MeetingPrepJob(
            postgres=MagicMock(), redis=MagicMock(), agent_engine=MagicMock(),
            tool_registry=MagicMock(),
        )
        job.postgres.get_open_action_items = AsyncMock(return_value=[])
        job.postgres.get_recent_decisions = AsyncMock(return_value=[])
        job.tools.execute_tool = AsyncMock(return_value={})
        context = await job._gather_meeting_context("U1", {
            "summary": "Standup", "description": "daily",
            "attendees": [{"email": "jordan.lee@example.com"}],
        })
        assert "EXTERNAL MEETING" not in context
        for call in job.tools.execute_tool.await_args_list:
            assert call.args[0] != "web_search"
