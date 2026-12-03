"""Calendar auto-invite + MoM approval gate (Alex's 2026-07-21 asks).

1. hello@example.com goes on every real meeting invite regardless of
   organizer — EXCEPT meetings where Sam is the only internal
   participant, and except personal blocks with no other attendees.
2. No MoM reaches the meeting-notes channel without the approver's
   "post it" — the tools enforce the approver identity themselves.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.consolidation.jobs.calendar_auto_invite import CalendarAutoInviteJob
from agent7.tools.mom_approval import queue_mom_for_approval, register_mom_approval_tools
from agent7.tools.registry import ToolRegistry

pytestmark = [pytest.mark.asyncio]

HELLO = "hello@example.com"
SAM = "sam.carter@example.com"
JORDAN = "jordan.lee@example.com"


def _fake_redis(preloaded: dict | None = None):
    store = dict(preloaded or {})
    r = MagicMock()
    r.cache_get = AsyncMock(side_effect=lambda k: store.get(k))

    async def _set(k, v, ttl=None):
        store[k] = v
    r.cache_set = AsyncMock(side_effect=_set)
    return r, store


def _event(eid, organizer, attendees, status="confirmed"):
    return {
        "id": eid, "status": status, "summary": f"evt {eid}",
        "organizer": {"email": organizer},
        "attendees": [{"email": a} for a in attendees],
    }


def _invite_job(events_by_user, redis=None):
    pg = MagicMock()
    pg.get_all_user_identities = AsyncMock(return_value=[
        {"slack_id": "U1", "email": JORDAN},
        {"slack_id": "U2", "email": SAM},
    ])
    google = MagicMock()

    async def _find(user_email, **kw):
        return {"events": events_by_user.get(user_email, [])}
    google.calendar_find_events = AsyncMock(side_effect=_find)
    google.calendar_add_attendees = AsyncMock(
        return_value={"status": "updated", "added": [HELLO]})
    if redis is None:
        redis, _ = _fake_redis()
    return CalendarAutoInviteJob(
        postgres=pg, redis=redis, google_client=google,
        invite_email=HELLO, solo_exempt=SAM,
        bot_email="agent7@example.com",
    ), google


class TestAutoInvite:
    async def test_adds_hello_to_normal_meeting(self):
        job, google = _invite_job({
            JORDAN: [_event("e1", JORDAN, [JORDAN, "ext@client.com"])],
        })
        out = await job.run()
        assert out["events_updated"] == 1
        args = google.calendar_add_attendees.await_args
        assert args.args[0] == JORDAN and args.args[2] == [HELLO]

    async def test_sam_solo_internal_meeting_is_exempt(self):
        job, google = _invite_job({
            SAM: [_event("e2", SAM, [SAM, "ext@client.com"])],
        })
        out = await job.run()
        assert out["events_updated"] == 0
        google.calendar_add_attendees.assert_not_awaited()

    async def test_sam_plus_other_internal_gets_hello(self):
        job, google = _invite_job({
            SAM: [_event("e3", SAM, [SAM, JORDAN])],
        })
        out = await job.run()
        assert out["events_updated"] == 1

    async def test_external_organizer_still_gets_hello_via_owner_copy(self):
        """'irrespective of who created the invite' — acting user falls back
        to the internal calendar owner when the organizer is external."""
        job, google = _invite_job({
            JORDAN: [_event("e4", "ext@client.com", ["ext@client.com", JORDAN])],
        })
        out = await job.run()
        assert out["events_updated"] == 1
        assert google.calendar_add_attendees.await_args.args[0] == JORDAN

    async def test_personal_blocks_without_attendees_are_skipped(self):
        job, google = _invite_job({
            JORDAN: [{"id": "e5", "status": "confirmed", "summary": "Focus",
                     "organizer": {"email": JORDAN}, "attendees": []}],
        })
        out = await job.run()
        assert out["events_updated"] == 0
        google.calendar_add_attendees.assert_not_awaited()

    async def test_already_invited_and_processed_events_are_skipped(self):
        redis, store = _fake_redis()
        job, google = _invite_job({
            JORDAN: [_event("e6", JORDAN, [JORDAN, HELLO, "ext@x.com"])],
        }, redis=redis)
        out = await job.run()
        assert out["events_updated"] == 0
        assert store["autoinvite:e6"] == "already_present"

    async def test_unconfigured_is_noop(self):
        job, _ = _invite_job({})
        job.invite_email = ""
        assert (await job.run())["error"] == "not_configured"


def _approval_registry(redis):
    pg = MagicMock()
    pg.find_identity_by_email = AsyncMock(
        side_effect=lambda e: "UALEX" if e == HELLO else None)
    reg = ToolRegistry(MagicMock(), MagicMock(), pg)
    register_mom_approval_tools(reg, redis, pg, HELLO)
    return reg


class TestMomApproval:
    async def test_queue_then_approve_posts_to_channel(self):
        redis, store = _fake_redis()
        mom_id = await queue_mom_for_approval(
            redis, title="Acme sync", channel="C0AAAAAAAA1",
            text="*MoM — Acme sync*\n...", fingerprint="acme sync|2026-07-21",
        )
        assert store["mom_pending:acme sync|2026-07-21"] == mom_id
        reg = _approval_registry(redis)
        with patch("agent7.tools.mcp_servers.internal_tools.slack_send_message",
                   AsyncMock(return_value={"ok": True, "ts": "1"})) as send:
            out = await reg.execute("post_pending_mom", {"mom_id": mom_id},
                                    user_id="UALEX")
        assert "Posted the MoM" in out and "Acme sync" in out
        assert send.await_args.kwargs["channel"] == "C0AAAAAAAA1"
        # Posted marker set so no other job re-posts this meeting
        assert store["mom_channel_posted:acme sync|2026-07-21"] == "approved"

    async def test_non_approver_cannot_post_or_reject(self):
        redis, _ = _fake_redis()
        mom_id = await queue_mom_for_approval(
            redis, title="X", channel="C1", text="t")
        reg = _approval_registry(redis)
        with patch("agent7.tools.mcp_servers.internal_tools.slack_send_message",
                   AsyncMock()) as send:
            out = await reg.execute("post_pending_mom", {"mom_id": mom_id},
                                    user_id="UJORDAN")
        assert "Only <@UALEX>" in out
        send.assert_not_awaited()

    async def test_reject_drops_without_posting(self):
        redis, store = _fake_redis()
        mom_id = await queue_mom_for_approval(
            redis, title="Standup", channel="C1", text="t", fingerprint="f1")
        reg = _approval_registry(redis)
        out = await reg.execute("reject_pending_mom", {"mom_id": mom_id},
                                user_id="UALEX")
        assert "Dropped" in out
        assert json.loads(store["pending_mom_index"]) == []

    async def test_list_shows_pending(self):
        redis, _ = _fake_redis()
        await queue_mom_for_approval(redis, title="Roadmap review",
                                     channel="C1", text="t")
        reg = _approval_registry(redis)
        out = await reg.execute("list_pending_moms", {}, user_id="UALEX")
        assert "Roadmap review" in out

    async def test_unknown_id_is_honest(self):
        redis, _ = _fake_redis()
        reg = _approval_registry(redis)
        out = await reg.execute("post_pending_mom", {"mom_id": "mom_zzzzzz"},
                                user_id="UALEX")
        assert "No pending MoM" in out
