"""Cross-medium task-verifier sweep.

User complaint (2026-07-21): a task done over email (they replied!) stayed
open forever — the old detector only read Slack episodic memories. The
sweep verifies ALL open items against Slack + the assignee's Gmail (incl.
Sent) + Calendar + Drive, as the assignee, and closes what's provably done.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.consolidation.jobs.task_verifier import TaskVerifierSweepJob
from agent7.utils.completion_verify import VERIFY_PROMPT

pytestmark = [pytest.mark.asyncio]

ITEMS = [
    {"item_id": "t1", "user_id": "UHARSH",
     "description": "Reply to Ravi's email about the VC deck"},
    {"item_id": "t2", "user_id": "UHARSH",
     "description": "Prepare the Q3 budget sheet"},
    {"item_id": "t3", "user_id": "Some Name",  # name-keyed: can't impersonate
     "description": "Legacy item keyed by name"},
]


def _fake_redis(preloaded=None):
    store = dict(preloaded or {})
    r = MagicMock()
    r.cache_get = AsyncMock(side_effect=lambda k: store.get(k))

    async def _set(k, v, ttl=None):
        store[k] = v
    r.cache_set = AsyncMock(side_effect=_set)
    return r, store


def _job(verdict_text, redis=None):
    pg = MagicMock()
    pg.get_all_open_action_items = AsyncMock(return_value=[dict(i) for i in ITEMS])
    pg.mark_action_item_completed = AsyncMock()
    agent = MagicMock()
    r = MagicMock()
    r.text = verdict_text
    agent.run_agentic_loop = AsyncMock(return_value=r)
    tools = MagicMock()
    tools.get_all_tool_schemas = MagicMock(return_value=[
        {"name": "gmail_fetch_emails"}, {"name": "slack_search_messages"},
        {"name": "calendar_find_events"}, {"name": "drive_list_files"},
        {"name": "gmail_send_email"},  # write tool — must not be offered
    ])
    if redis is None:
        redis, _ = _fake_redis()
    return TaskVerifierSweepJob(
        postgres=pg, redis=redis, agent_engine=agent, tool_registry=tools,
    ), pg, agent


class TestTaskVerifierSweep:
    async def test_email_done_item_is_closed_with_evidence(self):
        job, pg, agent = _job(
            '[{"item_id": "t1", "status": "done",'
            ' "evidence": "in:sent reply to ravi@ found, sent 10:12"},'
            ' {"item_id": "t2", "status": "open", "evidence": ""}]'
        )
        out = await job.run()
        assert out["items_closed"] == 1
        pg.mark_action_item_completed.assert_awaited_once_with("t1")
        # Verification ran AS the assignee (their mailbox holds the proof)
        assert agent.run_agentic_loop.await_args.kwargs["user_id"] == "UHARSH"
        # Sent-mail guidance is part of the prompt
        assert "in:sent" in VERIFY_PROMPT

    async def test_only_read_tools_offered(self):
        job, _, agent = _job("[]")
        await job.run()
        offered = {t["name"] for t in agent.run_agentic_loop.await_args.kwargs["tool_schemas"]}
        assert "gmail_send_email" not in offered
        assert "gmail_fetch_emails" in offered

    async def test_unverified_items_stay_open(self):
        job, pg, _ = _job('[{"item_id": "t1", "status": "open", "evidence": ""}]')
        out = await job.run()
        assert out["items_closed"] == 0
        pg.mark_action_item_completed.assert_not_awaited()

    async def test_name_keyed_items_are_skipped(self):
        job, _, agent = _job("[]")
        await job.run()
        sent_lines = agent.run_agentic_loop.await_args.kwargs["messages"][0]["content"]
        assert "t3" not in sent_lines

    async def test_recently_checked_items_are_not_rechecked(self):
        redis, _ = _fake_redis({"taskverify:t1": "checked", "taskverify:t2": "checked"})
        job, pg, agent = _job("[]", redis=redis)
        out = await job.run()
        assert out["items_checked"] == 0
        agent.run_agentic_loop.assert_not_awaited()

    async def test_verifier_failure_closes_nothing(self):
        job, pg, agent = _job("not json at all")
        out = await job.run()
        assert out["items_closed"] == 0
        pg.mark_action_item_completed.assert_not_awaited()
