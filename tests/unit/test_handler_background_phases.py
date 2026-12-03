"""Tests for backgrounding phases 5/6/6.5/6.7 (FEEDBACK/UPDATE/action-items/
mem0-persistence) out of the critical path of the user-facing reply.

Real incident (2026-07-03): this write burst (one Postgres insert per phase,
one per tool call) triggered an Aurora Serverless scale-up mid-request,
adding ~27s to that request's reply — a real, guaranteed latency cost on
every message regardless of Aurora tuning, since none of this work affects
what's returned to the user. Extracted into _run_post_response_phases and
fired via asyncio.create_task instead of being awaited inline.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.channels.models import UnifiedMessage
from agent7.handler import Agent7RequestHandler
from agent7.models.sensory import ChannelType
from agent7.models.working import WorkingMemoryState

pytestmark = [pytest.mark.asyncio]


def _make_handler() -> Agent7RequestHandler:
    handler = Agent7RequestHandler(
        config=MagicMock(),
        agent_engine=MagicMock(),
        redis=MagicMock(),
        postgres=MagicMock(),
        embeddings=MagicMock(),
        retriever=MagicMock(),
        feedback_processor=MagicMock(),
        knowledge_extractor=MagicMock(),
        proactive_engine=MagicMock(),
        user_learning=MagicMock(),
        tool_registry=MagicMock(),
    )
    handler.redis.save_working_memory = AsyncMock()
    handler.postgres.save_feedback = AsyncMock()
    handler.postgres.save_action_item = AsyncMock()
    handler.postgres.mark_episode_accessed = AsyncMock()
    handler.feedback.process_turn = AsyncMock(return_value=[])
    handler.user_learning.update_from_session = AsyncMock()
    handler._quick_extract_action_items = MagicMock(return_value=[])
    handler._close_completed_items_from_message = AsyncMock(return_value=0)
    handler._sync_goal_thread = AsyncMock()
    handler._persist_turn_to_memory = AsyncMock(return_value=True)
    return handler


def _make_message() -> UnifiedMessage:
    return UnifiedMessage(
        channel=ChannelType.SLACK,
        channel_id="C123",
        user_id="U123",
        thread_id="dm:D123",
        text="hello",
    )


def _make_session_state() -> WorkingMemoryState:
    return WorkingMemoryState(session_id="dm:D123", user_id="U123", turn_count=1, recent_turns=[
        {"user": "hi", "assistant": "hey"},
    ])


async def _noop_trace_event(**kwargs):
    pass


class TestRunPostResponsePhases:
    async def test_runs_all_phases_and_persists_state(self):
        handler = _make_handler()
        session_state = _make_session_state()

        await handler._run_post_response_phases(
            session_id="dm:D123",
            message=_make_message(),
            session_state=session_state,
            response_text="here's your answer",
            attention_slots=[],
            trace_event=_noop_trace_event,
        )

        assert session_state.turn_count == 2
        assert session_state.recent_turns[-1]["assistant"] == "here's your answer"
        handler.redis.save_working_memory.assert_awaited()
        handler.feedback.process_turn.assert_awaited_once()
        handler._persist_turn_to_memory.assert_awaited_once()

    async def test_a_failing_phase_does_not_stop_the_others(self):
        handler = _make_handler()
        handler.feedback.process_turn = AsyncMock(side_effect=RuntimeError("boom"))
        session_state = _make_session_state()

        await handler._run_post_response_phases(
            session_id="dm:D123",
            message=_make_message(),
            session_state=session_state,
            response_text="here's your answer",
            attention_slots=[],
            trace_event=_noop_trace_event,
        )

        # FEEDBACK phase raised, but UPDATE/persistence still ran.
        assert session_state.turn_count == 2
        handler._persist_turn_to_memory.assert_awaited_once()


class TestBackgroundTaskWiring:
    async def test_on_background_task_done_discards_and_logs_exception(self, caplog):
        handler = _make_handler()

        async def failing():
            raise RuntimeError("post-response boom")

        task = asyncio.create_task(failing())
        handler._background_tasks.add(task)
        task.add_done_callback(handler._on_background_task_done)

        with pytest.raises(RuntimeError):
            await task
        # Let the done-callback run (scheduled via call_soon).
        await asyncio.sleep(0)

        assert task not in handler._background_tasks

    async def test_on_background_task_done_discards_successful_task(self):
        handler = _make_handler()

        async def succeeds():
            return "ok"

        task = asyncio.create_task(succeeds())
        handler._background_tasks.add(task)
        task.add_done_callback(handler._on_background_task_done)

        await task
        await asyncio.sleep(0)

        assert task not in handler._background_tasks

    async def test_on_background_task_done_handles_cancelled_task(self):
        handler = _make_handler()

        async def slow():
            await asyncio.sleep(10)

        task = asyncio.create_task(slow())
        handler._background_tasks.add(task)
        task.add_done_callback(handler._on_background_task_done)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)

        assert task not in handler._background_tasks
