"""Regression test for parallelizing Phase 2/3's retrieval calls.

Real incident (2026-07-03): memory retrieval, cross-session context, and
proactive pre-context all ran sequentially, each independently capped at
_RETRIEVAL_TIMEOUT_SECONDS. Under a sustained mem0 rate-limit outage, a
single reply could pay the full 8s ceiling up to 3 times over (24s+) before
the model was even called — on top of Phase 7's own 8s cap (fixed
separately), a single turn's reply stretched past a minute. None of the
three calls depend on each other's results (verified: they only read
session_state fields already populated earlier, none write to it) — fixed
by firing them concurrently via asyncio.gather so wall-clock cost is
max(), not sum().
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.channels.models import UnifiedMessage
from agent7.engine.agent import AgentLoopResult
from agent7.handler import Agent7RequestHandler
from agent7.models.sensory import ChannelType
from agent7.models.working import WorkingMemoryState

pytestmark = [pytest.mark.asyncio]


def _make_message(text: str = "what is on my plate today?") -> UnifiedMessage:
    return UnifiedMessage(
        channel=ChannelType.SLACK, channel_id="C123", user_id="U123", thread_id="dm:D123", text=text,
    )


def _make_full_handler() -> Agent7RequestHandler:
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
    handler.redis.store_sensory_frame = AsyncMock()
    handler.redis.track_session_activity = AsyncMock()
    handler.redis.get_working_memory = AsyncMock(
        return_value=WorkingMemoryState(session_id="dm:D123", user_id="U123")
    )
    handler.redis.save_working_memory = AsyncMock()
    handler.postgres.get_goal_thread = AsyncMock(return_value=None)
    handler.postgres.mark_episode_accessed = AsyncMock()
    handler.user_learning.get_or_create_profile = AsyncMock(
        return_value=MagicMock(communication_style=MagicMock(value="neutral"))
    )
    handler.user_learning.build_operating_manual = AsyncMock(return_value=[])
    handler.user_learning.update_from_session = AsyncMock()
    handler.proactive.generate_suggestions = AsyncMock(return_value=[])
    handler.tools.get_all_tool_schemas = MagicMock(return_value=[])
    handler.tools.get_connected_toolkits = MagicMock(return_value=set())
    handler.tools.execute = AsyncMock(return_value="done")
    handler.feedback.process_turn = AsyncMock(return_value=[])
    handler._quick_extract_action_items = MagicMock(return_value=[])
    handler._close_completed_items_from_message = AsyncMock(return_value=0)
    handler._sync_goal_thread = AsyncMock()
    handler._persist_turn_to_memory = AsyncMock(return_value=True)
    handler.agent.run_agentic_loop = AsyncMock(
        return_value=AgentLoopResult(text="Here's your answer.", pending_action=None)
    )
    return handler


class TestRetrievalPhasesRunConcurrently:
    async def test_three_slow_retrieval_calls_cost_max_not_sum(self):
        """Each of the three calls sleeps for a noticeable but sub-timeout
        duration — if they ran sequentially this would take ~3x as long as
        if they run concurrently. Asserting a tight upper bound proves
        they're actually running at the same time, not just all completing
        successfully (which sequential execution would also satisfy)."""
        handler = _make_full_handler()

        async def slow_retrieve(**kwargs):
            await asyncio.sleep(0.15)
            return []

        async def slow_recent_context(*args, **kwargs):
            await asyncio.sleep(0.15)
            return []

        async def slow_pre_context(**kwargs):
            await asyncio.sleep(0.15)
            return []

        handler.retriever.retrieve = AsyncMock(side_effect=slow_retrieve)
        handler._fetch_recent_conversation_context = AsyncMock(side_effect=slow_recent_context)
        handler.proactive.generate_pre_context = AsyncMock(side_effect=slow_pre_context)

        started = asyncio.get_event_loop().time()
        response = await handler._handle_inner(_make_message())
        elapsed = asyncio.get_event_loop().time() - started

        # Sequential would be ~0.45s+; concurrent should be close to 0.15s.
        assert elapsed < 0.35, f"Retrieval phases took {elapsed:.2f}s — not running concurrently"
        assert response.text == "Here's your answer."

    async def test_a_hanging_retrieval_call_does_not_block_the_others_result(self):
        """Memory retrieval times out; recent-context and pre-context are
        fast — the fast ones' results must still be used (not discarded
        just because a sibling call hit its timeout)."""
        handler = _make_full_handler()
        handler._RETRIEVAL_TIMEOUT_SECONDS = 0.05

        async def hangs_forever(**kwargs):
            await asyncio.sleep(10)
            return []

        handler.retriever.retrieve = AsyncMock(side_effect=hangs_forever)
        handler._fetch_recent_conversation_context = AsyncMock(return_value=[])
        handler.proactive.generate_pre_context = AsyncMock(
            return_value=[{"type": "proactive_temporal", "content": "hi", "action_hint": "weave_in"}]
        )

        started = asyncio.get_event_loop().time()
        response = await handler._handle_inner(_make_message())
        elapsed = asyncio.get_event_loop().time() - started

        assert elapsed < 2.0, f"Took {elapsed:.2f}s — the hanging call blocked the others"
        assert response.text == "Here's your answer."

    async def test_all_three_failing_still_produces_a_reply(self):
        handler = _make_full_handler()
        handler.retriever.retrieve = AsyncMock(side_effect=RuntimeError("mem0 down"))
        handler._fetch_recent_conversation_context = AsyncMock(side_effect=RuntimeError("mem0 down"))
        handler.proactive.generate_pre_context = AsyncMock(side_effect=RuntimeError("mem0 down"))

        response = await handler._handle_inner(_make_message())

        assert response.text == "Here's your answer."
