"""Tests for the propose-then-confirm approval flow in Agent7RequestHandler.

Real incident: the Slack tool-approval flow never worked — MessageBus.
request_approval() waited on a Future up to 300s that nothing ever resolved,
because no code anywhere posted the Slack interactive Approve/Deny message
the old design assumed would exist. Fixed by having Agent7Engine.
run_agentic_loop describe the drafted action and ask the user to confirm in
plain language instead (AgentLoopResult.pending_action) — this file tests
the handler.py half of that fix: persisting pending_action into
session_state.scratchpad, and executing it directly on the next turn if the
user's reply reads as a confirmation.
"""

from __future__ import annotations

import asyncio
import copy
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.channels.models import AgentResponse, UnifiedMessage
from agent7.engine.agent import AgentLoopResult
from agent7.handler import Agent7RequestHandler
from agent7.models.sensory import ChannelType
from agent7.models.working import WorkingMemoryState

pytestmark = [pytest.mark.asyncio]


def _make_message(text: str = "hello") -> UnifiedMessage:
    return UnifiedMessage(
        channel=ChannelType.SLACK,
        channel_id="C123",
        user_id="U123",
        thread_id="dm:D123",
        text=text,
    )


def _make_session_state(**overrides) -> WorkingMemoryState:
    defaults = dict(session_id="dm:D123", user_id="U123")
    defaults.update(overrides)
    return WorkingMemoryState(**defaults)


async def _noop_trace_event(**kwargs):
    pass


class TestLooksLikeConfirmation:
    @pytest.mark.parametrize("text", [
        "send", "Send", "SEND", "send it", "yes", "Yes!", "go ahead",
        "do it", "confirmed", "confirm", "approve", "approved", "yep",
        "yeah", "yes please", "go for it", "ok send it.",
    ])
    def test_matches_known_confirmation_phrases(self, text):
        assert Agent7RequestHandler._looks_like_confirmation(text) is True

    @pytest.mark.parametrize("text", [
        "what's on my calendar today",
        "yes but wait, let me check first",
        "send me the report next week",
        "no", "cancel", "actually don't", "", "   ",
    ])
    def test_does_not_match_unrelated_or_hedged_text(self, text):
        """Conservative by design: a confirmation-adjacent word embedded in a
        longer, non-affirming reply must NOT trigger execution of a stale
        drafted action — false negatives (falling through to the normal
        pipeline) are the safe failure mode here, not false positives."""
        assert Agent7RequestHandler._looks_like_confirmation(text) is False

    def test_matches_when_slack_prepends_conversation_history(self):
        """Real production shape: slack_adapter.py's _fetch_thread_context/
        _fetch_channel_context prepend prior conversation history ahead of
        the user's actual text, separated by a blank line, before the
        message ever reaches the handler — the bare 'send' the user typed
        must still match, not just the raw phrase in isolation (this is the
        exact scenario from the original incident: a follow-up reply to an
        ongoing 1:1 DM)."""
        text = (
            "[Thread context — messages before yours. Today is Friday.]\n"
            "[10:01 AM] <@U123>: send email to alex\n"
            "[10:01 AM] Agent 7: Here's the draft — reply 'send' to confirm.\n"
            "[End of thread context]\n\n"
            "send"
        )
        assert Agent7RequestHandler._looks_like_confirmation(text) is True

    def test_does_not_match_when_the_actual_reply_is_not_a_confirmation(self):
        """Same prepended-history shape, but the user's real reply isn't a
        confirmation — must not match just because the history block
        happens to contain confirmation-adjacent words."""
        text = (
            "[Recent messages in this conversation.]\n"
            "[10:01 AM] <@U123>: send email to alex\n"
            "[10:01 AM] Agent 7: Here's the draft — reply 'send' to confirm.\n"
            "[End of recent context]\n\n"
            "actually, let me check the numbers first"
        )
        assert Agent7RequestHandler._looks_like_confirmation(text) is False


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
    handler.tools.execute = AsyncMock(return_value="Email sent.")
    handler.redis.save_working_memory = AsyncMock()
    handler.redis.acquire_lock = AsyncMock(return_value=True)
    handler.redis.release_lock = AsyncMock(return_value=True)
    handler.feedback.process_turn = AsyncMock(return_value=[])
    handler.postgres.mark_episode_accessed = AsyncMock()
    handler.user_learning.update_from_session = AsyncMock()
    handler._quick_extract_action_items = MagicMock(return_value=[])
    handler._close_completed_items_from_message = AsyncMock(return_value=0)
    handler._sync_goal_thread = AsyncMock()
    handler._persist_turn_to_memory = AsyncMock(return_value=True)
    # Needed by _continue_after_confirmed_action, which every
    # _execute_pending_action call now goes through on the success path.
    handler.user_learning.get_or_create_profile = AsyncMock(
        return_value=MagicMock(name="Test User", role="", communication_style=MagicMock(value="neutral"))
    )
    handler.tools.get_all_tool_schemas = MagicMock(return_value=[])
    handler.tools.get_connected_toolkits = MagicMock(return_value=set())
    handler.agent.run_agentic_loop = AsyncMock(
        return_value=AgentLoopResult(text="Done.", pending_action=None)
    )
    return handler


class TestExecutePendingAction:
    """Direct tests of the extracted _execute_pending_action method — the
    piece that runs a drafted action once the user confirms it."""

    async def test_executes_the_stored_tool_directly_bypassing_policy(self):
        handler = _make_handler()
        session_state = _make_session_state()
        message = _make_message("send")

        response = await handler._execute_pending_action(
            {"tool_name": "GMAIL_SEND_EMAIL", "tool_input": {"to": "ceo@company.com"}},
            message, session_state, "dm:D123", _noop_trace_event,
        )

        # No PolicyEngine round-trip — the user's confirmation IS the approval.
        handler.tools.execute.assert_awaited_once_with(
            "GMAIL_SEND_EMAIL", {"to": "ceo@company.com"}, user_id="U123",
        )
        # The reply comes from the continuation model call, not the raw tool
        # result — see test_continuation_lets_model_act_on_the_confirmed_result.
        assert response.text == "Done."
        assert response.thread_id == "dm:D123"

    async def test_continuation_lets_model_act_on_the_confirmed_result(self):
        """After a confirmed action executes, the model gets one more turn
        with the result — so it can continue whatever it had planned next
        (e.g. notifying people) instead of the turn just ending on the raw
        tool result. Real incident: without this, a confirmed calendar
        event never triggered the Slack notifications the model had
        intended to send after it."""
        handler = _make_handler()
        handler.tools.execute = AsyncMock(return_value={"event_id": "evt_1", "status": "confirmed"})
        handler.agent.run_agentic_loop = AsyncMock(
            return_value=AgentLoopResult(
                text="Created the event and notified Alex and Sam.",
                pending_action=None,
            )
        )
        session_state = _make_session_state()
        message = _make_message("send")

        response = await handler._execute_pending_action(
            {"tool_name": "GOOGLESUPER_CREATE_EVENT", "tool_input": {"summary": "Sync"}},
            message, session_state, "dm:D123", _noop_trace_event,
        )

        assert response.text == "Created the event and notified Alex and Sam."
        handler.agent.run_agentic_loop.assert_awaited_once()
        call_kwargs = handler.agent.run_agentic_loop.await_args.kwargs
        assert call_kwargs["user_id"] == "U123"
        assert "GOOGLESUPER_CREATE_EVENT" in call_kwargs["system_prompt"]
        assert "evt_1" in call_kwargs["system_prompt"]
        # The confirming message itself is the last turn in the conversation.
        assert call_kwargs["messages"][-1] == {"role": "user", "content": "send"}

    async def test_continuation_failure_to_execute_skips_the_continuation_call(self):
        """A failed tool execution has nothing sensible to continue from —
        the continuation model call must not run at all on the error path."""
        handler = _make_handler()
        handler.tools.execute = AsyncMock(side_effect=RuntimeError("Composio down"))
        session_state = _make_session_state()
        message = _make_message("send")

        await handler._execute_pending_action(
            {"tool_name": "GMAIL_SEND_EMAIL", "tool_input": {}},
            message, session_state, "dm:D123", _noop_trace_event,
        )

        handler.agent.run_agentic_loop.assert_not_awaited()

    async def test_continuations_new_pending_action_is_persisted(self):
        """If the continuation itself drafts another approval-gated action
        (e.g. delete a conflicting event), it must be persisted the same way
        a normal turn's pending_action would be — same confirm mechanism,
        no separate handling needed."""
        handler = _make_handler()
        handler.agent.run_agentic_loop = AsyncMock(
            return_value=AgentLoopResult(
                text="Created the event. Want me to delete the conflicting one too?",
                pending_action={
                    "tool_name": "GOOGLECALENDAR_DELETE_EVENT",
                    "tool_input": {"event_id": "evt_old"},
                    "user_id": "U123",
                },
            )
        )
        session_state = _make_session_state()
        message = _make_message("send")

        await handler._execute_pending_action(
            {"tool_name": "GOOGLESUPER_CREATE_EVENT", "tool_input": {}},
            message, session_state, "dm:D123", _noop_trace_event,
        )

        assert session_state.scratchpad["pending_approval"] == {
            "tool_name": "GOOGLECALENDAR_DELETE_EVENT",
            "tool_input": {"event_id": "evt_old"},
            "user_id": "U123",
            "drafted_at_turn": 0,
        }

    async def test_continuations_new_pending_action_is_saved_synchronously(self):
        """A pending_action drafted by the continuation must reach Redis
        before the reply is returned, not only via the deferred background
        phases — otherwise an immediate follow-up confirmation could read a
        stale snapshot that doesn't have it yet and silently fall through to
        the normal pipeline instead of confirming it."""
        handler = _make_handler()
        handler.agent.run_agentic_loop = AsyncMock(
            return_value=AgentLoopResult(
                text="Created the event. Delete the conflicting one too?",
                pending_action={
                    "tool_name": "GOOGLECALENDAR_DELETE_EVENT",
                    "tool_input": {"event_id": "evt_old"},
                    "user_id": "U123",
                },
            )
        )
        session_state = _make_session_state()
        message = _make_message("send")

        await handler._execute_pending_action(
            {"tool_name": "GOOGLESUPER_CREATE_EVENT", "tool_input": {}},
            message, session_state, "dm:D123", _noop_trace_event,
        )

        # Asserted before any asyncio.sleep(0) — proves this is a synchronous
        # save, not something only the backgrounded post-response phases did.
        handler.redis.save_working_memory.assert_awaited_with(session_state)

    async def test_continuation_failure_falls_back_to_raw_result_not_generic_error(self):
        """The confirmed tool call already succeeded by the time the
        continuation runs — if the continuation itself blows up (model call
        fails, profile lookup fails, etc.), the user must not be told the
        action failed. Falls back to the tool's raw result instead of a
        misleading 'something went wrong' message."""
        handler = _make_handler()
        handler.tools.execute = AsyncMock(return_value="Event created: evt_123")
        handler.agent.run_agentic_loop = AsyncMock(side_effect=RuntimeError("model call failed"))
        session_state = _make_session_state()
        message = _make_message("send")

        response = await handler._execute_pending_action(
            {"tool_name": "GOOGLESUPER_CREATE_EVENT", "tool_input": {}},
            message, session_state, "dm:D123", _noop_trace_event,
        )

        assert response.text == "Event created: evt_123"
        assert "went wrong" not in response.text.lower()

    async def test_continuation_failure_still_records_the_turn(self):
        """Even when the continuation fails, the turn must still be recorded
        (turn_count/recent_turns/memory persistence) — the confirmed action
        really did happen and shouldn't vanish from conversation history."""
        handler = _make_handler()
        handler.agent.run_agentic_loop = AsyncMock(side_effect=RuntimeError("model call failed"))
        session_state = _make_session_state()
        message = _make_message("send")

        await handler._execute_pending_action(
            {"tool_name": "GMAIL_SEND_EMAIL", "tool_input": {}},
            message, session_state, "dm:D123", _noop_trace_event,
        )
        await asyncio.sleep(0)  # let the background task run

        assert session_state.turn_count == 1
        assert session_state.recent_turns[-1]["assistant"] == "Email sent."

    async def test_tool_execution_failure_returns_readable_error_not_raise(self):
        handler = _make_handler()
        handler.tools.execute = AsyncMock(side_effect=RuntimeError("Composio down"))
        session_state = _make_session_state()
        message = _make_message("send")

        response = await handler._execute_pending_action(
            {"tool_name": "GMAIL_SEND_EMAIL", "tool_input": {}},
            message, session_state, "dm:D123", _noop_trace_event,
        )

        assert "Composio down" in response.text

    async def test_missing_tool_name_does_not_raise(self):
        """Defensive: a malformed/emptied pending_action must degrade to a
        readable error rather than crashing the request."""
        handler = _make_handler()
        handler.tools.execute = AsyncMock(side_effect=KeyError("tool_name"))
        session_state = _make_session_state()
        message = _make_message("send")

        response = await handler._execute_pending_action(
            {}, message, session_state, "dm:D123", _noop_trace_event,
        )

        assert isinstance(response, AgentResponse)

    async def test_records_the_turn_via_background_post_response_phases(self):
        handler = _make_handler()
        session_state = _make_session_state()
        message = _make_message("send")

        await handler._execute_pending_action(
            {"tool_name": "GMAIL_SEND_EMAIL", "tool_input": {}},
            message, session_state, "dm:D123", _noop_trace_event,
        )
        await asyncio.sleep(0)  # let the background task run

        assert session_state.turn_count == 1
        assert session_state.recent_turns[-1]["assistant"] == "Done."
        handler.redis.save_working_memory.assert_awaited()


def _pending_action_session_state(*, drafted_at_turn: int = 0, **overrides) -> WorkingMemoryState:
    """A session_state carrying an unconfirmed pending_approval drafted by
    U123, matching what handler.py's persistence stamp would produce."""
    session_state = _make_session_state(**overrides)
    session_state.scratchpad["pending_approval"] = {
        "tool_name": "GMAIL_SEND_EMAIL",
        "tool_input": {"to": "ceo@company.com"},
        "user_id": "U123",
        "drafted_at_turn": drafted_at_turn,
    }
    return session_state


class TestHandleInnerConfirmationShortCircuit:
    """Confirms _handle_inner's early-exit branch: a confirming reply to a
    pending action skips the entire retrieve/assemble/EXECUTE pipeline."""

    async def test_confirmed_pending_action_short_circuits_before_retrieval(self):
        handler = _make_handler()
        handler.redis.store_sensory_frame = AsyncMock()
        handler.redis.track_session_activity = AsyncMock()
        session_state = _pending_action_session_state()
        # Real RedisStore.get_working_memory deserializes a fresh object per
        # call — the second call (the lock re-check) must NOT share identity
        # with the first, or popping from session_state would silently also
        # clear the "still pending" copy and the test wouldn't catch a
        # regression in the re-check logic.
        handler.redis.get_working_memory = AsyncMock(
            side_effect=[session_state, copy.deepcopy(session_state)]
        )
        handler.postgres.get_goal_thread = AsyncMock(return_value=None)
        handler.agent.run_agentic_loop = AsyncMock()
        handler._execute_pending_action = AsyncMock(
            return_value=AgentResponse(text="Email sent.", thread_id="dm:D123")
        )

        message = _make_message("send")
        response = await handler._handle_inner(message)

        assert response.text == "Email sent."
        handler._execute_pending_action.assert_awaited_once()
        called_pending_action = handler._execute_pending_action.await_args.args[0]
        assert called_pending_action == {
            "tool_name": "GMAIL_SEND_EMAIL",
            "tool_input": {"to": "ceo@company.com"},
            "user_id": "U123",
            "drafted_at_turn": 0,
        }
        # Proves the short-circuit happened before the expensive pipeline —
        # neither the goal-thread lookup nor the model call ever ran.
        handler.postgres.get_goal_thread.assert_not_called()
        handler.agent.run_agentic_loop.assert_not_awaited()
        assert "pending_approval" not in session_state.scratchpad
        handler.redis.acquire_lock.assert_awaited_once()
        handler.redis.release_lock.assert_awaited_once()
        # The pop is persisted synchronously, before executing — not left to
        # the deferred background phases — so a racing confirmation's re-check
        # would see it already cleared.
        handler.redis.save_working_memory.assert_awaited_once_with(session_state)

    async def test_confirmation_from_a_different_user_in_shared_thread_is_ignored(self):
        """session_id is the Slack thread — shared by every participant in a
        group DM/channel. A user other than the one who drafted the action
        must not be able to confirm and execute it."""
        handler = _make_full_handler()
        session_state = _pending_action_session_state()  # drafted by U123
        handler.redis.get_working_memory = AsyncMock(return_value=session_state)
        handler.agent.run_agentic_loop = AsyncMock(
            return_value=AgentLoopResult(text="Sure, what's up?", pending_action=None)
        )

        message = UnifiedMessage(
            channel=ChannelType.SLACK, channel_id="C123", user_id="U_OTHER",
            thread_id="dm:D123", text="send",
        )
        response = await handler._handle_inner(message)

        handler.tools.execute.assert_not_awaited()
        handler.redis.acquire_lock.assert_not_awaited()
        handler.agent.run_agentic_loop.assert_awaited_once()
        assert "pending_approval" not in session_state.scratchpad
        assert response.text == "Sure, what's up?"

    async def test_lock_unavailable_does_not_execute_or_crash(self):
        """A concurrent confirming request already holds the per-session
        lock — this request must not execute the action a second time, and
        must degrade gracefully into the normal pipeline instead of raising."""
        handler = _make_full_handler()
        session_state = _pending_action_session_state()
        handler.redis.get_working_memory = AsyncMock(return_value=session_state)
        handler.redis.acquire_lock = AsyncMock(return_value=False)
        handler.agent.run_agentic_loop = AsyncMock(
            return_value=AgentLoopResult(text="Sure, what's up?", pending_action=None)
        )

        message = _make_message("send")
        response = await handler._handle_inner(message)

        handler.tools.execute.assert_not_awaited()
        handler.redis.release_lock.assert_not_awaited()
        handler.agent.run_agentic_loop.assert_awaited_once()

    async def test_concurrent_confirmation_already_consumed_does_not_double_execute(self):
        """The lock was acquired, but a re-check against Redis shows a
        concurrent request already consumed and cleared this exact pending
        action (classic double-send / Slack-retry race) — must not execute
        it again."""
        handler = _make_full_handler()
        session_state = _pending_action_session_state()
        already_cleared_state = copy.deepcopy(session_state)
        already_cleared_state.scratchpad.pop("pending_approval", None)
        handler.redis.get_working_memory = AsyncMock(
            side_effect=[session_state, already_cleared_state]
        )
        handler.agent.run_agentic_loop = AsyncMock(
            return_value=AgentLoopResult(text="Sure, what's up?", pending_action=None)
        )

        message = _make_message("send")
        await handler._handle_inner(message)

        handler.tools.execute.assert_not_awaited()
        handler.redis.release_lock.assert_awaited_once()
        handler.agent.run_agentic_loop.assert_awaited_once()

    async def test_stale_pending_action_beyond_turn_gap_is_not_auto_confirmed(self):
        """A drafted action that's sat unconfirmed for more than
        _MAX_PENDING_ACTION_TURN_GAP turns must not be executed even by the
        same user and even with a matching confirmation phrase — an
        unrelated 'yeah' several turns into a different conversation must
        not trigger a long-forgotten draft."""
        handler = _make_full_handler()
        session_state = _pending_action_session_state(drafted_at_turn=0)
        session_state.turn_count = 5  # well beyond the 2-turn gap
        handler.redis.get_working_memory = AsyncMock(return_value=session_state)
        handler.agent.run_agentic_loop = AsyncMock(
            return_value=AgentLoopResult(text="Sure, what's up?", pending_action=None)
        )

        message = _make_message("yeah")
        response = await handler._handle_inner(message)

        handler.tools.execute.assert_not_awaited()
        handler.redis.acquire_lock.assert_not_awaited()
        handler.agent.run_agentic_loop.assert_awaited_once()
        assert "pending_approval" not in session_state.scratchpad
        assert response.text == "Sure, what's up?"

    async def test_pending_action_within_turn_gap_still_confirms(self):
        """A confirmation within the allowed turn gap must still work —
        the staleness guard shouldn't be so aggressive it breaks the normal
        one-turn-later confirmation."""
        handler = _make_handler()
        handler.redis.store_sensory_frame = AsyncMock()
        handler.redis.track_session_activity = AsyncMock()
        session_state = _pending_action_session_state(drafted_at_turn=0)
        session_state.turn_count = 2  # exactly at the gap boundary
        handler.redis.get_working_memory = AsyncMock(
            side_effect=[session_state, copy.deepcopy(session_state)]
        )
        handler.postgres.get_goal_thread = AsyncMock(return_value=None)
        handler.agent.run_agentic_loop = AsyncMock()
        handler._execute_pending_action = AsyncMock(
            return_value=AgentResponse(text="Email sent.", thread_id="dm:D123")
        )

        message = _make_message("send")
        response = await handler._handle_inner(message)

        assert response.text == "Email sent."
        handler._execute_pending_action.assert_awaited_once()


def _make_full_handler() -> Agent7RequestHandler:
    """A handler with the *entire* 7-phase pipeline mocked to a graceful
    happy path, for the two tests below that need _handle_inner to run to
    completion rather than short-circuit."""
    handler = _make_handler()
    handler.redis.store_sensory_frame = AsyncMock()
    handler.redis.track_session_activity = AsyncMock()
    handler.postgres.get_goal_thread = AsyncMock(return_value=None)
    handler.retriever.retrieve = AsyncMock(return_value=[])
    handler.user_learning.get_or_create_profile = AsyncMock(
        return_value=MagicMock(communication_style=MagicMock(value="neutral"))
    )
    handler.user_learning.build_operating_manual = AsyncMock(return_value=[])
    handler.proactive.generate_pre_context = AsyncMock(return_value=[])
    handler.proactive.generate_suggestions = AsyncMock(return_value=[])
    handler.tools.get_all_tool_schemas = MagicMock(return_value=[])
    handler.tools.get_connected_toolkits = MagicMock(return_value=set())
    return handler


class TestHandleInnerNonConfirmationFallsThrough:
    """A reply that doesn't read as a confirmation must clear the stale
    pending action (so it can't fire later on an unrelated message) but
    otherwise proceed through the normal pipeline."""

    async def test_stale_pending_action_is_cleared_and_normal_pipeline_runs(self):
        handler = _make_full_handler()
        session_state = _make_session_state()
        session_state.scratchpad["pending_approval"] = {
            "tool_name": "GMAIL_SEND_EMAIL", "tool_input": {"to": "old@company.com"},
        }
        handler.redis.get_working_memory = AsyncMock(return_value=session_state)
        handler.agent.run_agentic_loop = AsyncMock(
            return_value=AgentLoopResult(text="Sure, what's up?", pending_action=None)
        )

        message = _make_message("what's on my calendar today")
        response = await handler._handle_inner(message)

        handler.agent.run_agentic_loop.assert_awaited_once()
        assert "pending_approval" not in session_state.scratchpad
        assert response.text == "Sure, what's up?"

    async def test_new_pending_action_from_loop_result_is_persisted_to_scratchpad(self):
        handler = _make_full_handler()
        session_state = _make_session_state()
        handler.redis.get_working_memory = AsyncMock(return_value=session_state)
        handler.agent.run_agentic_loop = AsyncMock(
            return_value=AgentLoopResult(
                text="Here's the draft — reply 'send' to confirm.",
                pending_action={"tool_name": "GMAIL_SEND_EMAIL", "tool_input": {"to": "ceo@company.com"}},
            )
        )

        message = _make_message("email the ceo about the budget")
        response = await handler._handle_inner(message)

        assert session_state.scratchpad["pending_approval"] == {
            "tool_name": "GMAIL_SEND_EMAIL", "tool_input": {"to": "ceo@company.com"},
            "drafted_at_turn": 0,
        }
        assert "confirm" in response.text.lower()
