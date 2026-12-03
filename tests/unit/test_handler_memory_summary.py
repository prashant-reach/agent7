"""Unit tests for Agent7RequestHandler._archive_dropped_turns — the fix for
conversation_summary never being populated when recent_turns is trimmed."""

from __future__ import annotations

from agent7.handler import Agent7RequestHandler
from agent7.models.working import WorkingMemoryState


def _session(**overrides) -> WorkingMemoryState:
    defaults = dict(session_id="s1", user_id="u1")
    defaults.update(overrides)
    return WorkingMemoryState(**defaults)


class TestArchiveDroppedTurns:
    def test_noop_on_empty_dropped_turns(self):
        session_state = _session()
        Agent7RequestHandler._archive_dropped_turns(session_state, [])
        assert session_state.conversation_summary == ""

    def test_populates_empty_summary(self):
        session_state = _session()
        dropped = [{"user": "What's our Q3 budget?", "assistant": "It's $50k."}]

        Agent7RequestHandler._archive_dropped_turns(session_state, dropped)

        assert "What's our Q3 budget?" in session_state.conversation_summary
        assert "$50k" in session_state.conversation_summary

    def test_appends_to_existing_summary_rather_than_overwriting(self):
        session_state = _session(conversation_summary="Earlier: discussed hiring plan.")
        dropped = [{"user": "Any update on the offer?", "assistant": "Sent it yesterday."}]

        Agent7RequestHandler._archive_dropped_turns(session_state, dropped)

        assert "discussed hiring plan" in session_state.conversation_summary
        assert "Any update on the offer?" in session_state.conversation_summary

    def test_summary_is_bounded_and_does_not_grow_unbounded(self):
        session_state = _session(
            conversation_summary="x" * Agent7RequestHandler._MAX_CONVERSATION_SUMMARY_CHARS
        )
        dropped = [{"user": "y" * 200, "assistant": "z" * 200}]

        Agent7RequestHandler._archive_dropped_turns(session_state, dropped)

        assert (
            len(session_state.conversation_summary)
            <= Agent7RequestHandler._MAX_CONVERSATION_SUMMARY_CHARS
        )
        # Newest content survives the truncation, not the oldest.
        assert "y" * 50 in session_state.conversation_summary

    def test_skips_turns_with_no_text(self):
        session_state = _session()
        dropped = [{"user": "", "assistant": ""}, {}]

        Agent7RequestHandler._archive_dropped_turns(session_state, dropped)

        assert session_state.conversation_summary == ""
