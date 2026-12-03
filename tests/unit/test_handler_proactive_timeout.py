"""The reply path must not append a proactive-suggestion trailer.

Phase 7 (PROACTIVE) used to call generate_suggestions and bolt the top
result — a raw stored memory rendered "About X: ..." — onto every reply.
It was removed entirely (2026-09-15): it surfaced personal/business facts
on unrelated messages and leaked them into shared channels. These tests
guard that the trailer stays gone and that no suggestion round runs on the
reply path. (The fast-greeting tests below are unrelated coverage that
happens to share this handler fixture.)
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.channels.models import UnifiedMessage
from agent7.engine.agent import AgentLoopResult
from agent7.handler import Agent7RequestHandler
from agent7.models.sensory import ChannelType
from agent7.models.working import WorkingMemoryState

pytestmark = [pytest.mark.asyncio]


def _make_message(text: str = "what's on my plate today?") -> UnifiedMessage:
    return UnifiedMessage(
        channel=ChannelType.SLACK, channel_id="C123", user_id="U123", thread_id="dm:D123", text=text,
    )


def _make_session_state() -> WorkingMemoryState:
    return WorkingMemoryState(session_id="dm:D123", user_id="U123")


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
    handler.redis.get_working_memory = AsyncMock(return_value=_make_session_state())
    handler.redis.save_working_memory = AsyncMock()
    handler.postgres.get_goal_thread = AsyncMock(return_value=None)
    handler.postgres.mark_episode_accessed = AsyncMock()
    handler.retriever.retrieve = AsyncMock(return_value=[])
    handler.user_learning.get_or_create_profile = AsyncMock(
        return_value=MagicMock(communication_style=MagicMock(value="neutral"))
    )
    handler.user_learning.build_operating_manual = AsyncMock(return_value=[])
    handler.user_learning.update_from_session = AsyncMock()
    handler.proactive.generate_pre_context = AsyncMock(return_value=[])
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


class TestNoProactiveTrailer:
    """The reply path no longer appends a "proactive suggestion" trailer
    (removed 2026-09-15). It used to bolt a raw stored memory — rendered
    "About X: ..." — onto EVERY reply, gated only by a semantic score > 0.7,
    so unrelated messages ("what are you ordering?") got personal/business
    facts (a pre-seed CCPS filing) dumped on the end and leaked into shared
    channels. Relevant context reaches the model via retrieval instead."""

    async def test_reply_has_no_appended_memory_trailer(self):
        handler = _make_full_handler()
        # Even if the engine WOULD return a high-confidence suggestion, it
        # must never be appended to the visible reply.
        handler.proactive.generate_suggestions = AsyncMock(
            return_value=[{"message": "About Stochastic India: pre-seed CCPS "
                                      "filing completed.", "confidence": 0.95}])

        response = await handler._handle_inner(_make_message())

        assert response.text == "Here's your answer."
        assert "About Stochastic" not in response.text
        assert "---" not in response.text
        assert response.proactive_suggestions == []

    async def test_reply_path_does_not_call_generate_suggestions(self):
        """It shouldn't even spend a memory-search round on suggestions that
        are never shown — that was pure added latency on every reply."""
        handler = _make_full_handler()
        handler.proactive.generate_suggestions = AsyncMock(return_value=[])

        response = await handler._handle_inner(_make_message())

        handler.proactive.generate_suggestions.assert_not_awaited()
        assert response.text == "Here's your answer."


class TestFastGreetingPath:
    @pytest.mark.asyncio
    async def test_bare_greeting_takes_fast_path_instantly(self):
        import time
        handler = _make_full_handler()
        handler.redis.cache_get = AsyncMock(return_value="")
        handler.redis.cache_set = AsyncMock()
        t = time.perf_counter()
        resp = await handler._maybe_fast_greeting(_make_message("hey"))
        elapsed = time.perf_counter() - t
        assert resp is not None
        assert resp.metadata.get("fast_path") == "greeting"
        assert resp.text  # a real greeting line
        # No model call — must be effectively instant
        assert elapsed < 0.1
        handler.agent.run_agentic_loop.assert_not_called()

    @pytest.mark.asyncio
    async def test_greeting_avoids_repeating_last_line(self):
        handler = _make_full_handler()
        # Whatever we "last sent", the new one differs
        handler.redis.cache_get = AsyncMock(return_value="Hey. What do you need?")
        handler.redis.cache_set = AsyncMock()
        seen = set()
        for _ in range(15):
            r = await handler._maybe_fast_greeting(_make_message("hi"))
            seen.add(r.text)
        assert "Hey. What do you need?" not in seen

    @pytest.mark.asyncio
    async def test_real_query_does_not_fast_path(self):
        handler = _make_full_handler()
        assert await handler._maybe_fast_greeting(_make_message("what's on my calendar tomorrow?")) is None
        assert await handler._maybe_fast_greeting(_make_message("hey can you check my email")) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("greeting", [
        # the prod miss (2026-07-08): only bare 'hi' matched
        "hey man",
        # english variants + elongations/typos
        "yo bro", "sup dude", "hey hey", "hi there", "hello everyone",
        "heyy", "hiii", "helloo", "hellow", "heyo", "yoo", "ello",
        "wassup", "wazzup", "whaddup", "what's up", "whats up", "wsg",
        "howdy", "hiya", "heya", "greetings", "salutations", "ahoy",
        "oi", "oye",
        # time-of-day incl lazy forms
        "gm", "g'day", "good morning team", "mornin", "morning morning",
        "good evening", "evenin",
        # hindi / indian / international
        "namaste ji", "namaskar", "salaam", "vanakkam", "kem cho",
        "ram ram", "sat sri akal", "hola", "bonjour", "ciao", "aloha",
        "hai", "haii bhai",
        # filler combos + emoji + punctuation
        "hey bro!", "hi sir", "hello ji", "yo yaar", "hey buddy!!",
        "hi 👋", "hey :wave:", "Hey man!", "hey there team",
        "hello hello", "hey hey hey man",
    ])
    async def test_greeting_variants_fast_path(self, greeting):
        """People greet in different ways — all of these must be instant."""
        handler = _make_full_handler()
        handler.redis.cache_get = AsyncMock(return_value="")
        handler.redis.cache_set = AsyncMock()
        resp = await handler._maybe_fast_greeting(_make_message(greeting))
        assert resp is not None, f"{greeting!r} should fast-path"
        assert resp.metadata.get("fast_path") == "greeting"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("greeting", [
        "how are you",
        "hey how are you?",
        "hi, how's it going",
        "how r u",
        "hru",
        "hey bro how have you been",
        "kaise ho",
        "kya haal hai",
        "yo all good?",
        "how's everything",
    ])
    async def test_how_are_you_fast_paths_with_an_answer(self, greeting):
        """'how are you'-class openers get a reply that actually answers."""
        handler = _make_full_handler()
        handler.redis.cache_get = AsyncMock(return_value="")
        handler.redis.cache_set = AsyncMock()
        resp = await handler._maybe_fast_greeting(_make_message(greeting))
        assert resp is not None, f"{greeting!r} should fast-path"
        # Answers the question — never a bare "Hey."
        from agent7.handler import _GREETINGS_HOWRU
        assert resp.text in _GREETINGS_HOWRU

    @pytest.mark.asyncio
    @pytest.mark.parametrize("query", [
        "hey man can you check my email",
        "what's up with the deploy",
        "hi team meeting at 4",
        "good morning — what's on today?",
        "yo did dev reply",
        "how are we doing on the launch?",
        "how's it going with the migration",
        "hi, need help with the deck",
        "morning standup notes?",
        "hello, draft an email to dev",
    ])
    async def test_greeting_lookalikes_with_content_do_not_fast_path(self, query):
        handler = _make_full_handler()
        assert await handler._maybe_fast_greeting(_make_message(query)) is None, (
            f"{query!r} has real content and must go through the pipeline"
        )

    @pytest.mark.asyncio
    async def test_greeting_with_slack_context_prepended_still_fast_paths(self):
        """The Slack adapter prepends conversation history to the message
        text (ending with a blank-line separator) for any DM with history —
        the fast path must key on the user's ACTUAL message after it, or a
        bare "hi" from anyone who has ever chatted eats a full model call.
        This is exactly what happened in prod: "hi" → ~6s full pipeline."""
        handler = _make_full_handler()
        handler.redis.cache_get = AsyncMock(return_value="")
        handler.redis.cache_set = AsyncMock()
        wrapped = (
            "[Recent messages in this conversation. Today is Tuesday.]\n"
            "[12:01 AM] <@U123>: can you check my email\n"
            "[12:02 AM] Agent 7: Done — two things need you.\n"
            "[End of recent context]\n\n"
            "hi"
        )
        resp = await handler._maybe_fast_greeting(_make_message(wrapped))
        assert resp is not None
        assert resp.metadata.get("fast_path") == "greeting"

    @pytest.mark.asyncio
    async def test_real_query_with_slack_context_prepended_does_not_fast_path(self):
        handler = _make_full_handler()
        wrapped = (
            "[Recent messages in this conversation.]\n"
            "[12:01 AM] <@U123>: hi\n"
            "[End of recent context]\n\n"
            "what's on my calendar tomorrow?"
        )
        assert await handler._maybe_fast_greeting(_make_message(wrapped)) is None
