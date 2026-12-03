"""Tests for SlackAdapter's working-reaction helpers.

The reaction on the user's own message IS the processing indicator now (there
is no placeholder message): an "eyes" reaction while working, swapped for a
checkmark once the reply is sent. Both directions are best-effort — a Slack
API failure here must never block the actual reply.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from agent7.channels.slack_adapter import _DONE_REACTION, _WORKING_REACTION, SlackAdapter

pytestmark = [pytest.mark.asyncio]


class _Stub:
    """Minimal stand-in exposing just what _process_with_deferred_reaction touches."""

    _add_working_reaction = staticmethod(SlackAdapter._add_working_reaction)
    _process_with_deferred_reaction = SlackAdapter._process_with_deferred_reaction

    def __init__(self, bus):
        self.bus = bus


class TestAddWorkingReaction:
    async def test_reacts_to_the_given_message(self):
        client = AsyncMock()

        await SlackAdapter._add_working_reaction(client, "C1", "111.222")

        client.reactions_add.assert_awaited_once_with(
            channel="C1", timestamp="111.222", name=_WORKING_REACTION,
        )
        assert _WORKING_REACTION == "eyes"

    async def test_failure_is_swallowed_not_raised(self):
        client = AsyncMock()
        client.reactions_add = AsyncMock(side_effect=RuntimeError("Slack API down"))

        await SlackAdapter._add_working_reaction(client, "C1", "111.222")


class TestMarkReactionDone:
    async def test_removes_working_reaction_and_adds_done_reaction(self):
        client = AsyncMock()

        await SlackAdapter._mark_reaction_done(client, "C1", "111.222")

        client.reactions_remove.assert_awaited_once_with(
            channel="C1", timestamp="111.222", name=_WORKING_REACTION,
        )
        client.reactions_add.assert_awaited_once_with(
            channel="C1", timestamp="111.222", name=_DONE_REACTION,
        )

    async def test_remove_failure_does_not_block_the_add(self):
        """e.g. the working reaction was already gone/removed manually —
        must still try to add the done reaction."""
        client = AsyncMock()
        client.reactions_remove = AsyncMock(side_effect=RuntimeError("no_reaction"))

        await SlackAdapter._mark_reaction_done(client, "C1", "111.222")

        client.reactions_add.assert_awaited_once_with(
            channel="C1", timestamp="111.222", name="white_check_mark",
        )

    async def test_add_failure_is_swallowed_not_raised(self):
        client = AsyncMock()
        client.reactions_add = AsyncMock(side_effect=RuntimeError("Slack API down"))

        await SlackAdapter._mark_reaction_done(client, "C1", "111.222")


class TestDeferredReaction:
    """An instant reply (greeting, cache hit) must NOT flicker a reaction;
    only a genuinely slow reply gets the 👀 working indicator."""

    async def test_instant_reply_adds_no_reaction(self):
        client = AsyncMock()
        bus = AsyncMock()
        bus.process = AsyncMock(return_value="the greeting")  # returns immediately
        stub = _Stub(bus)

        # Long delay: the reply comes back long before the timer would fire.
        response, reacted = await stub._process_with_deferred_reaction(
            client, "C1", "111.222", {"text": "hey"}, delay=5.0,
        )

        assert response == "the greeting"
        assert reacted is False
        client.reactions_add.assert_not_awaited()

    async def test_slow_reply_shows_working_reaction(self):
        client = AsyncMock()

        async def slow_process(_msg):
            await asyncio.sleep(0.05)
            return "the answer"

        bus = AsyncMock()
        bus.process = slow_process
        stub = _Stub(bus)

        # Tiny delay: the timer fires well before the slow reply returns.
        response, reacted = await stub._process_with_deferred_reaction(
            client, "C1", "111.222", {"text": "do a thing"}, delay=0.001,
        )

        assert response == "the answer"
        assert reacted is True
        client.reactions_add.assert_awaited_once_with(
            channel="C1", timestamp="111.222", name=_WORKING_REACTION,
        )


class TestReplySuppression:
    """Duplicate event redeliveries must be invisible: no reply text, no ✅
    — just the 👀 removed if it had appeared (incident 2026-07-21: the
    sentinel '(duplicate message ignored)' was posted as a real reply)."""

    def test_suppress_flag_detected(self):
        from agent7.channels.models import AgentResponse

        assert SlackAdapter._reply_suppressed(
            AgentResponse(text="", metadata={"suppress_reply": True})
        )
        assert not SlackAdapter._reply_suppressed(
            AgentResponse(text="real reply", metadata={})
        )

    async def test_clear_working_reaction_removes_eyes_without_checkmark(self):
        client = AsyncMock()
        await SlackAdapter._clear_working_reaction(client, "C1", "111.222")
        client.reactions_remove.assert_awaited_once_with(
            channel="C1", timestamp="111.222", name=_WORKING_REACTION,
        )
        client.reactions_add.assert_not_awaited()
