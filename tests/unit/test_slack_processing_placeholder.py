"""Tests for SlackAdapter's reply-delivery helpers.

The processing indicator is now a reaction on the user's message, NOT a
placeholder message (see test_slack_working_reaction.py). So
_post_processing_placeholder is a no-op that posts nothing and returns None,
which makes _send_final_reply deliver the real reply as a fresh message.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from agent7.channels.slack_adapter import SlackAdapter

pytestmark = [pytest.mark.asyncio]


class TestPostProcessingPlaceholder:
    async def test_is_a_noop_that_posts_nothing(self):
        say = AsyncMock()

        result = await SlackAdapter._post_processing_placeholder(say, thread_ts="999.000")

        assert result is None
        say.assert_not_awaited()


class TestSendFinalReply:
    async def test_updates_the_placeholder_in_place(self):
        say = AsyncMock()
        client = AsyncMock()
        placeholder = {"ok": True, "ts": "111.222", "channel": "C1"}

        await SlackAdapter._send_final_reply(
            say, client, placeholder=placeholder, text="Here's your answer.", thread_ts="999.000",
        )

        client.chat_update.assert_awaited_once_with(
            channel="C1", ts="111.222", text="Here's your answer.",
        )
        say.assert_not_awaited()

    async def test_includes_blocks_in_the_update_when_present(self):
        say = AsyncMock()
        client = AsyncMock()
        placeholder = {"ts": "111.222", "channel": "C1"}
        blocks = [{"type": "section", "text": {"type": "mrkdwn", "text": "hi"}}]

        await SlackAdapter._send_final_reply(
            say, client, placeholder=placeholder, text="Here's your answer.", blocks=blocks,
        )

        call_kwargs = client.chat_update.await_args.kwargs
        assert call_kwargs["blocks"] == blocks

    async def test_empty_text_never_reaches_slack(self):
        """Prod incident (2026-07-08): an empty model reply hit
        chat.postMessage -> {'error': 'no_text'} -> reply died silently and
        the 👀 reaction stuck. Empty text must be replaced, never posted."""
        say = AsyncMock()
        client = AsyncMock()

        await SlackAdapter._send_final_reply(
            say, client, placeholder=None, text="   ", thread_ts="999.000",
        )

        sent = say.await_args.kwargs["text"]
        assert sent.strip(), "must never post empty text"

    async def test_no_placeholder_posts_a_fresh_message(self):
        """The placeholder itself failed to post — must still deliver the
        real reply as a normal new message, not silently drop it."""
        say = AsyncMock()
        client = AsyncMock()

        await SlackAdapter._send_final_reply(
            say, client, placeholder=None, text="Here's your answer.", thread_ts="999.000",
        )

        say.assert_awaited_once_with(text="Here's your answer.", thread_ts="999.000")
        client.chat_update.assert_not_awaited()

    async def test_update_failure_falls_back_to_a_fresh_message(self):
        """chat.update can fail (e.g. the placeholder message was deleted) —
        the real reply must still reach the user via a new message."""
        say = AsyncMock()
        client = AsyncMock()
        client.chat_update = AsyncMock(side_effect=RuntimeError("message_not_found"))
        placeholder = {"ts": "111.222", "channel": "C1"}

        await SlackAdapter._send_final_reply(
            say, client, placeholder=placeholder, text="Here's your answer.", thread_ts="999.000",
        )

        say.assert_awaited_once_with(text="Here's your answer.", thread_ts="999.000")

    async def test_placeholder_missing_ts_or_channel_falls_back_to_fresh_message(self):
        """Defensive: a malformed placeholder response (e.g. from a mocked
        or unusual Slack API response) must not crash the reply path."""
        say = AsyncMock()
        client = AsyncMock()
        placeholder = {"ok": True}  # no ts/channel

        await SlackAdapter._send_final_reply(
            say, client, placeholder=placeholder, text="Here's your answer.",
        )

        client.chat_update.assert_not_awaited()
        say.assert_awaited_once_with(text="Here's your answer.")
