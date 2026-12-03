"""Tests for the shared DeepSeek/OpenRouter simple_completion helper."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.utils.simple_completion import OPENROUTER_BASE_URL, simple_completion

pytestmark = [pytest.mark.asyncio]


def _ctx(client: MagicMock) -> MagicMock:
    """Wire the async-context-manager protocol onto a mock AsyncOpenAI client
    (openrouter_chat_completion builds each client inside `async with`)."""
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


def _make_response(text: str):
    message = MagicMock()
    message.content = text
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    return response


class TestSimpleCompletion:
    @patch("agent7.utils.openrouter.openai.AsyncOpenAI")
    async def test_points_at_openrouter_with_the_given_key(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_make_response("hi"))
        mock_openai_cls.return_value = _ctx(mock_client)

        await simple_completion(
            keys=["sk-or-test"],
            model="deepseek/deepseek-v4-flash",
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=10,
        )

        mock_openai_cls.assert_called_once_with(api_key="sk-or-test", base_url=OPENROUTER_BASE_URL)

    @patch("agent7.utils.openrouter.openai.AsyncOpenAI")
    async def test_returns_response_text(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_make_response("SIMPLE"))
        mock_openai_cls.return_value = _ctx(mock_client)

        result = await simple_completion(
            keys=["sk-or-test"],
            model="deepseek/deepseek-v4-flash",
            messages=[{"role": "user", "content": "classify this"}],
            max_tokens=10,
        )

        assert result == "SIMPLE"

    @patch("agent7.utils.openrouter.openai.AsyncOpenAI")
    async def test_prepends_system_message_when_given(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_make_response("yes"))
        mock_openai_cls.return_value = _ctx(mock_client)

        await simple_completion(
            keys=["sk-or-test"],
            model="deepseek/deepseek-v4-flash",
            messages=[{"role": "user", "content": "is this relevant?"}],
            max_tokens=10,
            system="You are a relevance classifier.",
        )

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["messages"] == [
            {"role": "system", "content": "You are a relevance classifier."},
            {"role": "user", "content": "is this relevant?"},
        ]

    @patch("agent7.utils.openrouter.openai.AsyncOpenAI")
    async def test_no_system_message_omits_it(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_make_response("ok"))
        mock_openai_cls.return_value = _ctx(mock_client)

        await simple_completion(
            keys=["sk-or-test"],
            model="deepseek/deepseek-v4-flash",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=10,
        )

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["messages"] == [{"role": "user", "content": "hi"}]

    @patch("agent7.utils.openrouter.openai.AsyncOpenAI")
    async def test_empty_content_returns_empty_string_not_none(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_make_response(None))
        mock_openai_cls.return_value = _ctx(mock_client)

        result = await simple_completion(
            keys=["sk-or-test"],
            model="deepseek/deepseek-v4-flash",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=10,
        )

        assert result == ""
