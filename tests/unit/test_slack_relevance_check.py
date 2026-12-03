"""Tests for SlackAdapter._check_relevance_with_deepseek.

Previously anthropic.AsyncAnthropic with the (now dead) Anthropic key —
migrated to the shared simple_completion helper against OpenRouter/DeepSeek.
No prior test coverage existed for this method. SlackAdapter's full
constructor requires a running event loop (aiohttp.ClientSession inside
slack_bolt's socket mode client), so these tests build a bare instance via
object.__new__ and set only the attributes the method under test reads,
rather than paying for full Bolt app construction.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from agent7.channels.slack_adapter import SlackAdapter

pytestmark = [pytest.mark.asyncio]


def _make_bare_adapter(
    openrouter_keys=("sk-or-test",), fast_model: str = "deepseek/deepseek-v4-flash"
) -> SlackAdapter:
    adapter = object.__new__(SlackAdapter)
    adapter.openrouter_keys = list(openrouter_keys)
    adapter.fast_model = fast_model
    return adapter


class TestCheckRelevanceWithDeepseek:
    async def test_no_api_key_defaults_to_true(self):
        adapter = _make_bare_adapter(openrouter_keys=[])

        result = await adapter._check_relevance_with_deepseek("some message")

        assert result is True

    @patch("agent7.channels.slack_adapter.simple_completion", new_callable=AsyncMock)
    async def test_yes_answer_returns_true(self, mock_completion):
        mock_completion.return_value = "Yes"
        adapter = _make_bare_adapter()

        result = await adapter._check_relevance_with_deepseek("is this about the project?")

        assert result is True

    @patch("agent7.channels.slack_adapter.simple_completion", new_callable=AsyncMock)
    async def test_no_answer_returns_false(self, mock_completion):
        mock_completion.return_value = "No"
        adapter = _make_bare_adapter()

        result = await adapter._check_relevance_with_deepseek("random unrelated chatter")

        assert result is False

    @patch("agent7.channels.slack_adapter.simple_completion", new_callable=AsyncMock)
    async def test_completion_failure_fails_closed(self, mock_completion):
        """Unlike the no-key case (fail-open), an actual API failure fails closed."""
        mock_completion.side_effect = RuntimeError("OpenRouter down")
        adapter = _make_bare_adapter()

        result = await adapter._check_relevance_with_deepseek("something")

        assert result is False

    @patch("agent7.channels.slack_adapter.simple_completion", new_callable=AsyncMock)
    async def test_uses_configured_key_model_and_system_prompt(self, mock_completion):
        mock_completion.return_value = "yes"
        adapter = _make_bare_adapter()

        await adapter._check_relevance_with_deepseek("hello")

        call_kwargs = mock_completion.call_args[1]
        assert call_kwargs["keys"] == ["sk-or-test"]
        assert call_kwargs["model"] == "deepseek/deepseek-v4-flash"
        assert call_kwargs["system"]
