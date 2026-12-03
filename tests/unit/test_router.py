"""Tests for ModelRouter (engine/router.py) — DeepSeek-backed complexity routing.

Not currently wired into the agentic loop (see config.py's fast_model/
complex_model docstring), but the classification logic itself is tested
here in isolation.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.config import Agent7Config
from agent7.engine.router import ModelRouter

pytestmark = [pytest.mark.asyncio]


def _make_config():
    config = MagicMock(spec=Agent7Config)
    config.openrouter_keys = ["sk-or-test"]
    config.default_model = "deepseek/deepseek-v4-flash"
    config.complex_model = "deepseek/deepseek-v4-pro"
    config.fast_model = "deepseek/deepseek-v4-flash"
    return config


class TestModelRouter:
    @patch("agent7.engine.router.simple_completion", new_callable=AsyncMock)
    async def test_simple_classification_returns_fast_model(self, mock_completion):
        mock_completion.return_value = "SIMPLE"
        router = ModelRouter(_make_config())

        result = await router.select_model("what time is the meeting?")

        assert result == "deepseek/deepseek-v4-flash"

    @patch("agent7.engine.router.simple_completion", new_callable=AsyncMock)
    async def test_complex_classification_returns_complex_model(self, mock_completion):
        mock_completion.return_value = "COMPLEX"
        router = ModelRouter(_make_config())

        result = await router.select_model("analyze why deploys failed this week")

        assert result == "deepseek/deepseek-v4-pro"

    @patch("agent7.engine.router.simple_completion", new_callable=AsyncMock)
    async def test_standard_classification_returns_default_model(self, mock_completion):
        mock_completion.return_value = "STANDARD"
        router = ModelRouter(_make_config())

        result = await router.select_model("summarize the last 5 emails")

        assert result == "deepseek/deepseek-v4-flash"

    @patch("agent7.engine.router.simple_completion", new_callable=AsyncMock)
    async def test_unrecognized_classification_falls_back_to_default(self, mock_completion):
        mock_completion.return_value = "???"
        router = ModelRouter(_make_config())

        result = await router.select_model("something odd")

        assert result == "deepseek/deepseek-v4-flash"

    @patch("agent7.engine.router.simple_completion", new_callable=AsyncMock)
    async def test_completion_failure_falls_back_to_default_model(self, mock_completion):
        mock_completion.side_effect = RuntimeError("OpenRouter down")
        router = ModelRouter(_make_config())

        result = await router.select_model("anything")

        assert result == "deepseek/deepseek-v4-flash"

    @patch("agent7.engine.router.simple_completion", new_callable=AsyncMock)
    async def test_uses_openrouter_keys_and_fast_model(self, mock_completion):
        mock_completion.return_value = "SIMPLE"
        router = ModelRouter(_make_config())

        await router.select_model("hi")

        call_kwargs = mock_completion.call_args[1]
        assert call_kwargs["keys"] == ["sk-or-test"]
        assert call_kwargs["model"] == "deepseek/deepseek-v4-flash"
