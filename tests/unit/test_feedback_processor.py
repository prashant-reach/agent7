"""Tests for FeedbackProcessor's explicit feedback detection (DeepSeek-backed).

Previously used anthropic.AsyncAnthropic directly with the (now dead)
Anthropic key — migrated to the shared simple_completion helper against
OpenRouter/DeepSeek. No prior test coverage existed for this class.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.engines.feedback_processor import FeedbackProcessor
from agent7.models.feedback import FeedbackType

pytestmark = [pytest.mark.asyncio]


def _make_processor():
    embeddings = MagicMock()
    return FeedbackProcessor(keys=["sk-or-test"], fast_model="deepseek/deepseek-v4-flash", embeddings=embeddings)


class TestDetectExplicitFeedback:
    @patch("agent7.engines.feedback_processor.simple_completion", new_callable=AsyncMock)
    async def test_positive_feedback_detected(self, mock_completion):
        mock_completion.return_value = json.dumps({"classification": "POSITIVE"})
        processor = _make_processor()

        result = await processor._detect_explicit_feedback(
            session_id="s1", user_id="u1", turn_index=1,
            user_message="thanks, that's perfect", agent_response="Here's the answer.",
        )

        assert result is not None
        assert result.feedback_type == FeedbackType.EXPLICIT_POSITIVE
        assert result.interpreted_sentiment == 0.8

    @patch("agent7.engines.feedback_processor.simple_completion", new_callable=AsyncMock)
    async def test_negative_feedback_detected(self, mock_completion):
        mock_completion.return_value = json.dumps({"classification": "NEGATIVE"})
        processor = _make_processor()

        result = await processor._detect_explicit_feedback(
            session_id="s1", user_id="u1", turn_index=1,
            user_message="no that's wrong", agent_response="Here's the answer.",
        )

        assert result is not None
        assert result.feedback_type == FeedbackType.EXPLICIT_NEGATIVE
        assert result.interpreted_sentiment == -0.7

    @patch("agent7.engines.feedback_processor.simple_completion", new_callable=AsyncMock)
    async def test_correction_captures_correct_value(self, mock_completion):
        mock_completion.return_value = json.dumps({
            "classification": "CORRECTION",
            "incorrect_claim": "the meeting is at 3pm",
            "correct_value": "the meeting is at 4pm",
        })
        processor = _make_processor()

        result = await processor._detect_explicit_feedback(
            session_id="s1", user_id="u1", turn_index=1,
            user_message="actually it's at 4pm", agent_response="The meeting is at 3pm.",
        )

        assert result.feedback_type == FeedbackType.EXPLICIT_CORRECTION
        assert result.correction_content == "the meeting is at 4pm"

    @patch("agent7.engines.feedback_processor.simple_completion", new_callable=AsyncMock)
    async def test_none_classification_returns_none(self, mock_completion):
        mock_completion.return_value = json.dumps({"classification": "NONE"})
        processor = _make_processor()

        result = await processor._detect_explicit_feedback(
            session_id="s1", user_id="u1", turn_index=1,
            user_message="what's the weather", agent_response="It's sunny.",
        )

        assert result is None

    @patch("agent7.engines.feedback_processor.simple_completion", new_callable=AsyncMock)
    async def test_completion_failure_returns_none_not_raise(self, mock_completion):
        mock_completion.side_effect = RuntimeError("OpenRouter down")
        processor = _make_processor()

        result = await processor._detect_explicit_feedback(
            session_id="s1", user_id="u1", turn_index=1,
            user_message="thanks", agent_response="np",
        )

        assert result is None

    @patch("agent7.engines.feedback_processor.simple_completion", new_callable=AsyncMock)
    async def test_malformed_json_returns_none_not_raise(self, mock_completion):
        mock_completion.return_value = "not json at all"
        processor = _make_processor()

        result = await processor._detect_explicit_feedback(
            session_id="s1", user_id="u1", turn_index=1,
            user_message="thanks", agent_response="np",
        )

        assert result is None

    @patch("agent7.engines.feedback_processor.simple_completion", new_callable=AsyncMock)
    async def test_uses_configured_api_key_and_model(self, mock_completion):
        mock_completion.return_value = json.dumps({"classification": "NONE"})
        processor = _make_processor()

        await processor._detect_explicit_feedback(
            session_id="s1", user_id="u1", turn_index=1,
            user_message="thanks", agent_response="np",
        )

        call_kwargs = mock_completion.call_args[1]
        assert call_kwargs["keys"] == ["sk-or-test"]
        assert call_kwargs["model"] == "deepseek/deepseek-v4-flash"


class TestProcessTurn:
    @patch("agent7.engines.feedback_processor.simple_completion", new_callable=AsyncMock)
    async def test_process_turn_includes_explicit_signal(self, mock_completion):
        mock_completion.return_value = json.dumps({"classification": "POSITIVE"})
        processor = _make_processor()

        signals = await processor.process_turn(
            session_id="s1", user_id="u1", turn_index=1,
            user_message="thanks!", agent_response="np",
        )

        assert len(signals) == 1
        assert signals[0].feedback_type == FeedbackType.EXPLICIT_POSITIVE

    @patch("agent7.engines.feedback_processor.simple_completion", new_callable=AsyncMock)
    async def test_process_turn_no_previous_response_skips_rephrasing_check(self, mock_completion):
        mock_completion.return_value = json.dumps({"classification": "NONE"})
        processor = _make_processor()

        signals = await processor.process_turn(
            session_id="s1", user_id="u1", turn_index=1,
            user_message="hi", agent_response="hello", previous_agent_response=None,
        )

        assert signals == []
        processor.embeddings.embed_batch.assert_not_called()
