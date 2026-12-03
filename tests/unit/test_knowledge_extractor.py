"""Tests for KnowledgeExtractor's DeepSeek-backed extraction call.

Previously used anthropic.AsyncAnthropic directly with the (now dead)
Anthropic key — migrated to the shared simple_completion helper against
OpenRouter/DeepSeek. No prior test coverage existed for this class.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.engines.knowledge_extractor import KnowledgeExtractor

pytestmark = [pytest.mark.asyncio]


def _make_extractor():
    embeddings = MagicMock()
    postgres = MagicMock()
    return KnowledgeExtractor(
        keys=["sk-or-test"],
        model="deepseek/deepseek-v4-flash",
        embeddings=embeddings,
        postgres=postgres,
    )


class TestExtractFromSession:
    @patch("agent7.engines.knowledge_extractor.simple_completion", new_callable=AsyncMock)
    async def test_empty_turns_returns_empty_dict_without_calling_model(self, mock_completion):
        extractor = _make_extractor()

        result = await extractor.extract_from_session("s1", "u1", [])

        assert result == {}
        mock_completion.assert_not_called()

    @patch("agent7.engines.knowledge_extractor.simple_completion", new_callable=AsyncMock)
    async def test_parses_extracted_knowledge_and_dispatches_processing(self, mock_completion):
        mock_completion.return_value = json.dumps({
            "episodes": [{"summary": "Discussed Q3 budget", "topics": ["budget"], "importance": 0.7}],
            "facts": [{"subject": "Alice", "predicate": "prefers", "object": "async updates", "category": "person_preference", "confidence": 0.8}],
            "corrections": [],
            "preferences": [],
            "unknowns": [{"domain": "billing", "description": "unclear on invoice cycle", "severity": "low"}],
            "action_items": [],
        })
        extractor = _make_extractor()
        extractor._process_episodes = AsyncMock()
        extractor._process_facts = AsyncMock()
        extractor._process_unknowns = AsyncMock()

        result = await extractor.extract_from_session(
            "s1", "u1", [{"user": "hi", "assistant": "hello"}]
        )

        assert result["episodes"][0]["summary"] == "Discussed Q3 budget"
        extractor._process_episodes.assert_awaited_once()
        extractor._process_facts.assert_awaited_once()
        extractor._process_unknowns.assert_awaited_once()

    @patch("agent7.engines.knowledge_extractor.simple_completion", new_callable=AsyncMock)
    async def test_completion_failure_returns_empty_dict_not_raise(self, mock_completion):
        mock_completion.side_effect = RuntimeError("OpenRouter down")
        extractor = _make_extractor()

        result = await extractor.extract_from_session(
            "s1", "u1", [{"user": "hi", "assistant": "hello"}]
        )

        assert result == {}

    @patch("agent7.engines.knowledge_extractor.simple_completion", new_callable=AsyncMock)
    async def test_malformed_json_returns_empty_dict_not_raise(self, mock_completion):
        mock_completion.return_value = "not valid json"
        extractor = _make_extractor()

        result = await extractor.extract_from_session(
            "s1", "u1", [{"user": "hi", "assistant": "hello"}]
        )

        assert result == {}

    @patch("agent7.engines.knowledge_extractor.simple_completion", new_callable=AsyncMock)
    async def test_uses_configured_api_key_and_model(self, mock_completion):
        mock_completion.return_value = json.dumps({"episodes": [], "facts": [], "unknowns": []})
        extractor = _make_extractor()
        extractor._process_episodes = AsyncMock()
        extractor._process_facts = AsyncMock()
        extractor._process_unknowns = AsyncMock()

        await extractor.extract_from_session("s1", "u1", [{"user": "hi", "assistant": "hello"}])

        call_kwargs = mock_completion.call_args[1]
        assert call_kwargs["keys"] == ["sk-or-test"]
        assert call_kwargs["model"] == "deepseek/deepseek-v4-flash"
        assert call_kwargs["max_tokens"] == 4096
