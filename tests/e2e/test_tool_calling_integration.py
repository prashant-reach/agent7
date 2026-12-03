"""Full agentic-loop integration across a representative sample of real
production tools, one per category (Gmail, Calendar, Drive, GitHub, Search,
Slack internal), using the REAL config/approval_policies.yaml — not a live
API test suite (84 actions x real external services would be slow, flaky,
and expensive), but a genuine round-trip through Agent7Engine.run_agentic_loop
-> PolicyEngine.evaluate -> ToolRegistry.execute for each sampled action,
with the DeepSeek/OpenRouter call mocked at the network boundary.

Complements test_tool_schema_integrity.py (structural checks across all 84
tools) and test_composio_execute_tool.py (execute_tool's own error paths) —
this layer verifies the pieces actually compose correctly end to end for a
representative cross-section, matching the real approval policy's auto vs.
require_approval split.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.approval.policy_engine import PolicyEngine
from agent7.engine.agent import Agent7Engine

pytestmark = [pytest.mark.asyncio]

POLICY_PATH = "config/approval_policies.yaml"


def _make_config():
    config = MagicMock()
    config.deepseek_api_key = MagicMock()
    config.deepseek_api_key.get_secret_value.return_value = "sk-or-test"
    config.openrouter_keys = ["sk-or-test"]
    config.default_model = "deepseek/deepseek-v4-flash"
    config.max_context_tokens = 180_000
    return config


def _make_tool_call(tool_name: str, tool_input: dict, tool_id: str = "call_1"):
    tc = MagicMock()
    tc.id = tool_id
    tc.function.name = tool_name
    tc.function.arguments = json.dumps(tool_input)
    return tc


def _make_response(*, text: str | None = None, tool_calls: list | None = None, finish_reason: str = "stop"):
    message = MagicMock()
    message.content = text
    message.tool_calls = tool_calls or None
    choice = MagicMock()
    choice.message = message
    choice.finish_reason = finish_reason
    usage = MagicMock()
    usage.prompt_tokens = 100
    usage.completion_tokens = 20
    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    return response


# One representative real action per category, spanning both approval tiers.
REPRESENTATIVE_TOOLS = [
    # (tool_name, tool_input, mocked_execute_result, expect_auto_approved)
    ("GMAIL_FETCH_EMAILS", {"max_results": 5}, "3 emails found", True),
    ("GMAIL_SEND_EMAIL", {"to": "ceo@company.com", "subject": "hi"}, "Email sent", False),
    ("GOOGLECALENDAR_FIND_EVENT", {"time_min": "2026-07-03"}, "2 events found", True),
    ("GOOGLECALENDAR_DELETE_EVENT", {"event_id": "evt_1"}, "Event deleted", False),
    ("GOOGLEDRIVE_LIST_FILES", {}, "5 files found", True),
    ("GITHUB_LIST_REPOSITORY_ISSUES", {"repo": "agent7"}, "10 issues", True),
    ("GITHUB_CREATE_AN_ISSUE", {"title": "bug"}, "Issue created", False),
    ("EXA_SEARCH", {"query": "deepseek v4"}, "search results", True),
    ("slack_send_message", {"channel": "C1", "text": "hi"}, "Message sent", True),
    ("slack_create_channel", {"name": "new-project"}, "Channel created", False),
]


@pytest.mark.parametrize("tool_name,tool_input,execute_result,expect_auto_approved", REPRESENTATIVE_TOOLS)
class TestRepresentativeToolRoundTrip:
    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_tool_call_round_trips_through_policy_and_execution(
        self, mock_openai_cls, tool_name, tool_input, execute_result, expect_auto_approved
    ):
        policy = PolicyEngine(POLICY_PATH)
        mock_registry = MagicMock()
        mock_registry.execute = AsyncMock(return_value=execute_result)
        mock_registry.request_approval = AsyncMock()
        mock_registry.get_tool_provider = MagicMock(return_value="composio")

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            _make_response(
                tool_calls=[_make_tool_call(tool_name, tool_input)], finish_reason="tool_calls",
            ),
            _make_response(text="Done.", finish_reason="stop"),
        ])
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(_make_config(), policy, tool_registry=mock_registry)

        result = await engine.run_agentic_loop(
            system_prompt="You are Agent 7.",
            messages=[{"role": "user", "content": "do the thing"}],
            tool_schemas=[{"name": tool_name, "description": "test", "input_schema": {"type": "object", "properties": {}}}],
            user_id="U123",
        )

        assert result.text == "Done."
        # request_approval is dead code — nothing ever posted the Slack
        # approval prompt it depended on — so it must never be awaited
        # regardless of tier.
        mock_registry.request_approval.assert_not_awaited()

        if expect_auto_approved:
            mock_registry.execute.assert_awaited_once_with(tool_name, tool_input, user_id="U123")
        else:
            # require_approval: tool must not run until the user confirms in
            # a later turn (see test_requires_approval_never_executes_but_records_pending_action).
            mock_registry.execute.assert_not_awaited()
            assert result.pending_action == {
                "tool_name": tool_name, "tool_input": tool_input, "user_id": "U123",
            }

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_requires_approval_never_executes_but_records_pending_action(
        self, mock_openai_cls, tool_name, tool_input, execute_result, expect_auto_approved
    ):
        """require_approval actions must not execute or block on the old
        (unused, broken) approval-Future path — instead the loop returns the
        drafted action via pending_action for handler.py to execute only if
        the user's next message reads as a confirmation."""
        if expect_auto_approved:
            pytest.skip("Only meaningful for require_approval actions")

        policy = PolicyEngine(POLICY_PATH)
        mock_registry = MagicMock()
        mock_registry.execute = AsyncMock(return_value=execute_result)
        mock_registry.request_approval = AsyncMock()
        mock_registry.get_tool_provider = MagicMock(return_value="composio")

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            _make_response(
                tool_calls=[_make_tool_call(tool_name, tool_input)], finish_reason="tool_calls",
            ),
            _make_response(text="Here's the draft — confirm to proceed.", finish_reason="stop"),
        ])
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(_make_config(), policy, tool_registry=mock_registry)

        result = await engine.run_agentic_loop(
            system_prompt="You are Agent 7.",
            messages=[{"role": "user", "content": "do the thing"}],
            tool_schemas=[{"name": tool_name, "description": "test", "input_schema": {"type": "object", "properties": {}}}],
            user_id="U123",
        )

        assert result.text == "Here's the draft — confirm to proceed."
        assert result.pending_action == {
            "tool_name": tool_name, "tool_input": tool_input, "user_id": "U123",
        }
        mock_registry.execute.assert_not_awaited()
        mock_registry.request_approval.assert_not_awaited()


class TestUnlistedActionFallsThroughToRequireApproval:
    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_action_not_in_policy_yaml_requires_approval(self, mock_openai_cls):
        """Safe-by-default: any action not explicitly enumerated in the real
        policy file must require approval, never silently auto-execute."""
        policy = PolicyEngine(POLICY_PATH)
        mock_registry = MagicMock()
        mock_registry.execute = AsyncMock(return_value="done")
        mock_registry.request_approval = AsyncMock()
        mock_registry.get_tool_provider = MagicMock(return_value="composio")

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            _make_response(
                tool_calls=[_make_tool_call("SOME_BRAND_NEW_UNLISTED_ACTION", {})],
                finish_reason="tool_calls",
            ),
            _make_response(text="Done.", finish_reason="stop"),
        ])
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(_make_config(), policy, tool_registry=mock_registry)

        result = await engine.run_agentic_loop(
            system_prompt="System",
            messages=[{"role": "user", "content": "do the new thing"}],
            tool_schemas=[{"name": "SOME_BRAND_NEW_UNLISTED_ACTION", "description": "test", "input_schema": {"type": "object", "properties": {}}}],
            user_id="U123",
        )

        assert result.pending_action == {
            "tool_name": "SOME_BRAND_NEW_UNLISTED_ACTION", "tool_input": {}, "user_id": "U123",
        }
        mock_registry.execute.assert_not_awaited()
        mock_registry.request_approval.assert_not_awaited()
