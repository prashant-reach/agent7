"""E2E tests for Agent7Engine (DeepSeek V4 Pro via OpenRouter agentic loop).

Tests the engine's run_agentic_loop() which calls DeepSeek V4 Pro through
OpenRouter's OpenAI-compatible Chat Completions API and translates to/from
the Anthropic-shaped internal representation (tool schemas, conversation
turns) the rest of the codebase still uses. Mocks openai.AsyncOpenAI so no
real API key is needed. Response shapes here (choices[0].message.content,
.tool_calls[].function.arguments as a JSON string, usage.prompt_tokens/
completion_tokens) match what was confirmed empirically against the real
OpenRouter API on 2026-07-02.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.approval.policy_engine import ApprovalDecision
from agent7.config import Agent7Config
from agent7.engine.agent import Agent7Engine

pytestmark = [pytest.mark.asyncio]


def _make_config():
    """Build a minimal config with a fake API key."""
    config = MagicMock(spec=Agent7Config)
    config.deepseek_api_key = MagicMock()
    config.deepseek_api_key.get_secret_value.return_value = "sk-or-test-fake-key"
    config.openrouter_keys = ["sk-or-test-fake-key"]
    config.default_model = "deepseek/deepseek-v4-pro"
    config.max_context_tokens = 180_000
    return config


def _make_usage():
    usage = MagicMock()
    usage.prompt_tokens = 10
    usage.completion_tokens = 20
    return usage


def _make_tool_call(tool_name: str, tool_input: dict, tool_id: str = "call_123"):
    tc = MagicMock()
    tc.id = tool_id
    tc.function.name = tool_name
    tc.function.arguments = json.dumps(tool_input)
    return tc


def _make_response(*, text: str | None = None, tool_calls: list | None = None, finish_reason: str = "stop"):
    """Create a mock OpenAI-shaped chat completion response."""
    message = MagicMock()
    message.content = text
    message.tool_calls = tool_calls or None

    choice = MagicMock()
    choice.message = message
    choice.finish_reason = finish_reason

    response = MagicMock()
    response.choices = [choice]
    response.usage = _make_usage()
    return response


def _make_text_response(text: str):
    return _make_response(text=text, finish_reason="stop")


def _make_tool_use_response(tool_name: str, tool_input: dict, tool_id: str = "call_123"):
    return _make_response(tool_calls=[_make_tool_call(tool_name, tool_input, tool_id)], finish_reason="tool_calls")


def _make_text_and_tool_response(text: str, tool_name: str, tool_input: dict, tool_id: str = "call_456"):
    return _make_response(
        text=text, tool_calls=[_make_tool_call(tool_name, tool_input, tool_id)], finish_reason="tool_calls"
    )


class TestAgenticLoop:
    """Test the DeepSeek (via OpenRouter) agentic loop."""

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_simple_text_response(self, mock_openai_cls):
        """run_agentic_loop should return text when the model responds without tools."""
        config = _make_config()
        policy = MagicMock()

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_make_text_response("Here's your answer.")
        )
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy)

        result = await engine.run_agentic_loop(
            system_prompt="You are Agent 7.",
            messages=[{"role": "user", "content": "Hello"}],
        )

        assert result.text == "Here's your answer."
        assert result.pending_action is None
        mock_client.chat.completions.create.assert_awaited_once()

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_tool_calling_loop(self, mock_openai_cls):
        """Should execute a tool call and return final text after loop."""
        config = _make_config()
        policy = MagicMock()
        policy.evaluate = MagicMock(return_value=ApprovalDecision.AUTO_APPROVE)

        mock_registry = MagicMock()
        mock_registry.execute = AsyncMock(return_value="3 emails found.")

        mock_client = MagicMock()
        # First call: model wants to use a tool
        # Second call: model gives final text
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            _make_tool_use_response("GMAIL_FETCH_EMAILS", {"limit": 5}),
            _make_text_response("You have 3 new emails."),
        ])
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy, tool_registry=mock_registry)

        result = await engine.run_agentic_loop(
            system_prompt="You are Agent 7.",
            messages=[{"role": "user", "content": "Check my email"}],
            tool_schemas=[{"name": "GMAIL_FETCH_EMAILS", "description": "Fetch emails", "input_schema": {}}],
            user_id="U12345",
        )

        assert result.text == "You have 3 new emails."
        assert result.pending_action is None
        # Tool was executed with correct params
        mock_registry.execute.assert_awaited_once_with(
            "GMAIL_FETCH_EMAILS", {"limit": 5}, user_id="U12345"
        )
        # Model API called twice (tool call + final response)
        assert mock_client.chat.completions.create.await_count == 2

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_api_exception_returns_error(self, mock_openai_cls):
        """Should return error message when the model API raises."""
        config = _make_config()
        policy = MagicMock()

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=RuntimeError("API connection failed")
        )
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy)

        result = await engine.run_agentic_loop(
            system_prompt="You are Agent 7.",
            messages=[{"role": "user", "content": "Hello"}],
        )

        assert "Something broke" in result.text
        assert result.pending_action is None

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_max_iterations_limit(self, mock_openai_cls):
        """Should stop after max_iterations and return what it has."""
        config = _make_config()
        policy = MagicMock()
        policy.evaluate = MagicMock(return_value=ApprovalDecision.AUTO_APPROVE)

        mock_registry = MagicMock()
        mock_registry.execute = AsyncMock(return_value="Still working...")

        mock_client = MagicMock()
        # Always return a tool call — never stop
        mock_client.chat.completions.create = AsyncMock(
            return_value=_make_tool_use_response("GMAIL_FETCH_EMAILS", {"limit": 5})
        )
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy, tool_registry=mock_registry)

        result = await engine.run_agentic_loop(
            system_prompt="System",
            messages=[{"role": "user", "content": "Loop forever"}],
            tool_schemas=[{"name": "GMAIL_FETCH_EMAILS", "description": "Fetch", "input_schema": {}}],
            max_iterations=3,
        )

        assert "iteration limit" in result.text
        assert result.pending_action is None
        assert mock_client.chat.completions.create.await_count == 3

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_policy_auto_deny(self, mock_openai_cls):
        """AUTO_DENY should block tool and return error to the model."""
        config = _make_config()
        policy = MagicMock()
        policy.evaluate = MagicMock(return_value=ApprovalDecision.AUTO_DENY)

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            _make_tool_use_response("GMAIL_SEND_EMAIL", {"to": "ceo@company.com"}),
            _make_text_response("I can't send that email — it's blocked by policy."),
        ])
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy)

        result = await engine.run_agentic_loop(
            system_prompt="System",
            messages=[{"role": "user", "content": "Send email to CEO"}],
            tool_schemas=[{"name": "GMAIL_SEND_EMAIL", "description": "Send", "input_schema": {}}],
        )

        assert "blocked by policy" in result.text

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_policy_requires_approval_proposes_instead_of_blocking(self, mock_openai_cls):
        """REQUIRES_APPROVAL must not execute the tool or block on an
        approval Future — nothing in the codebase ever posted the Slack
        approval prompt that design depended on, so every such call used to
        hang for 300s and self-deny (real production incident). Instead the
        loop feeds the model an instructive tool_result and returns the
        drafted action via pending_action for the caller (handler.py) to
        persist and execute only if the user explicitly confirms next turn."""
        config = _make_config()
        policy = MagicMock()
        policy.evaluate = MagicMock(return_value=ApprovalDecision.REQUIRES_APPROVAL)

        mock_registry = MagicMock()
        mock_registry.request_approval = AsyncMock()
        mock_registry.execute = AsyncMock()
        mock_registry.get_tool_provider = MagicMock(return_value="composio")

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            _make_tool_use_response("GMAIL_SEND_EMAIL", {"to": "team@company.com", "body": "hi"}),
            _make_text_response("Here's the draft — reply 'send' to confirm."),
        ])
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy, tool_registry=mock_registry)

        result = await engine.run_agentic_loop(
            system_prompt="System",
            messages=[{"role": "user", "content": "Send email"}],
            tool_schemas=[{"name": "GMAIL_SEND_EMAIL", "description": "Send", "input_schema": {}}],
            user_id="U12345",
        )

        assert result.text == "Here's the draft — reply 'send' to confirm."
        assert result.pending_action == {
            "tool_name": "GMAIL_SEND_EMAIL",
            "tool_input": {"to": "team@company.com", "body": "hi"},
            "user_id": "U12345",
        }
        # Neither the old blocking-approval path nor direct execution ran.
        mock_registry.request_approval.assert_not_awaited()
        mock_registry.execute.assert_not_awaited()

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_pending_action_records_the_drafting_user(self, mock_openai_cls):
        """pending_action must record which user's request drafted it —
        handler.py relies on this to refuse a confirmation from a different
        user in a shared Slack thread (group DMs/channels share one
        session_id across participants)."""
        config = _make_config()
        policy = MagicMock()
        policy.evaluate = MagicMock(return_value=ApprovalDecision.REQUIRES_APPROVAL)

        mock_registry = MagicMock()
        mock_registry.get_tool_provider = MagicMock(return_value="composio")

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            _make_tool_use_response("GMAIL_SEND_EMAIL", {"to": "team@company.com"}),
            _make_text_response("Draft ready, confirm to send."),
        ])
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy, tool_registry=mock_registry)

        result = await engine.run_agentic_loop(
            system_prompt="System",
            messages=[{"role": "user", "content": "Send email"}],
            tool_schemas=[{"name": "GMAIL_SEND_EMAIL", "description": "Send", "input_schema": {}}],
            user_id="U_DRAFTER",
        )

        assert result.pending_action["user_id"] == "U_DRAFTER"

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_requires_approval_tool_result_tells_model_not_to_claim_completion(self, mock_openai_cls):
        """The tool_result fed back to the model must be marked is_error and
        must instruct it to describe the draft and ask for confirmation —
        otherwise the model could hallucinate that the action already ran."""
        config = _make_config()
        policy = MagicMock()
        policy.evaluate = MagicMock(return_value=ApprovalDecision.REQUIRES_APPROVAL)

        mock_registry = MagicMock()
        mock_registry.get_tool_provider = MagicMock(return_value="composio")

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            _make_tool_use_response("GMAIL_SEND_EMAIL", {"to": "team@company.com"}),
            _make_text_response("Draft ready, confirm to send."),
        ])
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy, tool_registry=mock_registry)

        await engine.run_agentic_loop(
            system_prompt="System",
            messages=[{"role": "user", "content": "Send email"}],
            tool_schemas=[{"name": "GMAIL_SEND_EMAIL", "description": "Send", "input_schema": {}}],
        )

        # Second API call's messages include the tool result fed back after
        # the first tool_use — inspect it for the not-yet-done instruction.
        second_call_messages = mock_client.chat.completions.create.await_args_list[1].kwargs["messages"]
        tool_messages = [m for m in second_call_messages if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert "NOT been done" in tool_messages[0]["content"]
        assert "confirm" in tool_messages[0]["content"].lower()

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_only_first_requires_approval_action_becomes_pending(self, mock_openai_cls):
        """If the model somehow proposes two approval-gated actions across
        iterations, only the first is recorded — the confirmation flow only
        supports one pending action at a time (see AgentLoopResult docstring)."""
        config = _make_config()
        policy = MagicMock()
        policy.evaluate = MagicMock(return_value=ApprovalDecision.REQUIRES_APPROVAL)

        mock_registry = MagicMock()
        mock_registry.get_tool_provider = MagicMock(return_value="composio")

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            _make_response(
                tool_calls=[
                    _make_tool_call("GMAIL_SEND_EMAIL", {"to": "a@company.com"}, "call_a"),
                    _make_tool_call("GMAIL_SEND_EMAIL", {"to": "b@company.com"}, "call_b"),
                ],
                finish_reason="tool_calls",
            ),
            _make_text_response("Two drafts ready."),
        ])
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy, tool_registry=mock_registry)

        result = await engine.run_agentic_loop(
            system_prompt="System",
            messages=[{"role": "user", "content": "Send two emails"}],
            tool_schemas=[{"name": "GMAIL_SEND_EMAIL", "description": "Send", "input_schema": {}}],
        )

        assert result.pending_action == {
            "tool_name": "GMAIL_SEND_EMAIL",
            "tool_input": {"to": "a@company.com"},
            "user_id": "default",
        }

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_no_tool_registry_returns_message(self, mock_openai_cls):
        """Without a tool registry, tool calls return an error message."""
        config = _make_config()
        policy = MagicMock()
        policy.evaluate = MagicMock(return_value=ApprovalDecision.AUTO_APPROVE)

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            _make_tool_use_response("GMAIL_FETCH_EMAILS", {}),
            _make_text_response("I couldn't fetch emails — no tool registry."),
        ])
        mock_openai_cls.return_value = mock_client

        # No tool_registry
        engine = Agent7Engine(config, policy)

        result = await engine.run_agentic_loop(
            system_prompt="System",
            messages=[{"role": "user", "content": "Check email"}],
            tool_schemas=[{"name": "GMAIL_FETCH_EMAILS", "description": "Fetch", "input_schema": {}}],
        )

        assert result.text == "I couldn't fetch emails — no tool registry."

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_tool_execution_error_handled(self, mock_openai_cls):
        """Tool execution errors should be caught and sent back to the model."""
        config = _make_config()
        policy = MagicMock()
        policy.evaluate = MagicMock(return_value=ApprovalDecision.AUTO_APPROVE)

        mock_registry = MagicMock()
        mock_registry.execute = AsyncMock(side_effect=Exception("OAuth token expired"))

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            _make_tool_use_response("GMAIL_FETCH_EMAILS", {}),
            _make_text_response("Your Gmail token expired. Let me help you reconnect."),
        ])
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy, tool_registry=mock_registry)

        result = await engine.run_agentic_loop(
            system_prompt="System",
            messages=[{"role": "user", "content": "Check email"}],
            tool_schemas=[{"name": "GMAIL_FETCH_EMAILS", "description": "Fetch", "input_schema": {}}],
        )

        assert "expired" in result.text.lower() or "reconnect" in result.text.lower()

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_no_tools_passed(self, mock_openai_cls):
        """Should work without any tool schemas (pure conversation)."""
        config = _make_config()
        policy = MagicMock()

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_make_text_response("Hi! How can I help?")
        )
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy)

        result = await engine.run_agentic_loop(
            system_prompt="System",
            messages=[{"role": "user", "content": "Hello"}],
        )

        assert result.text == "Hi! How can I help?"
        # Verify tools param was NOT included in API call
        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert "tools" not in call_kwargs

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_multi_tool_calls_in_one_response(self, mock_openai_cls):
        """Should handle the model calling multiple tools in a single response."""
        config = _make_config()
        policy = MagicMock()
        policy.evaluate = MagicMock(return_value=ApprovalDecision.AUTO_APPROVE)

        mock_registry = MagicMock()
        mock_registry.execute = AsyncMock(side_effect=[
            "3 emails found",
            "2 meetings today",
        ])

        multi_tool_response = _make_response(
            tool_calls=[
                _make_tool_call("GMAIL_FETCH_EMAILS", {"limit": 3}, "call_001"),
                _make_tool_call("GOOGLECALENDAR_FIND_EVENT", {"date": "today"}, "call_002"),
            ],
            finish_reason="tool_calls",
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            multi_tool_response,
            _make_text_response("You have 3 emails and 2 meetings today."),
        ])
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy, tool_registry=mock_registry)

        result = await engine.run_agentic_loop(
            system_prompt="System",
            messages=[{"role": "user", "content": "What's my day look like?"}],
            tool_schemas=[
                {"name": "GMAIL_FETCH_EMAILS", "description": "Fetch", "input_schema": {}},
                {"name": "GOOGLECALENDAR_FIND_EVENT", "description": "Find", "input_schema": {}},
            ],
            user_id="U12345",
        )

        assert "3 emails" in result.text
        assert "2 meetings" in result.text
        assert mock_registry.execute.await_count == 2

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_reasoning_field_is_never_returned_to_user(self, mock_openai_cls):
        """DeepSeek's reasoning trace (message.reasoning) must never leak into
        the returned text, even if present on the mocked response — mirrors
        the real OpenRouter response shape confirmed empirically."""
        config = _make_config()
        policy = MagicMock()

        response = _make_text_response("42")
        response.choices[0].message.reasoning = "Let me think step by step about this..."
        response.choices[0].message.reasoning_details = [{"type": "reasoning.text", "text": "..."}]

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=response)
        mock_openai_cls.return_value = mock_client

        engine = Agent7Engine(config, policy)

        result = await engine.run_agentic_loop(
            system_prompt="System",
            messages=[{"role": "user", "content": "What is 6*7?"}],
        )

        assert result.text == "42"
        assert "step by step" not in result.text


class TestBlockToDict:
    """Test the _block_to_dict static method."""

    def test_text_block(self):
        block = MagicMock()
        block.type = "text"
        block.text = "Hello world"

        result = Agent7Engine._block_to_dict(block)
        assert result == {"type": "text", "text": "Hello world"}

    def test_tool_use_block(self):
        block = MagicMock()
        block.type = "tool_use"
        block.id = "toolu_123"
        block.name = "GMAIL_FETCH_EMAILS"
        block.input = {"limit": 5}

        result = Agent7Engine._block_to_dict(block)
        assert result == {
            "type": "tool_use",
            "id": "toolu_123",
            "name": "GMAIL_FETCH_EMAILS",
            "input": {"limit": 5},
        }

    def test_unknown_block_type(self):
        block = MagicMock()
        block.type = "image"

        result = Agent7Engine._block_to_dict(block)
        assert result == {"type": "image"}


class TestToolsToOpenAI:
    """Test _tools_to_openai schema translation."""

    def test_converts_anthropic_shape_to_openai_function_shape(self):
        from agent7.engine.agent import _tools_to_openai

        anthropic_tools = [
            {
                "name": "GMAIL_SEND_EMAIL",
                "description": "Send an email",
                "input_schema": {"type": "object", "properties": {"to": {"type": "string"}}, "required": ["to"]},
            }
        ]

        result = _tools_to_openai(anthropic_tools)

        assert result == [
            {
                "type": "function",
                "function": {
                    "name": "GMAIL_SEND_EMAIL",
                    "description": "Send an email",
                    "parameters": {
                        "type": "object",
                        "properties": {"to": {"type": "string"}},
                        "required": ["to"],
                    },
                },
            }
        ]


class TestConversationToOpenAIMessages:
    """Test _conversation_to_openai_messages translation."""

    def test_plain_string_turns_pass_through(self):
        from agent7.engine.agent import _conversation_to_openai_messages

        result = _conversation_to_openai_messages(
            "You are Agent 7.",
            [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there"}],
        )

        assert result == [
            {"role": "system", "content": "You are Agent 7."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]

    def test_assistant_tool_use_blocks_become_tool_calls(self):
        from agent7.engine.agent import _conversation_to_openai_messages

        conversation = [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Let me check."},
                    {"type": "tool_use", "id": "toolu_1", "name": "GMAIL_FETCH_EMAILS", "input": {"limit": 5}},
                ],
            }
        ]

        result = _conversation_to_openai_messages("System", conversation)

        assert result[1]["role"] == "assistant"
        assert result[1]["content"] == "Let me check."
        assert result[1]["tool_calls"] == [
            {
                "id": "toolu_1",
                "type": "function",
                "function": {"name": "GMAIL_FETCH_EMAILS", "arguments": json.dumps({"limit": 5})},
            }
        ]

    def test_tool_result_blocks_expand_to_separate_tool_messages(self):
        from agent7.engine.agent import _conversation_to_openai_messages

        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "3 emails found"},
                    {"type": "tool_result", "tool_use_id": "toolu_2", "content": "2 meetings today"},
                ],
            }
        ]

        result = _conversation_to_openai_messages("System", conversation)

        assert result[1:] == [
            {"role": "tool", "tool_call_id": "toolu_1", "content": "3 emails found"},
            {"role": "tool", "tool_call_id": "toolu_2", "content": "2 meetings today"},
        ]


class TestTimedTraceCall:
    """Diagnostic instrumentation added 2026-07-03 to pin down unexplained
    9-31s gaps observed between a model response arriving and the next log
    line — every trace_context.record_event/record_tool_call call inside
    run_agentic_loop now goes through this wrapper so the exact duration of
    each Postgres write is logged instead of inferred from surrounding gaps."""

    async def test_awaits_the_coroutine_and_returns_its_result_effect(self):
        from agent7.engine.agent import _timed_trace_call

        recorder = AsyncMock()
        await _timed_trace_call(recorder(run_id="r1"), "model.call.completed", iteration=0)

        recorder.assert_awaited_once_with(run_id="r1")

    async def test_logs_the_iteration_as_1_indexed(self, caplog):
        import logging

        from agent7.engine.agent import _timed_trace_call

        async def fast_call():
            return None

        with caplog.at_level(logging.INFO, logger="agent7.engine.agent"):
            await _timed_trace_call(fast_call(), "tool.policy.decision", iteration=2)

        assert any(
            "tool.policy.decision" in record.message and "iteration 3" in record.message
            for record in caplog.records
        )

    async def test_propagates_exceptions_from_the_wrapped_call(self):
        from agent7.engine.agent import _timed_trace_call

        async def failing_call():
            raise RuntimeError("Postgres down")

        with pytest.raises(RuntimeError, match="Postgres down"):
            await _timed_trace_call(failing_call(), "record_tool_call(executed)", iteration=0)
