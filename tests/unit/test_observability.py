"""Unit tests for observability helpers, metrics, and parsing."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from agent7.channels.slack_adapter import SlackAdapter
from agent7.observability.context import (
    TraceContext,
    bind_trace_context,
    clear_trace_context,
    get_trace_context,
)
from agent7.observability.logging import configure_logging
from agent7.observability.metrics import (
    messages_total,
    response_latency,
    retrieval_latency,
    token_usage,
    tool_calls_total,
)
from agent7.observability.redaction import REDACTED, scrub_payload, summarize_text
from agent7.observability.trace import TraceRecorder


class TestMetrics:
    """Tests for Prometheus metric definitions."""

    def test_messages_total_is_counter(self):
        assert messages_total._type == "counter"
        assert "channel" in messages_total._labelnames
        assert "status" in messages_total._labelnames

    def test_tool_calls_total_is_counter(self):
        assert tool_calls_total._type == "counter"
        assert "tool" in tool_calls_total._labelnames
        assert "approved" in tool_calls_total._labelnames
        assert "status" in tool_calls_total._labelnames

    def test_response_latency_is_histogram(self):
        assert response_latency._type == "histogram"
        assert "model" in response_latency._labelnames

    def test_retrieval_latency_is_histogram(self):
        assert retrieval_latency._type == "histogram"
        assert "strategy" in retrieval_latency._labelnames

    def test_token_usage_is_counter(self):
        assert token_usage._type == "counter"
        assert "model" in token_usage._labelnames
        assert "direction" in token_usage._labelnames

    def test_can_increment_metrics(self):
        messages_total.labels(channel="slack", status="success").inc()
        tool_calls_total.labels(
            tool="gmail_read",
            approved="true",
            status="success",
        ).inc()
        token_usage.labels(model="sonnet", direction="input").inc(500)
        response_latency.labels(model="sonnet").observe(1.5)
        retrieval_latency.labels(strategy="vector").observe(0.05)


class TestLogging:
    """Tests for structlog configuration."""

    def test_configure_logging_info(self):
        configure_logging("INFO")

    def test_configure_logging_debug(self):
        configure_logging("DEBUG")

    def test_configure_logging_warning(self):
        configure_logging("WARNING")


class TestTraceContextHelpers:
    def teardown_method(self):
        clear_trace_context()

    def test_bind_and_clear_trace_context(self):
        context = TraceContext(
            run_id="run-1",
            run_type="request",
            sampled_detail=True,
            request_id="req-1",
            session_id="sess-1",
            user_id="U123",
            channel="slack",
            thread_id="thread-1",
        )
        bind_trace_context(context)
        current = get_trace_context()
        assert current is not None
        assert current.run_id == "run-1"

        clear_trace_context()
        assert get_trace_context() is None


class TestRedaction:
    def test_scrub_payload_redacts_secret_keys(self):
        payload = {
            "api_key": "super-secret-value",
            "message": "hello world",
            "headers": {
                "Authorization": "Bearer abcdefghijklmnopqrstuvwxyz123456",
            },
        }

        scrubbed = scrub_payload(payload, raw=True)
        assert scrubbed["api_key"] == REDACTED
        assert scrubbed["headers"]["Authorization"] == REDACTED
        assert scrubbed["message"] == "hello world"

    def test_summarize_text_redacts_bearer_tokens(self):
        text = "Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456"
        summarized = summarize_text(text)
        assert "Bearer" not in summarized
        assert REDACTED in summarized


class TestTraceRecorder:
    @pytest.mark.asyncio
    async def test_start_run_respects_sampling(self, monkeypatch):
        postgres = AsyncMock()
        recorder = TraceRecorder(
            postgres=postgres,
            enabled=True,
            success_sample_rate=0.10,
        )

        monkeypatch.setattr("agent7.observability.trace.random.random", lambda: 0.99)
        context = await recorder.start_run(run_type="request", request_id="req-1")
        assert context is not None
        assert context.sampled_detail is False

    @pytest.mark.asyncio
    async def test_start_run_forces_detail_for_jobs(self):
        postgres = AsyncMock()
        recorder = TraceRecorder(postgres=postgres, enabled=True)

        context = await recorder.start_run(run_type="job", job_name="calendar_sync")
        assert context is not None
        assert context.sampled_detail is True


class TestSlackDebugCommandParsing:
    def test_parse_recent_failures(self):
        parsed = SlackAdapter._parse_debug_command("recent failures")
        assert parsed == {"command": "recent_failures"}

    def test_parse_request_raw(self):
        parsed = SlackAdapter._parse_debug_command("request req_123 raw")
        assert parsed["command"] == "request"
        assert parsed["target"] == "req_123"
        assert parsed["include_raw"] is True

    def test_parse_session(self):
        parsed = SlackAdapter._parse_debug_command("session thread-123")
        assert parsed == {"command": "session", "target": "thread-123"}

    def test_parse_help_for_unknown_input(self):
        parsed = SlackAdapter._parse_debug_command("show me everything")
        assert parsed == {"command": "help"}


class TestAuditLogger:
    """Tests for the AuditLogger (mocked postgres dependency)."""

    @pytest.mark.asyncio
    async def test_log_action(self):
        from agent7.observability.audit import AuditLogger

        mock_postgres = AsyncMock()
        mock_postgres.log_memory_audit = AsyncMock()

        logger = AuditLogger(postgres=mock_postgres)
        await logger.log_action(
            memory_type="episodic",
            memory_id="ep-123",
            action="created",
            reason="Session ended",
            actor="system",
        )

        mock_postgres.log_memory_audit.assert_called_once_with(
            memory_type="episodic",
            memory_id="ep-123",
            action="created",
            reason="Session ended",
            actor="system",
        )

    @pytest.mark.asyncio
    async def test_log_action_defaults(self):
        from agent7.observability.audit import AuditLogger

        mock_postgres = AsyncMock()
        mock_postgres.log_memory_audit = AsyncMock()

        logger = AuditLogger(postgres=mock_postgres)
        await logger.log_action(
            memory_type="semantic",
            memory_id="fact-456",
            action="deleted",
        )

        mock_postgres.log_memory_audit.assert_called_once_with(
            memory_type="semantic",
            memory_id="fact-456",
            action="deleted",
            reason="",
            actor="system",
        )
