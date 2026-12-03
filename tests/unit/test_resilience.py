"""Unit tests for the retry/circuit-breaker and tool failure handling."""

from __future__ import annotations

from agent7.engine.resilience import handle_tool_failure, retry_on_transient


class TestHandleToolFailure:
    """Tests for user-friendly error message generation."""

    def test_timeout_error(self):
        msg = handle_tool_failure("gmail_send", TimeoutError("timed out"))
        assert "timed out" in msg.lower()
        assert "gmail_send" in msg

    def test_permission_error(self):
        msg = handle_tool_failure("drive_upload", PermissionError("forbidden"))
        assert "permission" in msg.lower()
        assert "drive_upload" in msg
        assert "OAuth" in msg

    def test_generic_error(self):
        msg = handle_tool_failure("calendar_create", RuntimeError("connection reset"))
        assert "calendar_create" in msg
        assert "connection reset" in msg

    def test_value_error(self):
        msg = handle_tool_failure("search_tool", ValueError("invalid query"))
        assert "search_tool" in msg


class TestRetryDecorator:
    """Tests for the retry configuration."""

    def test_retry_decorator_exists(self):
        """Verify retry_on_transient is a callable decorator."""
        assert callable(retry_on_transient)

    def test_retry_can_decorate_function(self):
        """Verify retry_on_transient can be used as a decorator."""
        @retry_on_transient
        def dummy_func():
            return "ok"

        # The decorated function should have tenacity retry state
        assert hasattr(dummy_func, "retry")
        assert dummy_func.retry is not None
