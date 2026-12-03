"""Unit tests for the MessageBus — deduplication, rate limiting, approval flow."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.channels.message_bus import MessageBus
from agent7.channels.models import AgentResponse, UnifiedMessage
from agent7.models.sensory import ChannelType


def _make_message(text="Hello", user_id="U123") -> UnifiedMessage:
    return UnifiedMessage(
        channel=ChannelType.SLACK,
        channel_id="C456",
        user_id=user_id,
        text=text,
    )


class TestMessageBus:
    """Tests for the central message router."""

    @pytest.fixture
    def bus(self):
        handler = AsyncMock()
        handler.handle = AsyncMock(
            return_value=AgentResponse(text="Response from agent")
        )
        redis = AsyncMock()
        redis.is_duplicate = AsyncMock(return_value=False)
        redis.is_rate_limited = AsyncMock(return_value=False)
        return MessageBus(handler=handler, redis_store=redis)

    @pytest.mark.asyncio
    async def test_normal_message_routes_to_handler(self, bus):
        msg = _make_message("What's on my calendar?")
        resp = await bus.process(msg)
        assert resp.text == "Response from agent"
        bus.handler.handle.assert_called_once_with(msg)

    @pytest.mark.asyncio
    async def test_duplicate_message_is_silently_suppressed(self, bus):
        """A duplicate (Slack event redelivery) must produce SILENCE — the
        old sentinel '(duplicate message ignored)' was posted into channels
        as a real reply (incident 2026-07-21)."""
        bus.redis.is_duplicate = AsyncMock(return_value=True)
        msg = _make_message("Hello")
        resp = await bus.process(msg)
        assert resp.text == ""
        assert resp.metadata.get("suppress_reply") is True
        assert resp.metadata.get("trace_status") == "duplicate"
        bus.handler.handle.assert_not_called()

    @pytest.mark.asyncio
    async def test_rate_limited_message_rejected(self, bus):
        bus.redis.is_rate_limited = AsyncMock(return_value=True)
        msg = _make_message("Spam")
        resp = await bus.process(msg)
        assert "too quickly" in resp.text.lower()
        bus.handler.handle.assert_not_called()

    @pytest.mark.asyncio
    async def test_approval_resolve_approved(self, bus):
        """Test that resolve_approval sets the future result."""
        # Start the approval request in a background task
        async def approve_after_delay():
            await asyncio.sleep(0.05)
            await bus.resolve_approval("appr-1", True)

        task = asyncio.create_task(approve_after_delay())
        result = await bus.request_approval("appr-1", timeout_seconds=5, requester_user_id="U123")
        await task
        assert result is True

    @pytest.mark.asyncio
    async def test_approval_resolve_denied(self, bus):
        async def deny_after_delay():
            await asyncio.sleep(0.05)
            await bus.resolve_approval("appr-2", False)

        task = asyncio.create_task(deny_after_delay())
        result = await bus.request_approval("appr-2", timeout_seconds=5, requester_user_id="U123")
        await task
        assert result is False

    @pytest.mark.asyncio
    async def test_approval_timeout_defaults_deny(self, bus):
        """If no one responds in time, default to deny."""
        result = await bus.request_approval("appr-3", timeout_seconds=0.1, requester_user_id="U123")
        assert result is False

    @pytest.mark.asyncio
    async def test_approval_cleanup_after_resolve(self, bus):
        """Pending approvals should be cleaned up after resolution."""
        async def approve():
            await asyncio.sleep(0.05)
            await bus.resolve_approval("appr-4", True)

        task = asyncio.create_task(approve())
        await bus.request_approval("appr-4", timeout_seconds=5, requester_user_id="U123")
        await task
        assert "appr-4" not in bus._pending_approvals

    @pytest.mark.asyncio
    async def test_resolve_nonexistent_approval(self, bus):
        """Resolving an approval that doesn't exist should not raise."""
        await bus.resolve_approval("nonexistent", True)  # Should not raise


class TestApprovalNoSurface:
    """Email-channel users and background jobs have no Slack approval
    buttons — request_approval must deny immediately, not hang for the
    full timeout and then deny anyway."""

    @pytest.fixture
    def bus(self):
        from unittest.mock import AsyncMock

        from agent7.channels.message_bus import MessageBus

        handler = MagicMock()
        redis = MagicMock()
        redis.is_rate_limited = AsyncMock(return_value=False)
        redis.is_duplicate = AsyncMock(return_value=False)
        return MessageBus(handler, redis)

    @pytest.mark.asyncio
    async def test_email_requester_denied_instantly(self, bus):
        import time

        start = time.monotonic()
        result = await bus.request_approval(
            "appr-email", timeout_seconds=5,
            requester_user_id="email:someone@corp.com",
        )
        assert result is False
        assert time.monotonic() - start < 0.5  # no timeout wait

    @pytest.mark.asyncio
    async def test_empty_requester_denied_instantly(self, bus):
        result = await bus.request_approval("appr-job", timeout_seconds=5)
        assert result is False
