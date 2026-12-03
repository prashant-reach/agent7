"""Unit tests for ToolRegistry compatibility helpers."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.tools.registry import ToolRegistry


def _registry() -> ToolRegistry:
    return ToolRegistry(
        google_client=MagicMock(),
        web_search_client=MagicMock(),
        postgres=AsyncMock(),
    )


@pytest.mark.asyncio
async def test_execute_tool_uses_entity_id_when_provided():
    registry = _registry()
    registry.execute = AsyncMock(return_value="ok")

    result = await registry.execute_tool(
        "calendar_find_events",
        {"time_min": "now"},
        entity_id="U12345",
    )

    assert result == "ok"
    registry.execute.assert_awaited_once_with(
        "calendar_find_events",
        {"time_min": "now"},
        user_id="U12345",
    )


@pytest.mark.asyncio
async def test_execute_tool_falls_back_to_user_id():
    registry = _registry()
    registry.execute = AsyncMock(return_value="ok")

    result = await registry.execute_tool(
        "gmail_fetch_emails",
        {"query": "is:unread"},
        user_id="U67890",
    )

    assert result == "ok"
    registry.execute.assert_awaited_once_with(
        "gmail_fetch_emails",
        {"query": "is:unread"},
        user_id="U67890",
    )
