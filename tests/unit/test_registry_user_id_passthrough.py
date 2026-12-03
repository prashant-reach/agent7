"""Regression test: ToolRegistry.execute() must forward user_id to custom
tool handlers that declare it (needed by the native Google tools to resolve a
per-user Google identity), without changing behavior for the many existing
custom tool handlers that don't declare user_id at all.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.tools.registry import ToolRegistry

pytestmark = [pytest.mark.asyncio]


def _make_registry() -> ToolRegistry:
    return ToolRegistry(
        google_client=MagicMock(),
        web_search_client=MagicMock(),
        postgres=AsyncMock(),
    )


class TestUserIdPassthrough:
    async def test_forwards_user_id_to_handlers_that_declare_it(self):
        registry = _make_registry()
        received = {}

        async def handler(user_id: str, to: str) -> str:
            received["user_id"] = user_id
            received["to"] = to
            return "sent"

        registry.register_custom_tool(
            name="gmail_send_email",
            description="test",
            input_schema={"type": "object", "properties": {}},
            handler=handler,
        )

        result = await registry.execute("gmail_send_email", {"to": "a@b.com"}, user_id="U123")

        assert result == "sent"
        assert received == {"user_id": "U123", "to": "a@b.com"}

    async def test_does_not_forward_user_id_to_handlers_that_dont_declare_it(self):
        """Existing custom tools (e.g. the internal org directory) have no
        user_id parameter — passing it anyway would raise a TypeError."""
        registry = _make_registry()
        received = {}

        async def handler(query: str) -> str:
            received["query"] = query
            return "found"

        registry.register_custom_tool(
            name="query_org_directory",
            description="test",
            input_schema={"type": "object", "properties": {}},
            handler=handler,
        )

        result = await registry.execute("query_org_directory", {"query": "eng"}, user_id="U123")

        assert result == "found"
        assert received == {"query": "eng"}

    async def test_unknown_tool_returns_error_string(self):
        registry = _make_registry()
        result = await registry.execute("not_a_real_tool", {}, user_id="U123")
        assert "unknown tool" in result.lower()
