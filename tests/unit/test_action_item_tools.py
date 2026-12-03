"""list/close action-item tools.

Real incident (2026-07-13/14): the user asked to drop two items; the model
CLAIMED closure — twice — but had no tool to actually close anything, so the
items reappeared in every brief. close_action_items is the ground truth.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.tools.registry import ToolRegistry

pytestmark = [pytest.mark.asyncio]


def _registry():
    pg = MagicMock()
    pg.get_user_identity = AsyncMock(return_value={
        "real_name": "Alex Jordan Morgan", "display_name": "Alex"})
    items = [
        {"item_id": "a1", "description": "Schedule 15-30 min walkthrough with Pat on the linter settings"},
        {"item_id": "a2", "description": "Connect to VendorHub: link WhatsApp before capacity runs out"},
        {"item_id": "a3", "description": "Review the Q3 budget deck"},
    ]
    async def open_items(ident):
        return list(items) if ident == "U0AAAAAAAA1" else []
    pg.get_open_action_items = AsyncMock(side_effect=open_items)
    pg.mark_action_item_completed = AsyncMock()
    reg = ToolRegistry(MagicMock(), MagicMock(), pg)
    reg._register_action_item_tool()
    return reg, pg


class TestCloseActionItems:
    async def test_drop_by_keywords_closes_matching_item(self):
        reg, pg = _registry()
        out = await reg.execute("close_action_items",
                                {"query": "the vendorhub one"}, user_id="U0AAAAAAAA1")
        assert "Closed 1 item" in out and "VendorHub" in out
        pg.mark_action_item_completed.assert_awaited_once_with("a2")

    async def test_close_by_item_id(self):
        reg, pg = _registry()
        out = await reg.execute("close_action_items",
                                {"query": "a1"}, user_id="U0AAAAAAAA1")
        assert "Closed 1 item" in out
        pg.mark_action_item_completed.assert_awaited_once_with("a1")

    async def test_no_match_is_honest_and_closes_nothing(self):
        reg, pg = _registry()
        out = await reg.execute("close_action_items",
                                {"query": "zzz nonexistent"}, user_id="U0AAAAAAAA1")
        assert "nothing was closed" in out
        pg.mark_action_item_completed.assert_not_awaited()

    async def test_list_shows_open_items_with_ids(self):
        reg, _ = _registry()
        out = await reg.execute("list_action_items", {}, user_id="U0AAAAAAAA1")
        assert "[a1]" in out and "Pat" in out and "[a2]" in out
