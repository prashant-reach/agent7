"""Layered Slack-id resolution for critical recipients (MoM approver,
founder scorecard). One-table lookups silently failed on 2026-07-22
(hello@ = calendar alias, no Slack account) — resolution now falls back to
LIVE Slack users.lookupByEmail and accepts a literal Slack id."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import agent7.utils.slack_identity as si

pytestmark = [pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def _clear_cache():
    si._cache.clear()
    yield
    si._cache.clear()


class TestResolveToSlackId:
    async def test_literal_slack_id_passes_through(self):
        assert await si.resolve_to_slack_id(MagicMock(), "U0AAAAAAAA1") == "U0AAAAAAAA1"

    async def test_identity_table_hit(self):
        pg = MagicMock()
        pg.find_identity_by_email = AsyncMock(return_value="UALEX")
        assert await si.resolve_to_slack_id(pg, "alex.morgan@example.com") == "UALEX"

    async def test_falls_back_to_live_slack_lookup(self):
        pg = MagicMock()
        pg.find_identity_by_email = AsyncMock(return_value=None)
        client = MagicMock()
        client.users_lookupByEmail = AsyncMock(
            return_value={"ok": True, "user": {"id": "UALEX"}})
        with patch("agent7.tools.mcp_servers.internal_tools._get_slack_client",
                   return_value=client):
            out = await si.resolve_to_slack_id(pg, "alex.morgan@example.com")
        assert out == "UALEX"
        client.users_lookupByEmail.assert_awaited_once_with(
            email="alex.morgan@example.com")

    async def test_alias_with_no_slack_account_returns_empty(self):
        pg = MagicMock()
        pg.find_identity_by_email = AsyncMock(return_value=None)
        client = MagicMock()
        client.users_lookupByEmail = AsyncMock(
            return_value={"ok": False, "error": "users_not_found"})
        with patch("agent7.tools.mcp_servers.internal_tools._get_slack_client",
                   return_value=client):
            assert await si.resolve_to_slack_id(pg, "hello@example.com") == ""

    async def test_successful_lookups_are_cached(self):
        pg = MagicMock()
        pg.find_identity_by_email = AsyncMock(return_value="UALEX")
        await si.resolve_to_slack_id(pg, "p@example.com")
        await si.resolve_to_slack_id(pg, "p@example.com")
        assert pg.find_identity_by_email.await_count == 1
