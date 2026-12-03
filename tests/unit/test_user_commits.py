"""Per-person commit history across all branches (github_user_commits).

2026-07-27: Riley asked "my commits on Monday, strictly the commits" and the
agent had NO tool for it — only org-wide PR counts and recent PRs — so it
looped to the iteration limit. This tool answers it directly.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.tools.devops_tools import register_github_tools

pytestmark = [pytest.mark.asyncio]


def _reg(commits_return):
    gh = MagicMock()
    gh.is_available = True
    gh.org = "your-org"
    gh.commits_by_author = AsyncMock(return_value=commits_return)
    tools = {}

    class _Reg:
        postgres = MagicMock()
        def register_custom_tool(self, name, description, input_schema, handler):
            tools[name] = handler
    reg = _Reg()
    reg.postgres.get_user_identity = AsyncMock(
        return_value={"github_login": "anshAcme"})
    reg.postgres.get_all_user_identities = AsyncMock(return_value=[
        {"github_login": "anshAcme", "real_name": "Riley Chen", "display_name": "Riley"},
    ])
    register_github_tools(reg, gh)
    return tools, gh, reg


class TestUserCommitsTool:
    async def test_tool_is_registered(self):
        tools, _, _ = _reg({"total_commits": 0, "repos": []})
        assert "github_user_commits" in tools

    async def test_me_resolves_to_requester_github_login(self):
        tools, gh, _ = _reg({"total_commits": 11, "repos": [
            {"repo": "acme-canvas", "count": 2, "commits": []}]})
        out = await tools["github_user_commits"](
            user_id="UANSH", author="me",
            since="2026-07-27T00:00:00+05:30", until="2026-07-27T23:59:59+05:30")
        assert gh.commits_by_author.await_args.args[0] == "anshAcme"
        assert "11" in out and "acme-canvas" in out

    async def test_name_resolves_to_login(self):
        tools, gh, _ = _reg({"total_commits": 3, "repos": []})
        await tools["github_user_commits"](user_id="UX", author="Riley")
        assert gh.commits_by_author.await_args.args[0] == "anshAcme"

    async def test_default_window_when_no_since(self):
        tools, gh, _ = _reg({"total_commits": 0, "repos": []})
        await tools["github_user_commits"](user_id="UX", author="me")
        # since was defaulted (non-empty ISO passed to the stats method)
        assert gh.commits_by_author.await_args.kwargs["since_iso"]
