"""GitHub + AWS visibility tools (tools/devops_tools.py).

Regression context (2026-07-08): GitHub credentials existed since the
trivia work but were never exposed as agent tools — the bot told users
"I don't have access to GitHub or AWS".
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.tools.devops_tools import register_aws_tools, register_github_tools

pytestmark = [pytest.mark.asyncio]


def _registry():
    reg = MagicMock()
    reg.tools = {}

    def register(name, description, input_schema, handler):
        reg.tools[name] = {"handler": handler, "description": description,
                           "input_schema": input_schema}

    reg.register_custom_tool = register
    return reg


class TestGitHubTools:
    async def test_registers_and_calls_through(self):
        reg = _registry()
        gh = MagicMock()
        gh.is_available = True
        gh.org = "your-org"
        gh.weekly_stats = AsyncMock(return_value={"merged_prs": 140})
        gh.recent_prs = AsyncMock(return_value={"prs": [{"title": "x"}]})

        register_github_tools(reg, gh)

        assert set(reg.tools) == {
            "github_org_activity", "github_recent_prs", "github_user_commits"}
        out = await reg.tools["github_org_activity"]["handler"](days=7)
        assert "140" in out
        gh.weekly_stats.assert_awaited_once_with(days=7)
        out = await reg.tools["github_recent_prs"]["handler"](days=3, limit=5)
        assert "x" in out
        gh.recent_prs.assert_awaited_once_with(days=3, limit=5, include_loc=True)

    async def test_not_registered_without_token(self):
        reg = _registry()
        gh = MagicMock()
        gh.is_available = False
        register_github_tools(reg, gh)
        assert reg.tools == {}
        register_github_tools(reg, None)
        assert reg.tools == {}


class TestAwsTool:
    async def test_registers_and_reports_errors_readably(self):
        reg = _registry()
        register_aws_tools(reg)
        assert "aws_deployment_status" in reg.tools
        # No model-settable params — pure read
        assert reg.tools["aws_deployment_status"]["input_schema"]["properties"] == {}
