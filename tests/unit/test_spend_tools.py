"""Consolidated tech-spend tool (tools/spend_tools.py)."""

from __future__ import annotations

import ast
from unittest.mock import MagicMock, patch

import pytest

from agent7.tools.spend_tools import register_tech_spend_tool

pytestmark = [pytest.mark.asyncio]


def _registry():
    reg = MagicMock()
    reg.tools = {}
    reg.register_custom_tool = lambda name, description, input_schema, handler: \
        reg.tools.update({name: handler})
    return reg


def _config(admin_key="", billing_key="", subs=""):
    c = MagicMock()
    c.anthropic_admin_key.get_secret_value.return_value = admin_key
    c.openrouter_billing_key.get_secret_value.return_value = billing_key
    c.deepseek_api_key.get_secret_value.return_value = "sk-or-bot"
    c.subscriptions = subs
    return c


class TestTechSpendReport:
    async def test_unconfigured_providers_report_gracefully(self):
        reg = _registry()
        register_tech_spend_tool(reg, _config())
        with patch("agent7.tools.spend_tools._openrouter_credits") as orc, \
             patch("boto3.client", side_effect=RuntimeError("no creds")):
            orc.return_value = {"status": "ok", "account": "x", "used_usd": 1}

            async def fake_or(key, label):
                return {"status": "ok", "account": label, "used_usd": 1}
            orc.side_effect = fake_or
            out = ast.literal_eval(await reg.tools["tech_spend_report"](days=7))
        assert out["anthropic_api"]["status"] == "not_configured"
        assert "Admin API key" in out["anthropic_api"]["how"]
        assert out["gemini"]["status"] == "no_spend_api"
        assert out["aws"]["status"] == "error"  # boto3 blew up, tool did not

    async def test_subscriptions_summed_from_config(self):
        reg = _registry()
        subs = ('[{"name": "Claude Code Max — team tools", "usd_per_month": 200},'
                ' {"name": "Claude Code — hello@example.com", "usd_per_month": 100}]')
        register_tech_spend_tool(reg, _config(subs=subs))
        with patch("agent7.tools.spend_tools._openrouter_credits") as orc, \
             patch("boto3.client", side_effect=RuntimeError("no creds")):
            async def fake_or(key, label):
                return {"status": "ok", "account": label}
            orc.side_effect = fake_or
            out = ast.literal_eval(await reg.tools["tech_spend_report"](days=7))
        assert out["flat_subscriptions"]["total_usd_per_month"] == 300.0
        assert len(out["flat_subscriptions"]["items"]) == 2
