"""The agent's name and its organisation are configuration, not code."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import agent7.org as org

pytestmark = [pytest.mark.asyncio]


class TestBrand:
    def test_default_name_is_a_noop(self):
        payload = {"text": "Agent 7 here", "blocks": [{"text": "Agent 7"}]}
        assert org.brand(payload) is payload

    def test_rename_reaches_nested_payloads(self, monkeypatch):
        monkeypatch.setattr(org, "AGENT_NAME", "Jarvis")
        out = org.brand(
            {
                "messages": [{"role": "system", "content": "You are Agent 7, Chief of Staff."}],
                "blocks": [{"type": "header", "text": {"text": "Agent 7"}}, 7, None],
                "label": ("Agent 7:", "kept"),
            }
        )
        assert out["messages"][0]["content"] == "You are Jarvis, Chief of Staff."
        assert out["blocks"][0]["text"]["text"] == "Jarvis" and out["blocks"][1:] == [7, None]
        assert out["label"] == ("Jarvis:", "kept")


class TestInstall:
    async def test_not_installed_for_default_name(self):
        assert org.install_branding() is False

    async def test_model_and_slack_calls_are_branded_when_renamed(self, monkeypatch):
        from openai.resources.chat.completions import AsyncCompletions
        from slack_sdk.web.async_client import AsyncWebClient

        seen = {}

        async def fake_create(self, *a, **kw):
            seen["llm"] = kw
            return "ok"

        async def fake_api_call(self, api_method, **kw):
            seen["slack"] = (api_method, kw)
            return "ok"

        monkeypatch.setattr(AsyncCompletions, "create", fake_create)
        monkeypatch.setattr(AsyncWebClient, "api_call", fake_api_call)
        monkeypatch.setattr(org, "AGENT_NAME", "Jarvis")
        monkeypatch.setattr(org, "_installed", False)
        assert org.install_branding() is True

        await AsyncCompletions.create(
            SimpleNamespace(),
            model="m",
            messages=[{"role": "system", "content": "You are Agent 7."}],
            tools=[{"function": {"description": "DM someone as Agent 7"}}],
        )
        assert seen["llm"]["messages"][0]["content"] == "You are Jarvis."
        assert seen["llm"]["tools"][0]["function"]["description"] == "DM someone as Jarvis"
        assert seen["llm"]["model"] == "m"

        await AsyncWebClient.api_call(
            SimpleNamespace(),
            "chat.postMessage",
            json={"channel": "C1", "text": "Agent 7 needs you"},
        )
        assert seen["slack"] == (
            "chat.postMessage",
            {"json": {"channel": "C1", "text": "Jarvis needs you"}},
        )
