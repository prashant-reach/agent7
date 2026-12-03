"""Unit tests for Agent7Config — Pydantic Settings configuration."""

from __future__ import annotations

import os

import pytest

from agent7.config import Agent7Config


class TestAgent7Config:
    """Tests for environment-driven configuration."""

    @pytest.fixture(autouse=True)
    def _isolate_env(self, monkeypatch):
        """Prevent .env file and stale env vars from leaking into tests."""
        for key in list(os.environ):
            if key.startswith("AGENT7_"):
                monkeypatch.delenv(key, raising=False)

    @pytest.fixture
    def env_vars(self, monkeypatch):
        """Set all required env vars for Agent7Config."""
        monkeypatch.setenv("AGENT7_ANTHROPIC_API_KEY", "sk-test-anthropic")
        monkeypatch.setenv("AGENT7_SLACK_BOT_TOKEN", "xoxb-test")
        monkeypatch.setenv("AGENT7_SLACK_APP_TOKEN", "xapp-test")
        monkeypatch.setenv("AGENT7_SLACK_SIGNING_SECRET", "signing-test")
        monkeypatch.setenv("AGENT7_OPENAI_API_KEY", "sk-test-openai")

    def test_loads_from_env(self, env_vars):
        config = Agent7Config(_env_file=None)
        assert config.anthropic_api_key.get_secret_value() == "sk-test-anthropic"
        assert config.slack_bot_token.get_secret_value() == "xoxb-test"
        assert config.openai_api_key.get_secret_value() == "sk-test-openai"

    def test_defaults(self, env_vars):
        config = Agent7Config(_env_file=None)
        assert config.redis_url == "redis://localhost:6379/0"
        assert config.rate_limit_per_minute == 20
        assert config.approval_timeout_seconds == 300
        assert config.max_context_tokens == 180_000
        assert config.aws_region == "us-east-1"

    def test_model_names(self, env_vars):
        config = Agent7Config(_env_file=None)
        # Primary rides the Hy3 free promo with paid DeepSeek chained behind
        # it (see config.py) — the fallback chain must never be empty.
        assert config.default_model == "tencent/hy3:free"
        assert "flash" in config.model_fallbacks
        assert "pro" in config.complex_model
        assert "flash" in config.fast_model

    def test_override_defaults(self, env_vars, monkeypatch):
        monkeypatch.setenv("AGENT7_REDIS_URL", "redis://custom:6380/1")
        monkeypatch.setenv("AGENT7_RATE_LIMIT_PER_MINUTE", "50")
        config = Agent7Config(_env_file=None)
        assert config.redis_url == "redis://custom:6380/1"
        assert config.rate_limit_per_minute == 50

    def test_secret_str_hides_values(self, env_vars):
        config = Agent7Config(_env_file=None)
        # SecretStr should not expose value in string representation
        assert "sk-test-anthropic" not in str(config.anthropic_api_key)
        assert "sk-test-anthropic" not in repr(config.anthropic_api_key)

    def test_missing_required_raises(self, monkeypatch):
        """Missing required keys should raise ValidationError."""
        # Clear all AGENT7_ env vars
        for key in list(os.environ):
            if key.startswith("AGENT7_"):
                monkeypatch.delenv(key, raising=False)
        with pytest.raises(Exception):
            Agent7Config(_env_file=None)

    def test_optional_secrets_default_empty(self, env_vars):
        config = Agent7Config(_env_file=None)
        assert config.twilio_account_sid.get_secret_value() == ""
        assert config.deepseek_api_key.get_secret_value() == ""
        assert config.openrouter_api_key_2.get_secret_value() == ""
        assert config.twilio_phone_number == ""

    def test_openrouter_keys_orders_primary_then_fallback(self, env_vars, monkeypatch):
        monkeypatch.setenv("AGENT7_DEEPSEEK_API_KEY", "sk-or-primary")
        monkeypatch.setenv("AGENT7_OPENROUTER_API_KEY_2", "sk-or-backup")
        config = Agent7Config(_env_file=None)
        assert config.openrouter_keys == ["sk-or-primary", "sk-or-backup"]

    def test_openrouter_keys_drops_unset_fallback(self, env_vars, monkeypatch):
        monkeypatch.setenv("AGENT7_DEEPSEEK_API_KEY", "sk-or-primary")
        config = Agent7Config(_env_file=None)
        assert config.openrouter_keys == ["sk-or-primary"]

    def test_openrouter_keys_empty_when_none_set(self, env_vars):
        config = Agent7Config(_env_file=None)
        assert config.openrouter_keys == []

    def test_openrouter_keys_dedupes_identical_primary_and_fallback(self, env_vars, monkeypatch):
        monkeypatch.setenv("AGENT7_DEEPSEEK_API_KEY", "sk-or-same")
        monkeypatch.setenv("AGENT7_OPENROUTER_API_KEY_2", "sk-or-same")
        config = Agent7Config(_env_file=None)
        assert config.openrouter_keys == ["sk-or-same"]


class TestCleanNextStep:
    def test_rejects_internal_reasoning(self):
        from agent7.handler import _is_clean_next_step
        for bad in [
            "Let me write the content and set up the calendar invite",
            "I'll draft the doc first",
            "The doc was created but it's empty",
            "I need to check with Dev",
            "x" * 200,
            "",
        ]:
            assert _is_clean_next_step(bad) is False, bad

    def test_accepts_clean_task(self):
        from agent7.handler import _is_clean_next_step
        for good in [
            "Draft the rollout note",
            "Send the invite to Dev",
            "Review the Q3 budget",
        ]:
            assert _is_clean_next_step(good) is True, good
