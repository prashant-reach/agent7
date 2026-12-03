"""Unit tests for the YAML-based approval policy engine."""

from __future__ import annotations

import pytest
import yaml

from agent7.approval.policy_engine import ApprovalDecision, PolicyEngine, PolicyRule


class TestPolicyRule:
    """Tests for the PolicyRule model."""

    def test_create_auto_approve(self):
        rule = PolicyRule(
            pattern="gmail_read*",
            action=ApprovalDecision.AUTO_APPROVE,
        )
        assert rule.pattern == "gmail_read*"
        assert rule.action == ApprovalDecision.AUTO_APPROVE
        assert rule.approval_message is None

    def test_create_with_message(self):
        rule = PolicyRule(
            pattern="gmail_send",
            action=ApprovalDecision.REQUIRES_APPROVAL,
            approval_message="Send email to {to}?",
        )
        assert rule.approval_message == "Send email to {to}?"


class TestApprovalDecision:
    """Tests for the ApprovalDecision enum."""

    def test_enum_values(self):
        assert ApprovalDecision.AUTO_APPROVE.value == "auto_approve"
        assert ApprovalDecision.AUTO_DENY.value == "auto_deny"
        assert ApprovalDecision.REQUIRES_APPROVAL.value == "require_approval"


class TestPolicyEngineNoConfig:
    """Tests for PolicyEngine when no config file exists."""

    def test_no_config_file(self):
        """When the config file doesn't exist, all tools require approval."""
        engine = PolicyEngine(policies_path="/nonexistent/path.yaml")
        assert engine.rules == []
        assert engine.default_action == ApprovalDecision.REQUIRES_APPROVAL

    def test_evaluate_defaults_to_require_approval(self):
        engine = PolicyEngine(policies_path="/nonexistent/path.yaml")
        decision = engine.evaluate("gmail_send")
        assert decision == ApprovalDecision.REQUIRES_APPROVAL

    def test_get_auto_approved_empty(self):
        engine = PolicyEngine(policies_path="/nonexistent/path.yaml")
        assert engine.get_auto_approved_tools() == []

    def test_default_approval_message(self):
        engine = PolicyEngine(policies_path="/nonexistent/path.yaml")
        msg = engine.get_approval_message("gmail_send", {"to": "alice@co.com"})
        assert "gmail_send" in msg


class TestPolicyEngineWithConfig:
    """Tests for PolicyEngine loaded from YAML config."""

    @pytest.fixture
    def config_file(self, tmp_path):
        """Create a temporary YAML config file."""
        config = {
            "default_action": "require_approval",
            "policies": [
                {
                    "pattern": "gmail_read*",
                    "action": "auto_approve",
                },
                {
                    "pattern": "calendar_list*",
                    "action": "auto_approve",
                },
                {
                    "pattern": "gmail_send",
                    "action": "require_approval",
                    "approval_message": "Send email to {to}?",
                },
                {
                    "pattern": "drive_delete*",
                    "action": "auto_deny",
                },
                {
                    "pattern": "internal_*",
                    "action": "auto_approve",
                },
            ],
        }
        path = tmp_path / "policies.yaml"
        path.write_text(yaml.dump(config))
        return str(path)

    def test_load_rules(self, config_file):
        engine = PolicyEngine(policies_path=config_file)
        assert len(engine.rules) == 5

    def test_auto_approve_exact(self, config_file):
        engine = PolicyEngine(policies_path=config_file)
        assert engine.evaluate("gmail_read_inbox") == ApprovalDecision.AUTO_APPROVE
        assert engine.evaluate("calendar_list_events") == ApprovalDecision.AUTO_APPROVE

    def test_require_approval(self, config_file):
        engine = PolicyEngine(policies_path=config_file)
        assert engine.evaluate("gmail_send") == ApprovalDecision.REQUIRES_APPROVAL

    def test_auto_deny(self, config_file):
        engine = PolicyEngine(policies_path=config_file)
        assert engine.evaluate("drive_delete_file") == ApprovalDecision.AUTO_DENY

    def test_glob_wildcard_matching(self, config_file):
        engine = PolicyEngine(policies_path=config_file)
        assert engine.evaluate("internal_wiki_search") == ApprovalDecision.AUTO_APPROVE
        assert engine.evaluate("internal_jira_read") == ApprovalDecision.AUTO_APPROVE

    def test_no_match_falls_to_default(self, config_file):
        engine = PolicyEngine(policies_path=config_file)
        assert engine.evaluate("unknown_tool") == ApprovalDecision.REQUIRES_APPROVAL

    def test_first_match_wins(self, config_file):
        """If multiple patterns could match, the first rule wins."""
        engine = PolicyEngine(policies_path=config_file)
        # "gmail_read_inbox" matches "gmail_read*" (first rule)
        assert engine.evaluate("gmail_read_inbox") == ApprovalDecision.AUTO_APPROVE

    def test_get_auto_approved_tools(self, config_file):
        engine = PolicyEngine(policies_path=config_file)
        auto_approved = engine.get_auto_approved_tools()
        assert "gmail_read*" in auto_approved
        assert "calendar_list*" in auto_approved
        assert "internal_*" in auto_approved
        assert "gmail_send" not in auto_approved

    def test_approval_message_with_format(self, config_file):
        engine = PolicyEngine(policies_path=config_file)
        msg = engine.get_approval_message("gmail_send", {"to": "alice@co.com"})
        assert msg == "Send email to alice@co.com?"

    def test_approval_message_format_error(self, config_file):
        """If format keys are missing, return raw template."""
        engine = PolicyEngine(policies_path=config_file)
        msg = engine.get_approval_message("gmail_send", {"subject": "Hi"})
        assert msg == "Send email to {to}?"

    def test_approval_message_no_template(self, config_file):
        """Tools without a custom message get the generic one."""
        engine = PolicyEngine(policies_path=config_file)
        msg = engine.get_approval_message("gmail_read_inbox", {})
        assert "gmail_read_inbox" in msg


class TestPolicyEngineCustomDefault:
    """Tests with a custom default action."""

    @pytest.fixture
    def auto_approve_config(self, tmp_path):
        config = {
            "default_action": "auto_approve",
            "policies": [
                {"pattern": "dangerous_*", "action": "auto_deny"},
            ],
        }
        path = tmp_path / "policies.yaml"
        path.write_text(yaml.dump(config))
        return str(path)

    def test_custom_default_auto_approve(self, auto_approve_config):
        engine = PolicyEngine(policies_path=auto_approve_config)
        assert engine.default_action == ApprovalDecision.AUTO_APPROVE

    def test_unmatched_gets_default(self, auto_approve_config):
        engine = PolicyEngine(policies_path=auto_approve_config)
        assert engine.evaluate("any_random_tool") == ApprovalDecision.AUTO_APPROVE

    def test_explicit_deny_overrides(self, auto_approve_config):
        engine = PolicyEngine(policies_path=auto_approve_config)
        assert engine.evaluate("dangerous_delete") == ApprovalDecision.AUTO_DENY


class TestPolicyEngineEmptyConfig:
    """Tests with an empty or minimal YAML config."""

    @pytest.fixture
    def empty_config(self, tmp_path):
        path = tmp_path / "empty.yaml"
        path.write_text("")
        return str(path)

    @pytest.fixture
    def policies_only_config(self, tmp_path):
        config = {"policies": []}
        path = tmp_path / "empty_policies.yaml"
        path.write_text(yaml.dump(config))
        return str(path)

    def test_empty_file(self, empty_config):
        engine = PolicyEngine(policies_path=empty_config)
        assert engine.rules == []
        assert engine.default_action == ApprovalDecision.REQUIRES_APPROVAL

    def test_empty_policies_list(self, policies_only_config):
        engine = PolicyEngine(policies_path=policies_only_config)
        assert engine.rules == []
