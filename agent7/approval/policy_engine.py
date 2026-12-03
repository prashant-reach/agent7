"""YAML-based approval policy engine — configurable autonomy for tool actions."""

from __future__ import annotations

import fnmatch
from enum import Enum
from pathlib import Path

import yaml
from pydantic import BaseModel


class ApprovalDecision(str, Enum):
    AUTO_APPROVE = "auto_approve"
    AUTO_DENY = "auto_deny"
    REQUIRES_APPROVAL = "require_approval"


class PolicyRule(BaseModel):
    pattern: str
    action: ApprovalDecision
    approval_message: str | None = None


class PolicyEngine:
    """Evaluates tool approval policies from YAML configuration.

    Supports glob-style pattern matching on tool names.
    Default action is require_approval (safe by default).
    """

    def __init__(self, policies_path: str = "config/approval_policies.yaml"):
        self.rules: list[PolicyRule] = []
        self.default_action = ApprovalDecision.REQUIRES_APPROVAL
        self._load_policies(policies_path)

    def _load_policies(self, path: str) -> None:
        policies_file = Path(path)
        if not policies_file.is_absolute():
            # Resolve relative to project root (parent of agent7/)
            project_root = Path(__file__).resolve().parent.parent.parent
            policies_file = project_root / path
        if not policies_file.exists():
            return

        with open(policies_file) as f:
            config = yaml.safe_load(f)

        if not config:
            return

        for policy in config.get("policies", []):
            self.rules.append(
                PolicyRule(
                    pattern=policy["pattern"],
                    action=ApprovalDecision(policy["action"]),
                    approval_message=policy.get("approval_message"),
                )
            )

        default = config.get("default_action")
        if default:
            self.default_action = ApprovalDecision(default)

    def evaluate(self, tool_name: str, tool_input: dict | None = None) -> ApprovalDecision:
        """Evaluate approval policy for a tool call.

        Checks rules in order; first match wins.
        Falls back to default_action if no rule matches.
        """
        for rule in self.rules:
            if fnmatch.fnmatch(tool_name, rule.pattern):
                return rule.action
        return self.default_action

    def get_auto_approved_tools(self) -> list[str]:
        """Return tool patterns that are auto-approved."""
        return [r.pattern for r in self.rules if r.action == ApprovalDecision.AUTO_APPROVE]

    def get_approval_message(self, tool_name: str, tool_input: dict) -> str:
        """Get the human-readable approval message for a tool call."""
        for rule in self.rules:
            if fnmatch.fnmatch(tool_name, rule.pattern) and rule.approval_message:
                try:
                    return rule.approval_message.format(**tool_input)
                except (KeyError, IndexError):
                    return rule.approval_message
        return f"Agent 7 wants to use '{tool_name}'. Approve?"
