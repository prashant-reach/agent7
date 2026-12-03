"""Validates config/approval_policies.yaml against every REAL tool name the
agent can actually call — the native Google Workspace tools, web search, and
internal_tools.py's registrations — not synthetic fixtures.

This is the regression test for a real bug found in review: the YAML used
to have SLACK_* (uppercase) patterns that silently matched nothing, since
tool names are lowercase snake_case and fnmatch is case-sensitive. Every
Slack action fell through to require_approval, including basic replies. A
test loading synthetic patterns would never have caught this — only
cross-referencing against the actual registered tool names does.
"""

from __future__ import annotations

from agent7.approval.policy_engine import ApprovalDecision, PolicyEngine
from agent7.tools.google_workspace import GOOGLE_WORKSPACE_TOOL_NAMES
from agent7.tools.mcp_servers.internal_tools import INTERNAL_TOOL_SCHEMAS
from agent7.tools.web_search import WEB_SEARCH_TOOL_NAME

POLICY_PATH = "config/approval_policies.yaml"

# Every native tool name the model can call (excludes internal tools, which
# are checked separately below).
NATIVE_TOOL_NAMES = list(GOOGLE_WORKSPACE_TOOL_NAMES) + [WEB_SEARCH_TOOL_NAME]

# Actions that must never fall through to auto_approve — irreversible,
# external-facing, or mutating data others rely on. docs_create /
# drive_create_file are deliberately NOT here (2026-07-08): a new doc is
# internal, editable, deletable — less consequential than gmail_send_email,
# which is already auto.
# CX-first (2026-09-16, "it should just do it"): only destructive,
# hard-to-undo workspace actions keep a standing gate.
MUST_REQUIRE_APPROVAL = {
    "calendar_delete_event",
    "slack_archive_channel",
}

# Read-only actions that should not require approval — if these regress to
# require_approval, the bot becomes unusable (a human has to click approve
# on basic reads/replies).
MUST_AUTO_APPROVE = {
    "sheets_batch_update",  # "agent 7 is asking too many approvals for updating google sheets"
    "drive_upload_file",
    "slack_schedule_message",
    "send_proactive_dm",
    "gmail_fetch_emails",
    "gmail_send_email",  # email coordination requires autonomous sends; goes out as agent7@
    "gmail_reply_thread",
    "calendar_find_events",
    "calendar_create_event",  # reversible; scheduling coordination depends on it
    "drive_download_file",
    "directory_list_users",
    "web_search",
    "slack_list_channels",
    "slack_send_message",  # core conversational function, see policy comments
    "query_org_directory",
    "docs_create",  # internal + reversible; "make me a doc" must be frictionless
    "drive_create_file",
    "drive_create_folder",
    "sheets_create",  # NEW sheet + data in one call; only EXISTING-sheet edits gate
}


class TestApprovalPolicyCoverage:
    def test_every_native_tool_has_an_explicit_decision(self):
        """Every native tool should be explicitly categorized, not silently
        rely on default_action — an unmatched tool isn't necessarily wrong
        (default is safe), but it means nobody reviewed it."""
        pe = PolicyEngine(POLICY_PATH)
        unmatched = [
            name
            for name in NATIVE_TOOL_NAMES
            if not any(_matches(rule.pattern, name) for rule in pe.rules)
        ]
        assert not unmatched, (
            f"These native tools have no explicit policy rule and are "
            f"silently relying on default_action: {unmatched}"
        )

    def test_every_internal_tool_has_an_explicit_decision(self):
        pe = PolicyEngine(POLICY_PATH)
        internal_tool_names = [t["name"] for t in INTERNAL_TOOL_SCHEMAS]
        unmatched = [
            name
            for name in internal_tool_names
            if not any(_matches(rule.pattern, name) for rule in pe.rules)
        ]
        assert not unmatched, (
            f"These internal tools have no explicit policy rule and are "
            f"silently relying on default_action: {unmatched}"
        )

    def test_irreversible_actions_require_approval(self):
        pe = PolicyEngine(POLICY_PATH)
        for action in MUST_REQUIRE_APPROVAL:
            assert pe.evaluate(action) == ApprovalDecision.REQUIRES_APPROVAL, (
                f"{action} should require approval but resolves to "
                f"{pe.evaluate(action)}"
            )

    def test_core_read_and_reply_actions_are_auto_approved(self):
        pe = PolicyEngine(POLICY_PATH)
        for action in MUST_AUTO_APPROVE:
            assert pe.evaluate(action) == ApprovalDecision.AUTO_APPROVE, (
                f"{action} should be auto-approved but resolves to "
                f"{pe.evaluate(action)} — this would require a human to "
                f"approve basic bot functionality"
            )


def _matches(pattern: str, name: str) -> bool:
    import fnmatch

    return fnmatch.fnmatch(name, pattern)
