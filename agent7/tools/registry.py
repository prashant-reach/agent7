"""Dynamic tool discovery and registration — the extension point for new capabilities.

All tools are now native custom tools (no third-party aggregator):
1. Internal tools — Slack Bot SDK actions + the org directory
   (``agent7/tools/mcp_servers/internal_tools.py``).
2. Native Google Workspace — Gmail/Calendar/Drive/Sheets/Docs/Directory via a
   domain-wide-delegated service account (``agent7/tools/google_workspace.py``).
3. Web search — a single native provider tool (``agent7/tools/web_search.py``).

Execution routes through ``execute()``: every tool is a local handler. Handlers
that declare a ``user_id`` parameter are called with the requesting employee's
Slack id (used by the Google tools to resolve and impersonate their Google
account); handlers that don't are called without it.
"""

from __future__ import annotations

import inspect
import logging
import re
import uuid
from typing import Any

from agent7.tools.google_workspace import (
    GoogleWorkspaceClient,
    register_google_workspace_tools,
)
from agent7.tools.mcp_servers.internal_tools import INTERNAL_TOOL_SCHEMAS
from agent7.tools.web_search import WebSearchClient, register_web_search_tool

logger = logging.getLogger(__name__)

# Capability slugs the handler advertises in its system-prompt capabilities
# section. With domain-wide delegation every Google capability is always
# available (no per-user connect), so this is a static set rather than a
# per-user connection lookup.
ALWAYS_AVAILABLE_TOOLKITS = frozenset(
    {"gmail", "googlecalendar", "googledrive", "googlesheets", "googledocs",
     "directory", "web_search", "slack", "github", "aws"}
)


class ToolRegistry:
    """Manages all native tool sources and provides unified access."""

    def __init__(
        self,
        google_client: GoogleWorkspaceClient,
        web_search_client: WebSearchClient,
        postgres: Any,
        privilege_guard: Any = None,
        github_stats: Any = None,
    ):
        self.google = google_client
        self.web_search = web_search_client
        self.postgres = postgres
        # DrivePrivilegeGuard (tools/drive_privileges.py) — per-user access
        # control for protected Drive folders. None/inactive = no gating.
        self.privilege_guard = privilege_guard
        # GitHubStats — powers the github_* agent tools when token/org set.
        self.github_stats = github_stats
        self._custom_tools: dict = {}
        self._approval_handler = None  # Set via set_approval_handler()

    def set_approval_handler(self, handler) -> None:
        """Wire in the MessageBus approval flow for human-in-the-loop confirmation."""
        self._approval_handler = handler

    async def initialize(self) -> None:
        """Register all native tools."""
        # Internal tools (Slack SDK actions + org directory)
        for tool_def in INTERNAL_TOOL_SCHEMAS:
            self.register_custom_tool(
                name=tool_def["name"],
                description=tool_def["description"],
                input_schema=tool_def["input_schema"],
                handler=tool_def["handler"],
            )

        # Native Google Workspace tools (service account + domain-wide delegation)
        register_google_workspace_tools(
            self, self.google, self.postgres, privilege_guard=self.privilege_guard
        )

        # Native web search
        register_web_search_tool(self, self.web_search)

        # GitHub org activity + read-only AWS deployment status — the
        # engineering-visibility tools ("how much did we ship", "what's
        # deployed"). GitHub only registers when token/org are configured.
        from agent7.tools.devops_tools import register_aws_tools, register_github_tools

        register_github_tools(self, self.github_stats)
        register_aws_tools(self)

        # Explicit task creation — action items are otherwise only extracted
        # automatically from conversations; this lets someone say "create a
        # task for X" and have it tracked (nudges, briefings, follow-through
        # all read from the same action_items table).
        self._register_action_item_tool()

        logger.info("Tool registry initialized: %d tools", len(self._custom_tools))

    def _register_action_item_tool(self) -> None:
        postgres = self.postgres

        async def create_action_item(
            user_id: str,
            description: str,
            owner_slack_id: str = "",
            due_date: str = "",
            assigned_by: str = "",
        ) -> str:
            import uuid as _uuid
            from datetime import datetime as _dt

            due = None
            if due_date:
                try:
                    due = _dt.fromisoformat(due_date)
                except ValueError:
                    return f"Error: due_date {due_date!r} is not ISO format (YYYY-MM-DD)."
            item = {
                "item_id": f"manual_{_uuid.uuid4().hex[:12]}",
                "user_id": owner_slack_id or user_id,
                "assigned_by": assigned_by or user_id,
                "description": description,
                "source_type": "manual",
                "source_id": "",
                "source_channel": "",
                "due_date": due,
                "status": "open",
                "confidence": 1.0,
                "extracted_text": description,
            }
            try:
                await postgres.save_action_item(item)
            except Exception as e:  # noqa: BLE001
                logger.warning("create_action_item failed: %s", e)
                return f"Error: {e}"
            due_str = f", due {due_date}" if due_date else ""
            return f"Task created for <@{item['user_id']}>{due_str}: {description}"

        self.register_custom_tool(
            name="create_action_item",
            description=(
                "Create a tracked task/action item for someone. Agent 7 will "
                "nudge on it when due and include it in briefings. Use "
                "owner_slack_id for someone other than the requester."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "description": {"type": "string", "description": "What needs to be done."},
                    "owner_slack_id": {"type": "string", "description": "Slack ID of the task owner (defaults to the requester)."},
                    "due_date": {"type": "string", "description": "Due date, ISO format YYYY-MM-DD (optional)."},
                    "assigned_by": {"type": "string", "description": "Slack ID of who assigned it (optional)."},
                },
                "required": ["description"],
            },
            handler=create_action_item,
        )

        async def _open_items_for(user_id: str) -> list[dict]:
            """Open items across every identity the person is known by —
            Slack id plus real/display name (extractor historically keyed by
            name)."""
            idents = {user_id}
            try:
                row = await postgres.get_user_identity(user_id) or {}
                idents |= {v for v in ((row.get("real_name") or "").strip(),
                                       (row.get("display_name") or "").strip()) if v}
            except Exception:
                pass
            merged: dict[str, dict] = {}
            for ident in idents:
                try:
                    for it in await postgres.get_open_action_items(ident) or []:
                        merged[str(it.get("item_id"))] = it
                except Exception:
                    logger.debug("open-item lookup failed for %r", ident, exc_info=True)
            return list(merged.values())

        async def list_action_items(user_id: str, owner_slack_id: str = "") -> str:
            items = await _open_items_for(owner_slack_id or user_id)
            if not items:
                return "No open action items."
            lines = []
            for it in items:
                due = f" (due {str(it['due_date'])[:10]})" if it.get("due_date") else ""
                note = f" — status: {it['notes']}" if it.get("notes") else ""
                lines.append(f"- [{it.get('item_id')}] {it.get('description','')}{due}{note}")
            return "\n".join(lines)

        async def close_action_items(
            user_id: str, query: str, owner_slack_id: str = "",
        ) -> str:
            """Close open items matching the query. THE tool behind 'mark X
            done' / 'drop X' — a real incident had the model CLAIM closure
            with no tool to actually do it, and the items reappeared in every
            brief. The return value is ground truth: report exactly what it
            says."""
            q = (query or "").strip().lower()
            if not q:
                return "Error: query is required — say which item(s) to close."
            # A list of ids (from list_action_items) closes exactly those,
            # whoever owns them — "mark Dana's X done" must just work.
            ids = [x for x in re.split(r"[,\s]+", q) if re.fullmatch(r"[a-z0-9_-]{6,}", x)]
            if ids and len(ids) == len([x for x in q.split() if x]):
                closed_ids = []
                for iid in ids:
                    try:
                        ok = await postgres.mark_action_item_completed(iid)
                    except Exception as e:  # noqa: BLE001
                        return f"Error closing {iid}: {e}"
                    if ok:
                        closed_ids.append(iid)
                if closed_ids:
                    return f"Closed {len(closed_ids)} item(s): " + ", ".join(closed_ids)
            items = await _open_items_for(owner_slack_id or user_id)
            _stop = {"the", "one", "that", "this", "item", "task", "about",
                     "with", "from", "and", "for", "please", "drop", "close",
                     "done", "mark", "remove"}
            q_words = {w for w in q.split() if len(w) > 2 and w not in _stop}
            closed = []
            for it in items:
                desc = str(it.get("description", "")).lower()
                matched = sum(w in desc for w in q_words)
                if str(it.get("item_id")) == query or q in desc or (
                    q_words and matched >= max(1, round(0.6 * len(q_words)))
                ):
                    try:
                        await postgres.mark_action_item_completed(str(it["item_id"]))
                        closed.append(it.get("description", ""))
                    except Exception as e:  # noqa: BLE001
                        return f"Error closing {it.get('item_id')}: {e}"
            if not closed:
                open_now = "; ".join(str(i.get("description", ""))[:60] for i in items[:5])
                return (f"No open items matched {query!r} — nothing was closed. "
                        f"Currently open: {open_now or '(none)'}")
            return "Closed " + str(len(closed)) + " item(s): " + "; ".join(
                c[:80] for c in closed
            )

        self.register_custom_tool(
            name="list_action_items",
            description=(
                "List someone's open tracked action items (with item ids). "
                "Use before closing items or when someone asks what's on "
                "their list."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "owner_slack_id": {"type": "string", "description": "Slack ID (defaults to the requester)."},
                },
                "required": [],
            },
            handler=list_action_items,
        )
        self.register_custom_tool(
            name="close_action_items",
            description=(
                "Close/complete/drop tracked action items matching a query "
                "(item id, phrase, or keywords). MANDATORY when someone says "
                "'mark X done', 'drop X', or 'remove X from my list' — never "
                "claim an item is closed without calling this and relaying "
                "its result. Closed items stop appearing in briefs and nudges."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Item id(s) from list_action_items (preferred), or a phrase/keywords identifying the item(s)."},
                    "owner_slack_id": {"type": "string", "description": "Slack ID of the owner (defaults to the requester)."},
                },
                "required": ["query"],
            },
            handler=close_action_items,
        )

    def register_custom_tool(
        self,
        name: str,
        description: str,
        input_schema: dict,
        handler,
    ) -> None:
        """Register a custom tool with its handler."""
        self._custom_tools[name] = {
            "name": name,
            "description": description,
            "input_schema": input_schema,
            "handler": handler,
        }

    def get_all_tool_schemas(self) -> list:
        """Get all tool schemas for the model API."""
        return self.get_custom_tool_schemas()

    def get_custom_tool_schemas(self) -> list[dict]:
        """Get all tool schemas (all tools are native/custom now)."""
        return [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["input_schema"],
            }
            for t in self._custom_tools.values()
        ]

    async def execute(self, tool_name: str, tool_input: dict, user_id: str = "default") -> str:
        """Execute a tool by name.

        ``user_id`` is forwarded only to handlers that declare it (the Google
        tools use it to resolve and impersonate the employee's Google account);
        handlers that don't declare it are called without it.
        """
        tool = self._custom_tools.get(tool_name)
        if tool is None:
            logger.warning("Unknown tool requested: %s", tool_name)
            return f"Error: unknown tool '{tool_name}'."

        handler = tool["handler"]
        if "user_id" in inspect.signature(handler).parameters:
            result = await handler(user_id=user_id, **tool_input)
        else:
            result = await handler(**tool_input)
        return str(result)

    def get_tool_provider(self, tool_name: str) -> str:
        """Return the logical provider used for a tool."""
        return "custom" if tool_name in self._custom_tools else "unknown"

    async def execute_tool(
        self,
        tool_name: str,
        tool_input: dict,
        user_id: str = "default",
        entity_id: str | None = None,
    ) -> str:
        """Backward-compatible execution wrapper for scheduled jobs.

        Several background jobs call ``execute_tool(..., entity_id=...)`` from
        an older interface. Preserve that shape and route to ``execute()``.
        """
        effective_user_id = entity_id or user_id
        return await self.execute(tool_name, tool_input, user_id=effective_user_id)

    async def request_approval(
        self,
        tool_name: str,
        tool_input: dict,
        *,
        user_id: str = "",
    ) -> tuple[str, bool]:
        """Request human approval for a write action.

        If an approval_handler is set (wired from MessageBus), it delegates to
        the real Slack approval flow. Otherwise auto-approves with a warning.
        """
        approval_id = f"{tool_name}_{uuid.uuid4().hex[:12]}"
        if self._approval_handler:
            approved = await self._approval_handler(
                approval_id,
                tool_name=tool_name,
                tool_input=tool_input,
                requester_user_id=user_id,
            )
            return approval_id, approved

        logger.warning(
            "Auto-approving '%s' — no approval handler wired. "
            "Set tool_registry.set_approval_handler() to enable human approval.",
            tool_name,
        )
        return approval_id, True

    def get_connected_toolkits(self, user_id: str) -> set[str]:
        """Return the capability slugs available to a user.

        With domain-wide delegation every Google capability is always
        available, so this is a static set rather than a per-user lookup.
        """
        return set(ALWAYS_AVAILABLE_TOOLKITS)

    def list_available_tools(self) -> list:
        """List all registered tool names."""
        return list(self._custom_tools.keys())
