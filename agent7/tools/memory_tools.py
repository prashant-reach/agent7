"""Agent-facing management tools for Agent 7's own state stores.

The rev-60 action-items lesson, generalized: any store the agent can only
ADD to (or not touch at all) eventually produces the same failure — someone
says "forget that" / "that's wrong, remove it" / "move that to Friday", the
model claims compliance it cannot perform, and the stale entry reappears in
every brief and retrieval. Every store the agent is expected to track gets
the full loop here: add, list/search, remove/update — and every handler
returns ground truth about what actually changed, so the model relays it
verbatim instead of inventing an outcome.

Covers:
- memories     (Qdrant)    save_memory / search_memories / forget_memories
- decisions    (Postgres)  list_recent_decisions / delete_decisions
- action items (Postgres)  update_action_item — create/list/close live in
                           registry.py's _register_action_item_tool

Honesty contract with the memory backend: Gemini embeddings can be quota-
exhausted, in which case saves and searches silently no-op at the store
layer. These tools surface that state explicitly ("backend unavailable —
NOT saved") rather than letting the model claim success.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Below this similarity score a query-based forget refuses to delete and
# instead returns candidates with ids — deleting memories on a weak fuzzy
# match is worse than making the model do one precise follow-up call.
_FORGET_SCORE_FLOOR = 0.55

_STOPWORDS = {
    "the", "one", "that", "this", "item", "task", "about", "with", "from",
    "and", "for", "please", "drop", "close", "done", "mark", "remove",
    "delete", "decision", "forget",
}


def _keyword_match(query: str, text: str) -> bool:
    """Same matcher shape as close_action_items: exact-id/substring, or ≥60%
    of the query's meaningful words appearing in the text."""
    q = (query or "").strip().lower()
    t = (text or "").lower()
    if not q:
        return False
    if q in t:
        return True
    q_words = {w for w in q.split() if len(w) > 2 and w not in _STOPWORDS}
    if not q_words:
        return False
    matched = sum(w in t for w in q_words)
    return matched >= max(1, round(0.6 * len(q_words)))


_BACKEND_DOWN = (
    "Memory backend is unavailable (embedding quota exhausted) — {verb}. "
    "Tell the requester honestly; do not claim it worked."
)


def register_memory_tools(registry: Any, memory_store: Any, postgres: Any) -> None:
    """Register the store-management tools on the ToolRegistry."""

    # ── Memories (Qdrant) ────────────────────────────────────────────

    async def save_memory(
        user_id: str, content: str, scope: str = "user", about_slack_id: str = "",
    ) -> str:
        content = (content or "").strip()
        if not content:
            return "Error: content is required — say what to remember."
        from agent7.utils.identity_guard import (
            IDENTITY_OVERRIDE_REFUSAL,
            is_identity_override,
        )

        if is_identity_override(content):
            return IDENTITY_OVERRIDE_REFUSAL
        meta = {"source": "explicit_tool", "saved_by": user_id}
        try:
            if scope == "org":
                result = await memory_store.add_org_memory(
                    content, memory_type="org_knowledge", metadata=meta,
                )
            else:
                result = await memory_store.add_user_memory(
                    about_slack_id or user_id, content,
                    memory_type="user_context", metadata=meta,
                )
        except Exception as e:  # noqa: BLE001
            logger.warning("save_memory failed: %s", e)
            return f"Error saving memory: {e}"
        if not result or result.get("error") or not result.get("id"):
            return _BACKEND_DOWN.format(verb="NOT saved")
        return f"Saved ({scope} memory, id {result['id']}): {content[:120]}"

    async def search_memories(
        user_id: str, query: str, scope: str = "all", limit: int = 8,
    ) -> str:
        query = (query or "").strip()
        if not query:
            return "Error: query is required."
        try:
            found = await memory_store.find_memories(
                query,
                user_id=None if scope == "org" else user_id,
                include_org=scope != "user",
                limit=max(1, min(int(limit or 8), 20)),
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("search_memories failed: %s", e)
            return f"Error searching memories: {e}"
        if found.get("status") != "ok":
            return _BACKEND_DOWN.format(verb="search could not run")
        results = found.get("results") or []
        if not results:
            return f"No stored memories matched {query!r}."
        lines = []
        for r in results:
            meta = r.get("metadata") or {}
            tag = meta.get("scope") or "user"
            created = str(meta.get("created_at") or "")[:10]
            when = f", {created}" if created else ""
            lines.append(f"- [{r.get('id')}] ({tag}{when}) {str(r.get('memory', ''))[:180]}")
        return "\n".join(lines)

    async def forget_memories(
        user_id: str, query: str = "", memory_ids: str = "",
    ) -> str:
        ids = [i for i in re.split(r"[,\s]+", memory_ids or "") if i]
        if not ids and not (query or "").strip():
            return ("Error: pass memory_ids (from search_memories) or a query "
                    "saying what to forget.")
        deleted: list[str] = []
        skipped: list[str] = []
        if ids:
            for mid in ids:
                point = await memory_store.get_memory(mid)
                if not point:
                    skipped.append(f"{mid} (not found)")
                    continue
                payload = point.get("payload") or {}
                owner = payload.get("user_id")
                if owner and owner != user_id and payload.get("scope") != "org":
                    skipped.append(f"{mid} (belongs to someone else — not deleted)")
                    continue
                await memory_store.delete(mid)
                deleted.append(str(payload.get("content") or mid)[:100])
        else:
            found = await memory_store.find_memories(query, user_id=user_id, limit=10)
            if found.get("status") != "ok":
                return _BACKEND_DOWN.format(verb="nothing was deleted")
            results = found.get("results") or []
            strong = [r for r in results if r.get("score", 0) >= _FORGET_SCORE_FLOOR]
            if not strong:
                if results:
                    cand = "; ".join(
                        f"[{r.get('id')}] {str(r.get('memory', ''))[:60]}"
                        for r in results[:5]
                    )
                    return (
                        "No confident match — nothing was deleted. Close "
                        f"candidates: {cand}. Call forget_memories again with "
                        "memory_ids to delete a specific one."
                    )
                return f"No stored memories matched {query!r} — nothing was deleted."
            for r in strong:
                await memory_store.delete(r["id"])
                deleted.append(str(r.get("memory", ""))[:100])
        note = f" Skipped: {'; '.join(skipped)}." if skipped else ""
        if not deleted:
            return f"Nothing was deleted.{note}"
        return f"Deleted {len(deleted)} memory(ies): " + "; ".join(deleted) + note

    registry.register_custom_tool(
        name="save_memory",
        description=(
            "Store a durable fact in Agent 7's memory ('remember that X'). "
            "scope 'user' = about the requester (or about_slack_id); scope "
            "'org' = company-wide knowledge everyone's context can use. If "
            "the result says the backend is unavailable, the fact was NOT "
            "saved — say so."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "content": {"type": "string",
                            "description": "The fact to remember, self-contained (no 'this')."},
                "scope": {"type": "string", "enum": ["user", "org"],
                          "description": "'user' (default) or 'org'."},
                "about_slack_id": {"type": "string",
                                   "description": "Slack ID the fact is about, if not requester."},
            },
            "required": ["content"],
        },
        handler=save_memory,
    )
    registry.register_custom_tool(
        name="search_memories",
        description=(
            "Search Agent 7's stored memories (with memory ids). Use when "
            "someone asks 'what do you know/remember about X', and ALWAYS "
            "before forgetting something specific."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for."},
                "scope": {"type": "string", "enum": ["all", "user", "org"],
                          "description": "Default 'all' (requester's + org)."},
                "limit": {"type": "integer", "description": "Max results (default 8)."},
            },
            "required": ["query"],
        },
        handler=search_memories,
    )
    registry.register_custom_tool(
        name="forget_memories",
        description=(
            "Delete stored memories. MANDATORY when someone says 'forget X', "
            "'that's wrong, remove it', or corrects a remembered fact — never "
            "claim something is forgotten without calling this and relaying "
            "its result. Prefer memory_ids from search_memories for precision; "
            "a plain query only deletes confident matches."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "memory_ids": {"type": "string",
                               "description": "Comma-separated memory ids (from search_memories)."},
                "query": {"type": "string",
                          "description": "What to forget, if you don't have ids."},
            },
            "required": [],
        },
        handler=forget_memories,
    )

    # ── Decision log (Postgres) ──────────────────────────────────────

    async def list_recent_decisions(days: int = 14) -> str:
        try:
            rows = await postgres.get_recent_decisions(max(1, min(int(days or 14), 90)))
        except Exception as e:  # noqa: BLE001
            return f"Error listing decisions: {e}"
        if not rows:
            return "No decisions logged in that window."
        lines = []
        for r in rows:
            when = str(r.get("decided_at") or r.get("created_at") or "")[:10]
            lines.append(f"- [{r.get('decision_id')}] {r.get('summary', '')} ({when})")
        return "\n".join(lines)

    async def delete_decisions(query: str) -> str:
        q = (query or "").strip()
        if not q:
            return "Error: query is required — say which decision(s) to delete."
        try:
            rows = await postgres.get_recent_decisions(90)
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
        matched = [
            r for r in rows
            if str(r.get("decision_id")) == q
            or _keyword_match(q, str(r.get("summary", "")))
        ]
        if not matched:
            current = "; ".join(str(r.get("summary", ""))[:60] for r in rows[:5])
            return (f"No logged decisions matched {q!r} — nothing was deleted. "
                    f"Recent: {current or '(none)'}")
        try:
            n = await postgres.delete_decisions_by_ids(
                [str(r["decision_id"]) for r in matched]
            )
        except Exception as e:  # noqa: BLE001
            return f"Error deleting decisions: {e}"
        return f"Deleted {n} decision(s): " + "; ".join(
            str(r.get("summary", ""))[:80] for r in matched
        )

    registry.register_custom_tool(
        name="list_recent_decisions",
        description=(
            "List recently logged team decisions (with decision ids) — the "
            "entries the daily brief's decisions section reads from."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Lookback window in days (default 14)."},
            },
            "required": [],
        },
        handler=list_recent_decisions,
    )
    registry.register_custom_tool(
        name="delete_decisions",
        description=(
            "Delete logged decisions matching a query (decision id, phrase, "
            "or keywords). MANDATORY when someone says a logged decision is "
            "wrong, stale, or should be removed — never claim it's gone "
            "without calling this and relaying its result."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "Decision id, phrase, or keywords for the decision(s)."},
            },
            "required": ["query"],
        },
        handler=delete_decisions,
    )

    # ── Action items: update (create/list/close live in registry.py) ─

    async def update_action_item(
        item_id: str,
        description: str = "",
        due_date: str = "",
        owner_slack_id: str = "",
        status_note: str = "",
    ) -> str:
        from datetime import datetime as _dt

        fields: dict[str, Any] = {}
        if status_note.strip():
            fields["notes"] = status_note.strip()[:300]
        if description.strip():
            fields["description"] = description.strip()
        if due_date.strip():
            try:
                fields["due_date"] = _dt.fromisoformat(due_date.strip())
            except ValueError:
                return f"Error: due_date {due_date!r} is not ISO format (YYYY-MM-DD)."
        if owner_slack_id.strip():
            fields["user_id"] = owner_slack_id.strip()
        if not fields:
            return ("Error: nothing to change — pass status_note, description, due_date, "
                    "or owner_slack_id.")
        try:
            row = await postgres.update_action_item_fields(item_id, fields)
        except Exception as e:  # noqa: BLE001
            return f"Error updating {item_id}: {e}"
        if not row:
            return (f"No action item with id {item_id!r} — nothing was updated. "
                    "Use list_action_items to get real ids.")
        due = f", due {str(row.get('due_date'))[:10]}" if row.get("due_date") else ""
        note = f" — status: {row['notes']}" if row.get("notes") else ""
        return (f"Updated [{row.get('item_id')}] — owner <@{row.get('user_id')}>"
                f"{due}: {row.get('description', '')}{note}")

    registry.register_custom_tool(
        name="update_action_item",
        description=(
            "Update a tracked action item: its status/progress ('in progress', "
            "'blocked on Jordan', 'waiting for vendor reply'), description, due "
            "date, or owner ('move that to Friday', 'reassign that to Jordan'). "
            "Requires the item_id from list_action_items. To mark DONE use "
            "close_action_items instead. Relay the result verbatim."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "item_id": {"type": "string",
                            "description": "The item id (from list_action_items)."},
                "status_note": {"type": "string",
                                "description": "Progress/status in the person's words, e.g. "
                                               "'in progress', 'blocked on legal', 'waiting on Riley'."},
                "description": {"type": "string", "description": "New description (optional)."},
                "due_date": {"type": "string",
                             "description": "New due date, ISO YYYY-MM-DD (optional)."},
                "owner_slack_id": {"type": "string",
                                   "description": "New owner's Slack ID (optional)."},
            },
            "required": ["item_id"],
        },
        handler=update_action_item,
    )
