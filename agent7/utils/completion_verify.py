"""Cross-medium completion verification — shared by the nudger and the sweep.

The evidence for "done" usually lives OUTSIDE Slack: the reply sits in the
assignee's Sent mail, the meeting is on the calendar, the doc is in Drive.
Any code that treats an action item as open must be able to check all four
sources — the episodic-memory-only detector missed everything done over
email (user complaint 2026-07-21: "someone replied to the email but agent7
still shows the task as open").

Impersonation matters: Gmail/Drive evidence lives in the ASSIGNEE's
account, so the verification loop must run as that user (user_id=slack_id).
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

READ_ONLY_VERIFY_TOOLS = {
    "slack_search_messages", "gmail_fetch_emails",
    "calendar_find_events", "drive_list_files",
}

VERIFY_PROMPT = """You are verifying whether action items are ALREADY DONE
before Agent 7 reminds {name} about them. Reminding someone about finished
work is worse than no reminder — check thoroughly first.

For EACH item below, look for completion evidence using your tools:
- gmail_fetch_emails: for "reply to X" / "send the email" items, search
  their SENT mail first — query with `in:sent` plus recipient/topic words
  (e.g. `in:sent to:ravi proposal`). A sent reply on the topic = done.
- slack_search_messages: messages saying it's done/sent/shipped/shared, or
  showing the artifact (a link to the doc, the announcement itself)
- calendar_find_events: the meeting was scheduled/held if the item was to
  set one up
- drive_list_files: the doc/sheet exists if the item was to create one

Be efficient: one or two targeted searches per item, not exhaustive sweeps.

Also check TIMING: if an item is about attending/holding a meeting or an
event, use calendar_find_events — if that event has NOT happened yet, the
item is not overdue work and must not be nudged.

Return STRICT JSON only — an array with one object per item:
[{{"item_id": "...", "status": "done" | "open" | "not_yet", "evidence": "one line"}}]
- "done" ONLY with concrete evidence you actually found via tools.
- "not_yet" ONLY when the underlying event/deadline verifiably hasn't
  occurred yet (e.g. the calendar event is in the future).
- No evidence either way -> "open". Never guess "done" or "not_yet"."""


async def verify_items_done(
    agent: Any,
    tool_registry: Any,
    slack_id: str,
    display_name: str,
    items: list[dict],
    max_iterations: int = 6,
) -> dict[str, dict[str, str]]:
    """Run the read-only evidence check as the assignee.

    Returns {"done": {item_id: evidence}, "not_yet": {item_id: evidence}} —
    anything absent from both is unverified and stays open. Raises nothing:
    on any failure returns empty verdicts (callers degrade to treating all
    items as open)."""
    if not tool_registry or not items:
        return {"done": {}, "not_yet": {}}
    try:
        lines = []
        for it in items:
            due = str(it.get("due_date", "") or "")
            lines.append(
                f"- item_id={it.get('item_id')}: {it.get('description', '')}"
                + (f" (due {due})" if due else "")
            )
        schemas = [t for t in tool_registry.get_all_tool_schemas()
                   if t.get("name") in READ_ONLY_VERIFY_TOOLS]
        result = (await agent.run_agentic_loop(
            system_prompt=VERIFY_PROMPT.format(name=display_name),
            messages=[{"role": "user", "content": "\n".join(lines)}],
            tool_schemas=schemas,
            max_iterations=max_iterations,
            user_id=slack_id,
        )).text
        start, end = result.find("["), result.rfind("]")
        verdicts = json.loads(result[start:end + 1]) if start != -1 else []
        out: dict[str, dict[str, str]] = {"done": {}, "not_yet": {}}
        for v in verdicts:
            if not isinstance(v, dict):
                continue
            status = v.get("status")
            if status in ("done", "not_yet"):
                out[status][str(v.get("item_id"))] = str(v.get("evidence", ""))[:200]
        return out
    except Exception:
        logger.exception("Cross-medium verification failed for %s", display_name)
        return {"done": {}, "not_yet": {}}
