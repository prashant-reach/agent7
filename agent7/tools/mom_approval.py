"""MoM channel-post approval — no MoM reaches #meeting-notes unapproved.

Requested 2026-07-21 (Alex): every MoM must be approved by him before
it is posted to the meeting-notes channel — for any meeting.

Flow: a job (tl;dv sync / post-meeting followup) generates the MoM, queues
it here, and DMs the approver a preview with the mom id. The approver
replies in the DM ("post it" / "drop it") and the model calls
post_pending_mom / reject_pending_mom. The tool result is ground truth —
the same doctrine as every other store tool.

Queued MoMs live in Redis for 7 days (an unapproved MoM quietly expires).
The ``mom_pending:<fingerprint>`` marker keeps the OTHER MoM job from
queueing a duplicate for the same meeting.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

logger = logging.getLogger(__name__)

PENDING_TTL = 86400 * 7
_INDEX_KEY = "pending_mom_index"


async def _index(redis: Any) -> list[str]:
    try:
        return json.loads(await redis.cache_get(_INDEX_KEY) or "[]")
    except Exception:  # noqa: BLE001
        return []


async def _set_index(redis: Any, ids: list[str]) -> None:
    await redis.cache_set(_INDEX_KEY, json.dumps(ids), ttl=PENDING_TTL)


async def queue_mom_for_approval(
    redis: Any, *, title: str, channel: str, text: str, fingerprint: str = "",
) -> str:
    """Store a MoM awaiting approval; returns its mom id."""
    mom_id = f"mom_{uuid.uuid4().hex[:6]}"
    payload = {"title": title, "channel": channel, "text": text,
               "fingerprint": fingerprint}
    await redis.cache_set(f"pending_mom:{mom_id}", json.dumps(payload), ttl=PENDING_TTL)
    ids = [i for i in await _index(redis) if i != mom_id] + [mom_id]
    await _set_index(redis, ids)
    if fingerprint:
        await redis.cache_set(f"mom_pending:{fingerprint}", mom_id, ttl=PENDING_TTL)
    return mom_id


def register_mom_approval_tools(
    registry: Any, redis: Any, postgres: Any, approver_email: str,
) -> None:
    approver_email = (approver_email or "").strip().lower()
    _cache: dict[str, str] = {}

    async def _approver_slack_id() -> str:
        if not approver_email:
            return ""
        if not _cache.get("id"):
            from agent7.utils.slack_identity import resolve_to_slack_id

            _cache["id"] = await resolve_to_slack_id(postgres, approver_email)
        return _cache["id"]

    async def _gate(user_id: str) -> str | None:
        """None = allowed; otherwise the refusal text to return."""
        approver = await _approver_slack_id()
        if not approver:
            return ("MoM approval is not configured (approver identity not "
                    "found) — cannot act on pending MoMs.")
        if user_id != approver:
            return f"Only <@{approver}> can manage pending MoM posts."
        return None

    async def _load(mom_id: str) -> dict | None:
        raw = await redis.cache_get(f"pending_mom:{mom_id}")
        try:
            return json.loads(raw) if raw else None
        except Exception:  # noqa: BLE001
            return None

    async def _drop(mom_id: str) -> None:
        await redis.cache_set(f"pending_mom:{mom_id}", "", ttl=1)
        await _set_index(redis, [i for i in await _index(redis) if i != mom_id])

    async def list_pending_moms(user_id: str) -> str:
        refusal = await _gate(user_id)
        if refusal:
            return refusal
        entries = []
        for mom_id in await _index(redis):
            payload = await _load(mom_id)
            if payload:
                entries.append(f"- [{mom_id}] {payload.get('title', 'Untitled')}")
        return "\n".join(entries) if entries else "No MoMs waiting for approval."

    async def post_pending_mom(user_id: str, mom_id: str) -> str:
        from agent7.tools.mcp_servers.internal_tools import slack_send_message

        refusal = await _gate(user_id)
        if refusal:
            return refusal
        payload = await _load(mom_id)
        if not payload:
            return (f"No pending MoM with id {mom_id!r} (it may have expired "
                    "or already been posted). Use list_pending_moms.")
        result = await slack_send_message(
            channel=payload["channel"], text=payload["text"],
        )
        if not (result.get("ok") or result.get("ts")):
            return f"Posting failed: {result.get('error', 'unknown')} — MoM kept in the queue."
        if payload.get("fingerprint"):
            await redis.cache_set(
                f"mom_channel_posted:{payload['fingerprint']}", "approved", ttl=86400 * 3,
            )
        await _drop(mom_id)
        return f"Posted the MoM for *{payload.get('title', '?')}* to <#{payload['channel']}>."

    async def reject_pending_mom(user_id: str, mom_id: str) -> str:
        refusal = await _gate(user_id)
        if refusal:
            return refusal
        payload = await _load(mom_id)
        if not payload:
            return f"No pending MoM with id {mom_id!r} — nothing to drop."
        await _drop(mom_id)
        return f"Dropped the MoM for *{payload.get('title', '?')}* — it will not be posted."

    registry.register_custom_tool(
        name="list_pending_moms",
        description=("List MoMs waiting for approval before posting to "
                     "the meeting-notes channel (approver only)."),
        input_schema={"type": "object", "properties": {}, "required": []},
        handler=list_pending_moms,
    )
    registry.register_custom_tool(
        name="post_pending_mom",
        description=(
            "Publish a queued MoM to the meeting-notes channel. MANDATORY "
            "when the approver says 'post it'/'approve' about a pending MoM "
            "— never claim it was posted without calling this. Approver only."
        ),
        input_schema={
            "type": "object",
            "properties": {"mom_id": {"type": "string",
                                      "description": "The mom_... id from the approval DM."}},
            "required": ["mom_id"],
        },
        handler=post_pending_mom,
    )
    registry.register_custom_tool(
        name="reject_pending_mom",
        description=(
            "Discard a queued MoM so it is never posted ('drop it'). "
            "Approver only. Relay the result verbatim."
        ),
        input_schema={
            "type": "object",
            "properties": {"mom_id": {"type": "string",
                                      "description": "The mom_... id from the approval DM."}},
            "required": ["mom_id"],
        },
        handler=reject_pending_mom,
    )
