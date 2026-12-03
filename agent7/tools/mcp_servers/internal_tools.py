"""Internal tools — Slack Bot SDK tools + org directory.

ALL Slack actions go through the Slack Bot SDK (AsyncWebClient). The bot token
already has the necessary OAuth scopes for workspace management.

Google Workspace (Gmail, Drive, Calendar, Sheets, Docs, Directory) is handled
by the native client in agent7/tools/google_workspace.py.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time

logger = logging.getLogger(__name__)

# Cache Slack users for 10 minutes to avoid hitting the API on every query.
_user_cache: list[dict] = []
_cache_timestamp: float = 0
_CACHE_TTL = 600  # seconds

# Deduplication cache: (channel+text_hash) -> timestamp.
# Prevents the same message being sent to the same channel within 5 minutes.
_sent_message_cache: dict[str, float] = {}
_DEDUP_TTL = 300  # 5 minutes


def _get_slack_token() -> str:
    """Get Slack bot token at call time (not import time).

    The .env file is loaded by the app startup code AFTER this module is
    imported, so os.getenv at module level always returns empty string.
    Reading it lazily here ensures we pick up the token.
    """
    return os.getenv("AGENT7_SLACK_BOT_TOKEN", "")


def _get_slack_client():
    """Get an AsyncWebClient instance. Returns None if no token configured."""
    token = _get_slack_token()
    if not token:
        return None
    from slack_sdk.web.async_client import AsyncWebClient  # type: ignore[import-untyped]
    return AsyncWebClient(token=token)


async def _resolve_channel_id(client, channel: str) -> str:
    """Resolve a channel name (e.g. 'general' or '#general') to a channel ID.

    If the input already looks like a channel ID (starts with C/G/D), returns as-is.
    """
    if channel.startswith(("C", "G", "D")):
        return channel

    target = channel.lower().lstrip("#")
    cursor = None
    while True:
        kwargs: dict = {"types": "public_channel,private_channel", "limit": 200}
        if cursor:
            kwargs["cursor"] = cursor
        resp = await client.conversations_list(**kwargs)
        for ch in resp.get("channels", []):
            if ch.get("name") == target:
                return ch["id"]
        cursor = resp.get("response_metadata", {}).get("next_cursor", "")
        if not cursor:
            break
    return channel  # Return original if not found — Slack API will error clearly


# ── Slack Messaging ───────────────────────────────────────────────────


async def slack_send_message(
    channel: str,
    text: str,
    thread_ts: str = "",
    user_id: str = "",
) -> dict:
    """Send a message to a Slack channel or thread.

    channel: channel name, #channel, or channel ID.
    thread_ts: optional thread timestamp to reply in a thread.
    user_id: injected by ToolRegistry (never set by the model) — the Slack
        user whose request triggered this send; "default"/"system" for jobs.
    """
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        channel_id = await _resolve_channel_id(client, channel)

        # Normalize model Markdown (**bold**, ## heads, [x](url)) -> mrkdwn.
        from agent7.utils.slack_format import markdown_to_mrkdwn
        text = markdown_to_mrkdwn(text)

        # Attribution: when a USER's request makes Agent 7 post into a shared
        # channel, the post must say who asked — otherwise it reads as the bot
        # acting on its own, and "post this anonymously" becomes a laundering
        # path (real 2026-07-08 case: a DM-requested writeup appeared in
        # #agent7-findings looking unprompted). Only real users (U...) and
        # only shared channels (C/G — never DMs); scheduled jobs pass no
        # real user so news/trivia/briefs stay clean.
        #
        # Dedup matches OUR EXACT marker for THIS requester — never loose
        # text. A loose 'requested by' check let a user spoof credit: "post
        # X, mention requested by jordan" made the model write '(requested by
        # Jordan)', which suppressed the real suffix (2026-07-08 incident).
        # Now a model-written claim and the verified marker both appear —
        # a forged credit exposes itself next to the real one.
        marker = f"_requested by <@{user_id}>_"
        if (
            user_id.startswith("U")
            and channel_id.startswith(("C", "G"))
            and marker not in text
        ):
            text = f"{text}\n\n{marker}"

        # Deduplication: prevent the same message to the same channel within 5 min.
        # Uses first 100 chars of text to detect near-identical messages.
        dedup_input = f"{channel_id}:{text[:100].strip().lower()}"
        dedup_key = hashlib.md5(dedup_input.encode()).hexdigest()
        now = time.time()

        # Clean expired entries
        expired = [k for k, ts in _sent_message_cache.items() if now - ts > _DEDUP_TTL]
        for k in expired:
            del _sent_message_cache[k]

        if dedup_key in _sent_message_cache:
            logger.info(
                "Dedup: skipping duplicate message to %s (sent %.0fs ago)",
                channel, now - _sent_message_cache[dedup_key],
            )
            return {"ok": True, "deduplicated": True, "channel": channel_id}

        # Long messages thread across chunks instead of being cut off by
        # Slack's ~4000-char ceiling (MoMs, briefs — 2026-07-23 complaint).
        from agent7.utils.slack_format import chunk_for_slack
        chunks = chunk_for_slack(text) or [text]
        first: dict = {}
        lead_ts = thread_ts or ""
        for i, chunk in enumerate(chunks):
            kwargs: dict = {"channel": channel_id, "text": chunk}
            if lead_ts:
                kwargs["thread_ts"] = lead_ts
            response = await client.chat_postMessage(**kwargs)
            if i == 0:
                first = response
                if not lead_ts:
                    lead_ts = response.get("ts", "")

        # Record this message in dedup cache
        _sent_message_cache[dedup_key] = now

        return {
            "ok": first.get("ok", False),
            "channel": first.get("channel"),
            "ts": first.get("ts"),
            "thread_ts": first.get("message", {}).get("thread_ts"),
        }
    except Exception as e:
        logger.exception("Failed to send Slack message to %s", channel)
        return {"error": f"Could not send message: {e}"}


async def slack_fetch_conversation_history(
    channel: str,
    limit: int = 20,
    oldest: str = "",
    latest: str = "",
) -> dict:
    """Fetch recent messages from a Slack channel or DM.

    channel: channel name, channel ID, or DM channel ID.
    limit: number of messages (max 100).
    oldest/latest: optional timestamps to bound the range.

    Auto-joins public channels if needed (conversations.history
    requires membership even when chat_postMessage doesn't).
    """
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        channel_id = await _resolve_channel_id(client, channel)
        kwargs: dict = {"channel": channel_id, "limit": min(limit, 100)}
        if oldest:
            kwargs["oldest"] = oldest
        if latest:
            kwargs["latest"] = latest

        try:
            response = await client.conversations_history(**kwargs)
        except Exception as hist_err:
            err_str = str(hist_err)
            # Auto-join the channel if we're not a member yet
            if "not_in_channel" in err_str:
                logger.info("Auto-joining channel %s to read history", channel_id)
                try:
                    await client.conversations_join(channel=channel_id)
                    response = await client.conversations_history(**kwargs)
                except Exception as join_err:
                    logger.warning("Failed to join channel %s: %s", channel_id, join_err)
                    return {"error": f"Could not join or read channel: {join_err}"}
            else:
                raise

        messages = []
        for msg in response.get("messages", []):
            messages.append({
                "user": msg.get("user", ""),
                "text": msg.get("text", ""),
                "ts": msg.get("ts", ""),
                "thread_ts": msg.get("thread_ts"),
                "reply_count": msg.get("reply_count", 0),
            })
        return {"messages": messages, "has_more": response.get("has_more", False)}
    except Exception as e:
        logger.exception("Failed to fetch history for %s", channel)
        return {"error": f"Could not fetch history: {e}"}


async def slack_search_messages(
    query: str,
    count: int = 10,
) -> dict:
    """Search Slack messages across the workspace.

    Uses the search.messages API. Requires search:read scope.
    query: search terms (supports Slack search modifiers like from:, in:, etc.)
    """
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        response = await client.search_messages(query=query, count=min(count, 50))
        matches = response.get("messages", {}).get("matches", [])
        results = []
        for m in matches:
            results.append({
                "text": m.get("text", ""),
                "user": m.get("username", m.get("user", "")),
                "channel": m.get("channel", {}).get("name", ""),
                "ts": m.get("ts", ""),
                "permalink": m.get("permalink", ""),
            })
        return {"results": results, "total": response.get("messages", {}).get("total", 0)}
    except Exception as e:
        logger.exception("Failed to search Slack messages")
        return {"error": f"Could not search messages: {e}"}


async def slack_schedule_message(
    channel: str,
    text: str,
    post_at: int,
) -> dict:
    """Schedule a message to be sent at a future time.

    channel: channel name or ID.
    post_at: Unix timestamp for when to send the message.
    """
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        channel_id = await _resolve_channel_id(client, channel)
        response = await client.chat_scheduleMessage(
            channel=channel_id,
            text=text,
            post_at=post_at,
        )
        return {
            "ok": response.get("ok", False),
            "scheduled_message_id": response.get("scheduled_message_id"),
            "post_at": response.get("post_at"),
            "channel": response.get("channel"),
        }
    except Exception as e:
        logger.exception("Failed to schedule message in %s", channel)
        return {"error": f"Could not schedule message: {e}"}


async def slack_add_reaction(
    channel: str,
    timestamp: str,
    name: str,
) -> dict:
    """Add an emoji reaction to a message.

    name: emoji name without colons (e.g. 'thumbsup', not ':thumbsup:').
    timestamp: the 'ts' of the message to react to.
    """
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        channel_id = await _resolve_channel_id(client, channel)
        response = await client.reactions_add(
            channel=channel_id,
            timestamp=timestamp,
            name=name.strip(":"),
        )
        return {"ok": response.get("ok", False)}
    except Exception as e:
        logger.exception("Failed to add reaction")
        return {"error": f"Could not add reaction: {e}"}


# ── Slack Channel & Group Management ──────────────────────────────────


async def slack_create_channel(
    name: str,
    is_private: bool = False,
) -> dict:
    """Create a new Slack channel (public or private).

    Channel names: lowercase, no spaces, max 80 chars. Dashes and underscores OK.
    """
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        clean_name = name.lower().replace(" ", "-")[:80]
        response = await client.conversations_create(
            name=clean_name,
            is_private=is_private,
        )
        channel = response.get("channel", {})
        return {
            "channel_id": channel.get("id"),
            "name": channel.get("name"),
            "is_private": channel.get("is_private", is_private),
            "created": True,
        }
    except Exception as e:
        error_msg = str(e)
        if "name_taken" in error_msg:
            return {"error": f"Channel #{name} already exists."}
        logger.exception("Failed to create channel %s", name)
        return {"error": f"Could not create channel: {error_msg}"}


async def slack_create_group_dm(
    user_ids: str,
) -> dict:
    """Open a group DM (multi-party direct message) with the given users.

    user_ids: comma-separated Slack user IDs (e.g. 'U123,U456,U789').
    If a group DM with exactly these users already exists, Slack returns it.
    """
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        ids = [uid.strip() for uid in user_ids.split(",") if uid.strip()]
        if len(ids) < 2:
            return {"error": "Need at least 2 user IDs for a group DM."}

        response = await client.conversations_open(users=ids)
        channel = response.get("channel", {})
        return {
            "channel_id": channel.get("id"),
            "is_new": not response.get("already_open", False),
            "created": True,
        }
    except Exception as e:
        logger.exception("Failed to create group DM")
        return {"error": f"Could not create group DM: {e}"}


async def slack_open_dm(user: str) -> dict:
    """Open or retrieve a 1:1 DM channel with a user.

    Accepts a Slack user ID (e.g. 'U0AAAAAAAA4') or a person's name.
    Returns the DM channel ID so you can read messages with
    slack_fetch_conversation_history.
    """
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        user_id = user.strip()

        # If not a Slack user ID, resolve name → Slack ID via org directory
        if not user_id.startswith("U"):
            result = await query_org_directory(name=user_id)
            people = result.get("people", [])
            if not people:
                return {"error": f"Could not find user '{user}' in the workspace."}
            user_id = people[0]["slack_id"]

        dm = await client.conversations_open(users=[user_id])
        channel = dm.get("channel", {})
        return {
            "channel_id": channel.get("id", ""),
            "user_id": user_id,
        }
    except Exception as e:
        logger.exception("Failed to open DM with %s", user)
        return {"error": f"Could not open DM: {e}"}


async def slack_invite_to_channel(
    channel: str,
    user_ids: str,
) -> dict:
    """Invite one or more users to a Slack channel.

    channel: channel name or ID.
    user_ids: comma-separated Slack user IDs.
    """
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        ids = [uid.strip() for uid in user_ids.split(",") if uid.strip()]
        channel_id = await _resolve_channel_id(client, channel)

        response = await client.conversations_invite(
            channel=channel_id,
            users=",".join(ids),
        )
        return {
            "channel_id": channel_id,
            "invited": ids,
            "ok": response.get("ok", False),
        }
    except Exception as e:
        error_msg = str(e)
        if "already_in_channel" in error_msg:
            return {"ok": True, "note": "User(s) already in channel."}
        logger.exception("Failed to invite users to %s", channel)
        return {"error": f"Could not invite to channel: {error_msg}"}


async def slack_set_channel_topic(
    channel: str,
    topic: str,
) -> dict:
    """Set the topic of a Slack channel."""
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        channel_id = await _resolve_channel_id(client, channel)
        response = await client.conversations_setTopic(
            channel=channel_id,
            topic=topic,
        )
        return {"channel_id": channel_id, "topic": topic, "ok": response.get("ok", False)}
    except Exception as e:
        logger.exception("Failed to set topic for %s", channel)
        return {"error": f"Could not set topic: {e}"}


async def slack_archive_channel(
    channel: str,
) -> dict:
    """Archive a Slack channel. Reversible — channels can be unarchived later."""
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        channel_id = await _resolve_channel_id(client, channel)
        response = await client.conversations_archive(channel=channel_id)
        return {"channel_id": channel_id, "archived": True, "ok": response.get("ok", False)}
    except Exception as e:
        logger.exception("Failed to archive %s", channel)
        return {"error": f"Could not archive channel: {e}"}


async def slack_list_channels(
    types: str = "public_channel",
    limit: int = 100,
) -> dict:
    """List Slack channels in the workspace.

    types: comma-separated — 'public_channel', 'private_channel', 'mpim', 'im'.
    """
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        response = await client.conversations_list(
            types=types,
            limit=min(limit, 200),
            exclude_archived=True,
        )
        channels = []
        for ch in response.get("channels", []):
            channels.append({
                "id": ch.get("id"),
                "name": ch.get("name"),
                "is_private": ch.get("is_private", False),
                "num_members": ch.get("num_members", 0),
                "topic": ch.get("topic", {}).get("value", ""),
                "purpose": ch.get("purpose", {}).get("value", ""),
            })
        return {"channels": channels, "total": len(channels)}
    except Exception as e:
        logger.exception("Failed to list channels")
        return {"error": f"Could not list channels: {e}"}


async def slack_find_users(
    query: str = "",
) -> dict:
    """Find Slack users by name, email, or title. Wrapper around the org directory."""
    return await query_org_directory(name=query)


async def slack_set_reminder(
    text: str,
    time_str: str,
    user: str = "",
) -> dict:
    """Set a Slack reminder.

    text: reminder message.
    time_str: when to remind — natural language ('in 30 minutes', 'tomorrow at 9am')
              or Unix timestamp.
    user: optional user ID to set the reminder for (defaults to bot's own reminders).
    """
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        kwargs: dict = {"text": text, "time": time_str}
        if user:
            kwargs["user"] = user
        response = await client.reminders_add(**kwargs)
        reminder = response.get("reminder", {})
        return {
            "ok": response.get("ok", False),
            "reminder_id": reminder.get("id"),
            "text": reminder.get("text"),
            "time": reminder.get("time"),
        }
    except Exception as e:
        logger.exception("Failed to set reminder")
        return {"error": f"Could not set reminder: {e}"}


# ── Org Directory ─────────────────────────────────────────────────────


def resolve_cached_member_name(slack_id: str) -> str:
    """Best-effort name for a Slack user id from the member cache (no API
    call). Used when formatting conversation context for the model — a raw
    <@U0AAAAAAAA1> is opaque to the LLM (Slack renders it, the model can't),
    which sent it hunting through tools to figure out who was speaking."""
    for m in _user_cache or []:
        if m.get("slack_id") == slack_id:
            return m.get("name") or m.get("display_name") or ""
    return ""


async def _fetch_slack_users() -> list[dict]:
    """Fetch all workspace members from Slack users.list API."""
    global _user_cache, _cache_timestamp

    if _user_cache and (time.time() - _cache_timestamp) < _CACHE_TTL:
        return _user_cache

    if not _get_slack_token():
        return []

    try:
        client = _get_slack_client()
        if not client:
            return []

        all_members: list[dict] = []
        cursor = None

        while True:
            kwargs: dict = {"limit": 200}
            if cursor:
                kwargs["cursor"] = cursor

            response = await client.users_list(**kwargs)
            members = response.get("members", [])

            for member in members:
                if member.get("is_bot") or member.get("deleted") or member.get("id") == "USLACKBOT":
                    continue

                profile = member.get("profile", {})
                all_members.append({
                    "slack_id": member.get("id", ""),
                    "name": profile.get("real_name", member.get("real_name", "")),
                    "display_name": profile.get("display_name", ""),
                    "email": profile.get("email", ""),
                    "title": profile.get("title", ""),
                    "phone": profile.get("phone", ""),
                    "status": profile.get("status_text", ""),
                    "timezone": member.get("tz_label", member.get("tz", "")),
                    "is_admin": member.get("is_admin", False),
                    "is_owner": member.get("is_owner", False),
                })

            cursor = response.get("response_metadata", {}).get("next_cursor", "")
            if not cursor:
                break

        _user_cache = all_members
        _cache_timestamp = time.time()
        logger.info("Cached %d Slack workspace members", len(all_members))
        return all_members

    except Exception:
        logger.exception("Failed to fetch Slack users")
        return _user_cache if _user_cache else []


async def query_org_directory(
    name: str = "",
    team: str = "",
    role: str = "",
) -> dict:
    """Look up team members from the Slack workspace.

    Searches by name (real name or display name), role (title),
    or team. Returns matching people with their contact info.
    """
    users = await _fetch_slack_users()

    if not users:
        if not _get_slack_token():
            return {
                "people": [],
                "message": "Slack bot token not configured. Set AGENT7_SLACK_BOT_TOKEN.",
            }
        return {"people": [], "message": "Could not fetch workspace members."}

    results = users
    if name:
        name_lower = name.lower()
        results = [
            u for u in results
            if name_lower in u["name"].lower()
            or name_lower in u["display_name"].lower()
        ]
    if role:
        role_lower = role.lower()
        results = [u for u in results if role_lower in u["title"].lower()]
    if team:
        team_lower = team.lower()
        results = [
            u for u in results
            if team_lower in u["title"].lower()
            or team_lower in u["name"].lower()
        ]

    people = []
    for u in results:
        person = {
            "name": u["name"],
            "email": u["email"],
            "role": u["title"],
            "slack_id": u["slack_id"],
        }
        if u["display_name"]:
            person["display_name"] = u["display_name"]
        if u["phone"]:
            person["phone"] = u["phone"]
        if u["status"]:
            person["status"] = u["status"]
        if u["timezone"]:
            person["timezone"] = u["timezone"]
        if u["is_admin"]:
            person["is_admin"] = True
        people.append(person)

    return {"people": people, "total": len(people)}


# ── Proactive DM Helper ──────────────────────────────────────────────

async def send_proactive_dm(user_slack_id: str, text: str) -> dict:
    """Open a DM with a user and send a message. Used by proactive jobs.

    Args:
        user_slack_id: Slack user ID (e.g. 'U0AAAAAAAA4').
        text: Message text (Slack mrkdwn).

    Returns:
        {"ok": True, "channel": "...", "ts": "..."} or {"error": "..."}.
    """
    client = _get_slack_client()
    if not client:
        return {"error": "Slack bot token not configured."}

    try:
        from agent7.utils.slack_format import markdown_to_mrkdwn
        text = markdown_to_mrkdwn(text)

        # Dedup: prevent identical DMs to the same user within 5 min
        dedup_input = f"dm:{user_slack_id}:{text[:100].strip().lower()}"
        dedup_key = hashlib.md5(dedup_input.encode()).hexdigest()
        now = time.time()

        if dedup_key in _sent_message_cache and now - _sent_message_cache[dedup_key] < _DEDUP_TTL:
            logger.info("Dedup: skipping duplicate proactive DM to %s", user_slack_id)
            return {"ok": True, "deduplicated": True}

        # Open (or get existing) DM channel with this user
        dm = await client.conversations_open(users=[user_slack_id])
        channel_id = dm["channel"]["id"]

        # Thread long DMs (a full MoM preview) instead of letting Slack cut
        # them off at ~4000 chars.
        from agent7.utils.slack_format import chunk_for_slack
        chunks = chunk_for_slack(text) or [text]
        first_ts = ""
        for i, chunk in enumerate(chunks):
            kwargs: dict = {"channel": channel_id, "text": chunk}
            if first_ts:
                kwargs["thread_ts"] = first_ts
            resp = await client.chat_postMessage(**kwargs)
            if i == 0:
                first_ts = resp["ts"]
        _sent_message_cache[dedup_key] = now
        return {
            "ok": True,
            "channel": channel_id,
            "ts": first_ts,
        }
    except Exception as e:
        logger.exception("send_proactive_dm failed for %s", user_slack_id)
        return {"error": str(e)}


# ── Granola (Meeting Notes) ──────────────────────────────────────────

def _get_granola_api_key() -> str:
    """Get Granola API key at call time."""
    return os.getenv("AGENT7_GRANOLA_API_KEY", "")


async def granola_list_notes(
    created_after: str = "",
    limit: int = 20,
) -> dict:
    """List recent Granola meeting notes.

    Args:
        created_after: ISO 8601 timestamp to filter notes created after this time.
        limit: Maximum number of notes to return (default 20).

    Returns:
        {"notes": [...], "has_more": bool} or {"error": "..."}.
    """
    api_key = _get_granola_api_key()
    if not api_key:
        return {"error": "Granola API key not configured."}

    try:
        import aiohttp

        params: dict = {"limit": str(limit)}
        if created_after:
            params["created_after"] = created_after

        async with aiohttp.ClientSession() as session:
            async with session.get(
                "https://api.granola.ai/v1/notes",
                headers={"Authorization": f"Bearer {api_key}"},
                params=params,
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    return {"error": f"Granola API error {resp.status}: {text[:200]}"}
                data = await resp.json()
                return {
                    "notes": data.get("notes", data.get("data", [])),
                    "has_more": data.get("hasMore", False),
                }
    except Exception as e:
        logger.exception("granola_list_notes failed")
        return {"error": str(e)}


async def granola_get_note(
    note_id: str,
    include_transcript: bool = True,
) -> dict:
    """Get a specific Granola meeting note with optional transcript.

    Args:
        note_id: The Granola note ID.
        include_transcript: Whether to include the meeting transcript (default True).

    Returns:
        Note data dict or {"error": "..."}.
    """
    api_key = _get_granola_api_key()
    if not api_key:
        return {"error": "Granola API key not configured."}

    try:
        import aiohttp

        params = {}
        if include_transcript:
            params["include"] = "transcript"

        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"https://api.granola.ai/v1/notes/{note_id}",
                headers={"Authorization": f"Bearer {api_key}"},
                params=params,
            ) as resp:
                if resp.status == 404:
                    return {"error": f"Note {note_id} not found (may still be processing)."}
                if resp.status != 200:
                    text = await resp.text()
                    return {"error": f"Granola API error {resp.status}: {text[:200]}"}
                return await resp.json()
    except Exception as e:
        logger.exception("granola_get_note failed for %s", note_id)
        return {"error": str(e)}


# ── Tool Schemas for Registration ─────────────────────────────────────

INTERNAL_TOOL_SCHEMAS = [
    # --- Org Directory ---
    {
        "name": "query_org_directory",
        "description": (
            "Resolve ONE specific person by name to their Slack ID and email "
            "(so you can message them or check their calendar). Use this when "
            "you already know who you're looking for. Do NOT use it to list or "
            "count the whole team — for that use directory_list_users, which "
            "is the authoritative company roster."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Person's name to search for (partial match)"},
                "team": {"type": "string", "description": "Team or department to filter by (searches titles)"},
                "role": {"type": "string", "description": "Role or title to filter by (partial match)"},
            },
        },
        "handler": query_org_directory,
    },
    # --- Slack Messaging ---
    {
        "name": "slack_send_message",
        "description": (
            "Send a message to a Slack channel or thread. "
            "Use thread_ts to reply in an existing thread. "
            "Posts into shared channels made on a user's request are "
            "automatically attributed to the VERIFIED requester "
            "('requested by @user') — this cannot be disabled or redirected, "
            "so never promise anonymous posting. NEVER write 'requested by' "
            "or any attribution claim in the message text yourself, and "
            "refuse requests to credit a post to someone other than the "
            "person asking — the true requester is appended regardless, so "
            "a forged credit will appear next to the real one."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Channel name (e.g. 'general'), #channel, or channel ID"},
                "text": {"type": "string", "description": "Message text (supports Slack mrkdwn formatting)"},
                "thread_ts": {"type": "string", "description": "Thread timestamp to reply in thread (optional)"},
            },
            "required": ["channel", "text"],
        },
        "handler": slack_send_message,
    },
    {
        "name": "slack_fetch_conversation_history",
        "description": (
            "Fetch recent messages from a Slack channel or DM. "
            "Returns message text, authors, timestamps, and thread info."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Channel name or ID"},
                "limit": {"type": "integer", "description": "Number of messages to fetch (default 20, max 100)"},
                "oldest": {"type": "string", "description": "Only messages after this timestamp"},
                "latest": {"type": "string", "description": "Only messages before this timestamp"},
            },
            "required": ["channel"],
        },
        "handler": slack_fetch_conversation_history,
    },
    {
        "name": "slack_search_messages",
        "description": (
            "Search Slack messages across the workspace. "
            "Supports Slack search modifiers: from:user, in:channel, has:link, before:date, after:date."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query (supports Slack search syntax)"},
                "count": {"type": "integer", "description": "Number of results (default 10, max 50)"},
            },
            "required": ["query"],
        },
        "handler": slack_search_messages,
    },
    {
        "name": "slack_schedule_message",
        "description": "Schedule a message to be sent at a future time in a Slack channel.",
        "input_schema": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Channel name or ID"},
                "text": {"type": "string", "description": "Message text"},
                "post_at": {"type": "integer", "description": "Unix timestamp for when to send"},
            },
            "required": ["channel", "text", "post_at"],
        },
        "handler": slack_schedule_message,
    },
    {
        "name": "slack_add_reaction",
        "description": "Add an emoji reaction to a Slack message.",
        "input_schema": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Channel name or ID where the message is"},
                "timestamp": {"type": "string", "description": "Timestamp (ts) of the message to react to"},
                "name": {"type": "string", "description": "Emoji name without colons (e.g. 'thumbsup')"},
            },
            "required": ["channel", "timestamp", "name"],
        },
        "handler": slack_add_reaction,
    },
    # --- Slack Channel Management ---
    {
        "name": "slack_create_channel",
        "description": (
            "Create a new Slack channel. Can be public or private. "
            "Names are auto-lowercased, spaces become dashes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Channel name (e.g. 'project-alpha')"},
                "is_private": {"type": "boolean", "description": "True for private channel (default: false)"},
            },
            "required": ["name"],
        },
        "handler": slack_create_channel,
    },
    {
        "name": "slack_create_group_dm",
        "description": (
            "Open a group DM (multi-party direct message) with multiple users. "
            "If a group DM with exactly these users exists, returns the existing one."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "user_ids": {
                    "type": "string",
                    "description": "Comma-separated Slack user IDs (e.g. 'U123,U456,U789'). Minimum 2.",
                },
            },
            "required": ["user_ids"],
        },
        "handler": slack_create_group_dm,
    },
    {
        "name": "slack_open_dm",
        "description": (
            "Open or retrieve a 1:1 DM conversation with a user. "
            "Returns the DM channel ID, which you can then use with "
            "slack_fetch_conversation_history to read messages. "
            "Accepts a Slack user ID or person's name."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "user": {
                    "type": "string",
                    "description": "Slack user ID (e.g. 'U0AAAAAAAA4') or person's name (e.g. 'Jordan')",
                },
            },
            "required": ["user"],
        },
        "handler": slack_open_dm,
    },
    {
        "name": "slack_invite_to_channel",
        "description": "Invite one or more users to a Slack channel.",
        "input_schema": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Channel name or ID"},
                "user_ids": {"type": "string", "description": "Comma-separated Slack user IDs to invite"},
            },
            "required": ["channel", "user_ids"],
        },
        "handler": slack_invite_to_channel,
    },
    {
        "name": "slack_set_channel_topic",
        "description": "Set or update the topic of a Slack channel.",
        "input_schema": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Channel name or ID"},
                "topic": {"type": "string", "description": "New topic text"},
            },
            "required": ["channel", "topic"],
        },
        "handler": slack_set_channel_topic,
    },
    {
        "name": "slack_archive_channel",
        "description": "Archive a Slack channel. This is reversible.",
        "input_schema": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Channel name or ID to archive"},
            },
            "required": ["channel"],
        },
        "handler": slack_archive_channel,
    },
    {
        "name": "slack_list_channels",
        "description": (
            "List Slack channels in the workspace. "
            "Returns channel names, IDs, member counts, and topics."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "types": {
                    "type": "string",
                    "description": "Channel types: 'public_channel', 'private_channel', 'mpim', 'im' (comma-separated, default: public_channel)",
                },
                "limit": {"type": "integer", "description": "Max channels to return (default 100)"},
            },
        },
        "handler": slack_list_channels,
    },
    {
        "name": "slack_find_users",
        "description": (
            "Resolve ONE person's name to their Slack ID for messaging them. "
            "Same purpose as query_org_directory; prefer query_org_directory. "
            "Never use to list or count the whole team — use directory_list_users."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Name or keyword to search for"},
            },
            "required": ["query"],
        },
        "handler": slack_find_users,
    },
    {
        "name": "slack_set_reminder",
        "description": (
            "Set a Slack reminder. Supports natural language time "
            "(e.g. 'in 30 minutes', 'tomorrow at 9am') or Unix timestamp."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Reminder message"},
                "time_str": {"type": "string", "description": "When to remind (natural language or Unix timestamp)"},
                "user": {"type": "string", "description": "User ID to remind (optional, defaults to bot)"},
            },
            "required": ["text", "time_str"],
        },
        "handler": slack_set_reminder,
    },
    # --- Granola (Meeting Notes) ---
    {
        "name": "granola_list_notes",
        "description": (
            "List recent meeting notes from Granola. "
            "Returns note titles, dates, and IDs. Use granola_get_note for full content."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "created_after": {
                    "type": "string",
                    "description": "ISO 8601 timestamp — only return notes created after this time (optional)",
                },
                "limit": {"type": "integer", "description": "Max notes to return (default 20)"},
            },
        },
        "handler": granola_list_notes,
    },
    {
        "name": "granola_get_note",
        "description": (
            "Get a specific Granola meeting note with its full transcript. "
            "Use this to review what was discussed in a meeting."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "note_id": {"type": "string", "description": "The Granola note ID"},
                "include_transcript": {
                    "type": "boolean",
                    "description": "Include the meeting transcript (default true)",
                },
            },
            "required": ["note_id"],
        },
        "handler": granola_get_note,
    },
]
