"""Slack Bot adapter — Socket Mode, @mentions, /agent7 slash command, threads.

Includes onboarding flow: first-time users are prompted to connect Google
Workspace once via Google Super, which unlocks the Google tools Agent 7 uses
most often.

Also handles real-time document ingestion — files shared in Slack are
automatically chunked, embedded, and stored in Agent 7's memory.

Channel listening: Agent 7 monitors channels it's a member of and responds
when relevant — without needing an @mention. A lightweight heuristic +
Claude classify call decides when to jump in.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler
from slack_bolt.async_app import AsyncApp

from agent7.channels.models import UnifiedMessage
from agent7.models.sensory import ChannelType
from agent7.observability.context import bind_component, bind_trace_context, clear_trace_context
from agent7.observability.metrics import debug_commands_total
from agent7.org import ORG_NAME
from agent7.utils.simple_completion import simple_completion

if TYPE_CHECKING:
    from agent7.channels.message_bus import MessageBus
    from agent7.channels.onboarding import OnboardingManager
    from agent7.ingestion.pipeline import IngestionPipeline
    from agent7.stores.redis_store import RedisStore

logger = logging.getLogger(__name__)

# Keywords that suggest Agent 7 should pay attention (case-insensitive).
# Grouped by domain — any match triggers the Claude relevance check.
_RELEVANCE_KEYWORDS = re.compile(
    r"""(?ix)                  # case-insensitive, verbose
    \b(?:
        # Scheduling / availability
        schedul|availab|free\s+(?:at|on|for|today|tomorrow)|
        when\s+(?:is|are|can)|book\s+(?:a|the)\s+meeting|
        calendar|slot|reschedul|
        # Action items / tasks
        action\s*item|follow[\s-]?up|deadline|due\s+(?:date|by|on)|
        remind(?:er)?|overdue|pending|blocked|
        # Status / updates
        status\s+(?:of|on|update)|what(?:'s| is)\s+(?:the\s+)?(?:status|update|progress)|
        standup|stand-up|blocker|
        # People / org
        who\s+(?:is|owns|can|should|knows)|
        (?:does|do)\s+(?:anyone|somebody)\s+know|
        check\s+with|ask\s+\w+|loop\s+in|
        # Decisions / context
        decision|decided|approved|sign[\s-]?off|
        # Help / requests
        can\s+(?:someone|anyone|agent)|
        need\s+help|help\s+(?:me|us|with)|
        # Meeting context
        meeting\s+notes|agenda|recap|minutes|takeaway|
        # Catch-up / context requests
        catch\s+me\s+up|what\s+did\s+i\s+miss|summary|
        # Document / file sharing
        shared\s+(?:a|the)\s+doc|sent\s+(?:a|an|the)\s+email|forwarded|attached|
        # Agent 7 by name (not @mention, just text)
        agent\s*7
    )\b
    """,
)

# Minimum message length to even consider (skip "ok", "thanks", "lol")
_MIN_CHANNEL_MSG_LENGTH = 15

RELEVANCE_CLASSIFY_PROMPT = """You are Agent 7, Chief of Staff at __ORG_NAME__. Decide if you should jump into this conversation.

You are good at: scheduling, calendar, availability, sending invites, email, action items, meeting prep, agendas, org knowledge, project status, follow-ups, context from meetings, connecting dots, looking up docs, and knowing who's working on what.

Respond with ONLY "yes" or "no".

Say "yes" — a Chief of Staff would respond to this:
- Questions about availability, scheduling, or calendar ("when is X free?", "can we meet?")
- Requests to send emails, invites, or messages
- Questions about meetings, agendas, action items, or follow-ups
- Status checks on projects, tasks, or deliverables
- Questions about people, teams, who owns what, who knows what
- Requests for context ("what happened in that meeting?", "what did we decide?")
- Anything about deadlines, reminders, or tracking commitments
- Questions where you have useful org context even if not directly asked
- Someone asking about a shared document, email, or file ("did anyone see that doc?", "what was in that email?")
- Someone asking for a summary or catch-up ("what did I miss?", "recap this for me")
- Mentions of a team member where you could add useful context (their availability, recent work, expertise)
- Coordination needs ("can someone loop in X?", "who should handle this?")

Say "no" — a Chief of Staff would stay out of this:
- Pure technical discussions (code, debugging, architecture)
- Casual chat, jokes, memes, social banter
- Short acknowledgments ("ok", "got it", "thanks", "lol")
- Someone sharing a link or article without asking anything
- Conversations where two people are clearly just talking to each other about personal topics""".replace("__ORG_NAME__", ORG_NAME)


# Processing is signalled by a reaction on the user's own message
# (eyes → checkmark), NOT by a placeholder message that then gets edited —
# an edited "working on it…" message reads worse than a quiet reaction.
_WORKING_REACTION = "eyes"
_DONE_REACTION = "white_check_mark"


class SlackAdapter:
    """Slack Bot using Socket Mode (no public URL required)."""

    def __init__(
        self,
        bot_token: str,
        app_token: str,
        message_bus: MessageBus,
        onboarding: OnboardingManager | None = None,
        ingestion_pipeline: IngestionPipeline | None = None,
        redis: RedisStore | None = None,
        openrouter_keys: list[str] | None = None,
        fast_model: str = "deepseek/deepseek-v4-flash",
        trace_recorder=None,
        debug_query_service=None,
    ):
        self.app = AsyncApp(token=bot_token)
        self.handler = AsyncSocketModeHandler(
            self.app,
            app_token,
            # Ping every 10s to keep connection alive; auto-reconnect is on by default
            ping_interval=10,
        )
        self.bus = message_bus
        self.onboarding = onboarding
        self.ingestion = ingestion_pipeline
        self.redis = redis
        # Ordered OpenRouter keys (config.openrouter_keys) for the relevance
        # classifier — primary first, then the credit-exhaustion fallback.
        self.openrouter_keys = openrouter_keys or []
        self.fast_model = fast_model
        self.trace = trace_recorder
        self.debug_query = debug_query_service
        self.bot_user_id: str | None = None
        self._register_handlers()

    def _register_handlers(self):
        @self.app.event("app_mention")
        async def handle_mention(event: dict, say, client):
            """Handle @Agent7 mentions in channels.

            Threading logic:
            - If the user @mentioned in a thread, reply in that thread.
            - If it's a top-level channel message, reply in a new thread
              (channel mentions usually warrant threaded replies to avoid clutter).
            """
            trace_context = None
            try:
                if not self.bot_user_id:
                    auth = await client.auth_test()
                    self.bot_user_id = auth["user_id"]

                text = await self._readable_text(event)
                if self.bot_user_id:
                    text = text.replace(f"<@{self.bot_user_id}>", "").strip()

                user_id = event["user"]

                # Check onboarding for first-time users
                if self.onboarding:
                    onboard_blocks = await self.onboarding.check_and_prompt(user_id)
                    if onboard_blocks:
                        await client.chat_postEphemeral(
                            channel=event["channel"],
                            user=user_id,
                            text="Welcome to Agent 7! Please connect your accounts.",
                            blocks=onboard_blocks,
                        )

                # thread_ts is only present when the user is already in a thread.
                # For channel mentions, we thread the reply to keep the channel clean.
                existing_thread = event.get("thread_ts")
                reply_thread = existing_thread or event["ts"]

                # Fetch conversation context so Claude sees the full picture
                context_text = ""
                if existing_thread:
                    thread_ctx = await self._fetch_thread_context(
                        client, event["channel"], existing_thread, event["ts"]
                    )
                    if thread_ctx:
                        context_text = thread_ctx
                else:
                    # No thread — fetch recent channel messages for context
                    channel_ctx = await self._fetch_channel_context(
                        client, event["channel"], event["ts"]
                    )
                    if channel_ctx:
                        context_text = channel_ctx

                msg = UnifiedMessage(
                    channel=ChannelType.SLACK,
                    channel_id=event["channel"],
                    user_id=user_id,
                    thread_id=reply_thread,
                    text=text,
                    context_text=context_text,
                    timestamp=datetime.fromtimestamp(float(event["ts"])),
                    raw_event=event,
                )

                trace_context = await self._start_request_trace(
                    msg, source="slack.app_mention"
                )
                response, reacted = await self._process_with_deferred_reaction(
                    client, event["channel"], event["ts"], msg
                )
                try:
                    if self._reply_suppressed(response):
                        if reacted:
                            await self._clear_working_reaction(
                                client, event["channel"], event["ts"],
                            )
                    else:
                        await self._send_final_reply(
                            say, client,
                            placeholder=None, text=response.text,
                            thread_ts=reply_thread, blocks=response.blocks,
                        )
                        if reacted:
                            await self._mark_reaction_done(client, event["channel"], event["ts"])
                    await self._finish_request_trace(trace_context, response=response)
                    trace_context = None
                except Exception as send_exc:
                    await self._finish_request_trace(
                        trace_context, response=response, error=send_exc
                    )
                    trace_context = None
                    raise

            except Exception as exc:
                if trace_context:
                    await self._finish_request_trace(trace_context, error=exc)
                    trace_context = None
                logger.exception("Error handling mention from %s", event.get("user"))
                await say(
                    text="Hit a snag processing that. Give me a second and try again.",
                    thread_ts=event.get("thread_ts", event.get("ts")),
                )

        @self.app.event("message")
        async def handle_message(event: dict, say, client):
            """Handle all messages — DMs, group DMs, and channels.

            Behavior by channel type:
            - "im" (1:1 DM): always respond, top-level replies.
            - "mpim" (group DM): always respond, threaded replies.
            - "channel"/"group" (public/private channel): respond only if
              relevant — uses keyword heuristic + Claude classify to decide.
              Always responds in threads Agent 7 already participated in.
            """
            # Messages with attachments arrive with subtype "file_share";
            # every other subtype (edits, joins, bot posts) is still ignored.
            if event.get("bot_id") or event.get("subtype") not in (None, "", "file_share"):
                return

            channel_type = event.get("channel_type", "")
            text = await self._readable_text(event)

            try:
                if not self.bot_user_id:
                    auth = await client.auth_test()
                    self.bot_user_id = auth["user_id"]

                user_id = event.get("user", "")
                if not user_id or user_id == self.bot_user_id:
                    return

                # --- DMs and Group DMs: always respond ---
                if channel_type in ("im", "mpim"):
                    await self._handle_dm_message(event, say, client, channel_type, user_id, text)
                    return

                # --- Channels: respond only if relevant ---
                if channel_type in ("channel", "group"):
                    await self._handle_channel_message(event, say, client, user_id, text)
                    return

            except Exception:
                logger.exception("Error handling message from %s", event.get("user"))

        @self.app.command("/agent7")
        async def handle_slash(ack, command: dict, say, client):
            """Handle /agent7 slash commands.

            Subcommands:
              /agent7 connect       — Show connection UI
              /agent7 connections   — Show connection status
              /agent7 today         — Show the user's command center
              /agent7 changed       — Show what's changed recently
              /agent7 <anything>    — Normal agent query
            """
            await ack()

            trace_context = None
            try:
                user_id = command["user_id"]
                text = (command.get("text") or "").strip()

                # /agent7 connect — nothing to connect (Google is org-wide now)
                if text.lower() in ("connect", "setup", "onboard"):
                    if self.onboarding:
                        blocks = self.onboarding._build_welcome_blocks()
                        await client.chat_postEphemeral(
                            channel=command["channel_id"],
                            user=user_id,
                            text="You're all set",
                            blocks=blocks,
                        )
                    else:
                        await say("Onboarding is not configured.")
                    return

                # /agent7 connections — show what's available
                if text.lower() in ("connections", "status", "apps"):
                    if self.onboarding:
                        blocks = self.onboarding.build_connection_status_blocks(user_id)
                        await client.chat_postEphemeral(
                            channel=command["channel_id"],
                            user=user_id,
                            text="What I can reach",
                            blocks=blocks,
                        )
                    else:
                        await say("Connection management is not configured.")
                    return

                if text.lower() in ("today", "focus", "command center", "command-center", "home"):
                    blocks = await self._build_command_center_blocks(user_id)
                    await client.chat_postEphemeral(
                        channel=command["channel_id"],
                        user=user_id,
                        text="Your Agent 7 command center",
                        blocks=blocks,
                    )
                    return

                if text.lower() in ("changed", "what changed", "updates", "latest"):
                    await client.chat_postEphemeral(
                        channel=command["channel_id"],
                        user=user_id,
                        text=await self._build_recent_changes_text(user_id),
                    )
                    return

                # Normal agent query (default to greeting if empty /agent7)
                msg = UnifiedMessage(
                    channel=ChannelType.SLACK,
                    channel_id=command["channel_id"],
                    user_id=user_id,
                    text=text or "hey",
                    timestamp=datetime.utcnow(),
                    raw_event=command,
                )

                trace_context = await self._start_request_trace(
                    msg, source="slack.slash.agent7"
                )
                placeholder = await self._post_processing_placeholder(say)
                response = await self.bus.process(msg)
                try:
                    if not self._reply_suppressed(response):
                        await self._send_final_reply(
                            say, client, placeholder=placeholder, text=response.text, blocks=response.blocks,
                        )
                    await self._finish_request_trace(trace_context, response=response)
                    trace_context = None
                except Exception as send_exc:
                    await self._finish_request_trace(
                        trace_context, response=response, error=send_exc
                    )
                    trace_context = None
                    raise

            except Exception as exc:
                if trace_context:
                    await self._finish_request_trace(trace_context, error=exc)
                    trace_context = None
                logger.exception("Error handling /agent7 command")
                await say(text="Hit a snag processing that. Give me a second and try again.")

        @self.app.command("/agent7-debug")
        async def handle_debug_slash(ack, command: dict, client):
            await ack()
            await self._handle_debug_command(command, client)

        # ── Approval actions ──────────────────────────────────────

        @self.app.action("agent7_approve")
        async def handle_approve(ack, body: dict):
            await ack()
            approval_id = body["actions"][0]["value"]
            await self.bus.resolve_approval(
                approval_id,
                approved=True,
                resolver_user_id=body.get("user", {}).get("id", ""),
            )

        @self.app.action("agent7_deny")
        async def handle_deny(ack, body: dict):
            await ack()
            approval_id = body["actions"][0]["value"]
            await self.bus.resolve_approval(
                approval_id,
                approved=False,
                resolver_user_id=body.get("user", {}).get("id", ""),
            )

        # ── Browser-agent login capture (secure modal -> vault) ────

        @self.app.action("agent7_add_login")
        async def handle_add_login(ack, body: dict, client):
            await ack()
            try:
                meta = json.loads(body["actions"][0].get("value") or "{}")
            except Exception:  # noqa: BLE001
                meta = {}
            site = meta.get("site", "")
            await client.views_open(
                trigger_id=body["trigger_id"],
                view={
                    "type": "modal", "callback_id": "agent7_login_modal",
                    "private_metadata": json.dumps(meta),
                    "title": {"type": "plain_text", "text": "Add a login"},
                    "submit": {"type": "plain_text", "text": "Save to vault"},
                    "close": {"type": "plain_text", "text": "Cancel"},
                    "blocks": [
                        {"type": "context", "elements": [{"type": "mrkdwn",
                         "text": "Stored in AWS Secrets Manager. Agent 7's model never sees it — it types a placeholder and the system fills the real value."}]},
                        {"type": "input", "block_id": "site",
                         "label": {"type": "plain_text", "text": "Site (domain)"},
                         "element": {"type": "plain_text_input", "action_id": "v",
                                     "initial_value": site, "placeholder": {"type": "plain_text", "text": "amazon.in"}}},
                        {"type": "input", "block_id": "username",
                         "label": {"type": "plain_text", "text": "Username / email / phone"},
                         "element": {"type": "plain_text_input", "action_id": "v"}},
                        {"type": "input", "block_id": "password",
                         "label": {"type": "plain_text", "text": "Password"},
                         "element": {"type": "plain_text_input", "action_id": "v"}},
                        {"type": "input", "block_id": "shared", "optional": True,
                         "label": {"type": "plain_text", "text": "Who can use it"},
                         "element": {"type": "checkboxes", "action_id": "v", "options": [
                             {"text": {"type": "plain_text",
                                       "text": "Company account — teammates' tasks may use it"},
                              "value": "shared"}]}},
                    ],
                },
            )

        @self.app.view("agent7_login_modal")
        async def handle_login_modal(ack, body: dict, view: dict, client):
            await ack()
            vault = getattr(self, "browser_vault", None)
            vals = view.get("state", {}).get("values", {})
            site = vals.get("site", {}).get("v", {}).get("value", "")
            username = vals.get("username", {}).get("v", {}).get("value", "")
            password = vals.get("password", {}).get("v", {}).get("value", "")
            user_id = body.get("user", {}).get("id", "")
            if not (vault and site and username and password):
                return
            from agent7.tools.browser_vault import normalize_site

            site = normalize_site(site)
            shared = bool(
                vals.get("shared", {}).get("v", {}).get("selected_options") or []
            )
            await vault.save_login(user_id, site, username, password, shared=shared)
            await self.bus.redis.cache_set(f"vault_updated:{user_id}:{site}", "1", ttl=1200)
            try:
                dm = await client.conversations_open(users=[user_id])
                await client.chat_postMessage(
                    channel=dm["channel"]["id"],
                    text=(
                        f"Saved your {site} login"
                        + (" as a company account" if shared else " — only your tasks will use it")
                        + ". Carrying on."
                    ),
                )
            except Exception:  # noqa: BLE001
                pass

        # ── Personal details form (profile store) ─────────────────

        @self.app.action("agent7_edit_profile")
        async def handle_edit_profile(ack, body: dict, client):
            await ack()
            from agent7.tools.user_profile import build_details_modal

            user_id = body.get("user", {}).get("id", "")
            store = getattr(self, "profile_store", None)
            current: dict = {}
            if store and user_id:
                try:
                    current = await store.get(user_id)
                except Exception:  # noqa: BLE001
                    logger.warning("profile prefill failed", exc_info=True)
            await client.views_open(trigger_id=body["trigger_id"], view=build_details_modal(current))

        @self.app.view("agent7_profile_modal")
        async def handle_profile_modal(ack, body: dict, view: dict, client):
            await ack()
            store = getattr(self, "profile_store", None)
            user_id = body.get("user", {}).get("id", "")
            if not (store and user_id):
                return
            vals = view.get("state", {}).get("values", {})
            details = {
                block: (v.get("v", {}).get("value") or "")
                for block, v in vals.items()
            }
            kept, refused = await store.save(user_id, details)
            await self.bus.redis.cache_set(f"profile_updated:{user_id}", "1", ttl=1200)
            from agent7.tools.user_profile import label_for

            saved = [label_for(k) for k, v in kept.items() if v]
            msg = "Saved your details" + (f": {', '.join(saved)}." if saved else ".")
            if refused:
                msg += (
                    f"\nNot stored: {', '.join(refused)} — I never keep card numbers, "
                    "full ID numbers or passwords."
                )
            msg += "\nI'll use these for forms, orders and bookings. Say *update my details* any time."
            try:
                dm = await client.conversations_open(users=[user_id])
                await client.chat_postMessage(channel=dm["channel"]["id"], text=msg)
            except Exception:  # noqa: BLE001
                pass

        # ── Onboarding connect/disconnect actions ─────────────────

        @self.app.action(re.compile(r"^agent7_connect_"))
        async def handle_connect(ack, body: dict, client):
            """Legacy 'Connect' button — nothing to connect under domain-wide
            delegation. Acknowledge and reassure."""
            await ack()
            if not self.onboarding:
                return
            await client.chat_postEphemeral(
                channel=body.get("channel", {}).get("id", ""),
                user=body["user"]["id"],
                text="Google Workspace already works for you — nothing to connect.",
            )

        @self.app.action(re.compile(r"^agent7_disconnect_"))
        async def handle_disconnect(ack, body: dict, client):
            """Legacy 'Disconnect' button — no per-user grant to remove."""
            await ack()
            if not self.onboarding:
                return
            await client.chat_postEphemeral(
                channel=body.get("channel", {}).get("id", ""),
                user=body["user"]["id"],
                text="Google access is company-wide, so there's nothing to disconnect here.",
            )

        # ── App Home ──────────────────────────────────────────────

        @self.app.event("app_home_opened")
        async def handle_app_home_opened(event: dict, client):
            """Render the App Home tab when a user opens it.

            Without this handler, Bolt returns 404 → Slack shows
            "Something broke on my end" to the user.
            """
            user_id = event.get("user", "")
            try:
                blocks = await self._build_command_center_blocks(user_id)

                await client.views_publish(
                    user_id=user_id,
                    view={"type": "home", "blocks": blocks},
                )
            except Exception:
                logger.debug("Failed to render App Home for %s", user_id, exc_info=True)
                # Publish a minimal fallback so Slack doesn't show an error
                try:
                    await client.views_publish(
                        user_id=user_id,
                        view={
                            "type": "home",
                            "blocks": [{
                                "type": "section",
                                "text": {
                                    "type": "mrkdwn",
                                    "text": "👋 *Agent 7* — DM me or use `/agent7` to get started.",
                                },
                            }],
                        },
                    )
                except Exception:
                    pass

        # ── Real-time document ingestion ──────────────────────────

        @self.app.event("file_shared")
        async def handle_file_shared(event: dict, client):
            """Auto-ingest files shared in Slack channels."""
            if not self.ingestion:
                return

            file_id = event.get("file_id")
            if not file_id:
                return

            try:
                # Fetch file metadata from Slack
                file_info = await client.files_info(file=file_id)
                file_data = file_info.get("file", {})

                name = file_data.get("name", "")
                mimetype = file_data.get("mimetype", "")
                size = file_data.get("size", 0)

                # Only ingest text-based files under 5MB
                text_types = (
                    "text/", "application/json", "application/xml",
                    "application/csv", "application/pdf",
                    "application/vnd.google-apps",
                )
                if not any(mimetype.startswith(t) for t in text_types):
                    logger.debug("Skipping non-text file: %s (%s)", name, mimetype)
                    return
                if size > 5 * 1024 * 1024:
                    logger.debug("Skipping large file: %s (%d bytes)", name, size)
                    return

                # Download the file content
                content_url = file_data.get("url_private")
                if not content_url:
                    return

                import httpx
                headers = {"Authorization": f"Bearer {self.app._token}"}
                async with httpx.AsyncClient() as http:
                    resp = await http.get(content_url, headers=headers, follow_redirects=True)
                    resp.raise_for_status()

                    if mimetype == "application/pdf":
                        # PDFs are binary — extract text with pdfplumber
                        text = await asyncio.to_thread(
                            self._extract_pdf_text, resp.content
                        )
                    else:
                        text = resp.text

                if not text.strip():
                    return

                # Ingest through the pipeline
                channel_id = event.get("channel_id", "")
                user_id = event.get("user_id", "unknown")

                result = await self.ingestion.ingest_document(
                    text=text,
                    source="slack_file",
                    source_id=f"slack_file_{file_id}",
                    title=name,
                    metadata={
                        "slack_file_id": file_id,
                        "channel_id": channel_id,
                        "uploaded_by": user_id,
                        "mimetype": mimetype,
                    },
                )
                logger.info(
                    "Auto-ingested Slack file '%s': %d chunks", name, result.get("chunks", 0)
                )

            except Exception:
                logger.exception("Failed to auto-ingest file %s", file_id)

    async def _readable_text(self, event: dict) -> str:
        """The message as the model should read it: rich blocks (code,
        quotes, lists, tables) rendered, plus the content of any attached
        files/images. Never raises — a broken attachment degrades to a note."""
        from agent7.channels.slack_content import attachments_text, message_text

        try:
            text = message_text(event)
        except Exception:  # noqa: BLE001
            logger.debug("block rendering failed", exc_info=True)
            text = event.get("text", "") or ""
        files = event.get("files") or []
        if files:
            try:
                extra = await attachments_text(
                    files, self.app._token, self.openrouter_keys or []
                )
            except Exception:  # noqa: BLE001
                logger.warning("attachment reading failed", exc_info=True)
                extra = f"[{len(files)} attachment(s) could not be read]"
            if extra:
                text = f"{text}\n\n{extra}".strip()
        return text

    async def _handle_dm_message(
        self, event: dict, say, client, channel_type: str, user_id: str, text: str
    ):
        """Process a DM or group DM message.

        1:1 DMs: always respond (they're talking to us).
        Group DMs: apply relevance filter — only respond when Agent 7
        has something useful to add. Two humans chatting in a group DM
        that includes Agent 7 shouldn't get interrupted on every message.
        """
        trace_context = None
        # Check onboarding for first-time DM users
        if self.onboarding and channel_type == "im":
            onboard_blocks = await self.onboarding.check_and_prompt(user_id)
            if onboard_blocks:
                await say(
                    text="Welcome to Agent 7! Please connect your accounts.",
                    blocks=onboard_blocks,
                )

        # A running browser task may be waiting on THIS person's answer
        # (captcha/OTP/choice/confirm). Route the DM straight to it — no
        # model turn, the task resumes with the reply.
        if channel_type == "im":
            try:
                pending = await self.bus.redis.cache_get(f"browser_task:pending_q:{user_id}")
            except Exception:  # noqa: BLE001
                pending = None
            if pending:
                await self.bus.redis.cache_set(f"browser_task:{pending}:reply", text.strip(), ttl=900)
                await say(text="Got it — continuing.")
                return

        # Strip bot mention if someone does @Agent7 in a group DM
        explicitly_mentioned = (
            self.bot_user_id and f"<@{self.bot_user_id}>" in text
        )
        if explicitly_mentioned:
            text = text.replace(f"<@{self.bot_user_id}>", "").strip()

        existing_thread = event.get("thread_ts")

        if channel_type == "mpim":
            # Group DM: only respond if relevant (unless explicitly mentioned)
            if not explicitly_mentioned:
                if len(text) < _MIN_CHANNEL_MSG_LENGTH:
                    return
                if not _RELEVANCE_KEYWORDS.search(text):
                    return
                should_respond = await self._check_relevance_with_deepseek(text)
                if not should_respond:
                    return

            reply_thread = existing_thread or event["ts"]
            session_thread = reply_thread
        else:
            reply_thread = existing_thread
            session_thread = existing_thread or f"dm:{event['channel']}"

        # Fetch conversation context so Claude sees the full history
        context_text = ""
        if existing_thread and client:
            thread_ctx = await self._fetch_thread_context(
                client, event["channel"], existing_thread, event["ts"]
            )
            if thread_ctx:
                context_text = thread_ctx
        elif client:
            # Not in a thread — fetch recent DM/group DM history for context
            channel_ctx = await self._fetch_channel_context(
                client, event["channel"], event["ts"]
            )
            if channel_ctx:
                context_text = channel_ctx

        msg = UnifiedMessage(
            channel=ChannelType.SLACK,
            channel_id=event["channel"],
            user_id=user_id,
            thread_id=session_thread,
            text=text,
            context_text=context_text,
            timestamp=datetime.fromtimestamp(float(event["ts"])),
            raw_event=event,
        )

        try:
            trace_context = await self._start_request_trace(msg, source="slack.dm")
            response, reacted = await self._process_with_deferred_reaction(
                client, event["channel"], event["ts"], msg
            )
            try:
                if self._reply_suppressed(response):
                    if reacted:
                        await self._clear_working_reaction(client, event["channel"], event["ts"])
                else:
                    await self._send_final_reply(
                        say, client,
                        placeholder=None, text=response.text,
                        thread_ts=reply_thread, blocks=response.blocks,
                    )
                    if reacted:
                        await self._mark_reaction_done(client, event["channel"], event["ts"])
                await self._finish_request_trace(trace_context, response=response)
                trace_context = None
            except Exception as send_exc:
                await self._finish_request_trace(
                    trace_context, response=response, error=send_exc
                )
                trace_context = None
                raise
        except Exception as exc:
            if trace_context:
                await self._finish_request_trace(trace_context, error=exc)
            raise

    async def _handle_channel_message(
        self, event: dict, say, client, user_id: str, text: str
    ):
        """Process a channel message — only respond if relevant.

        Decision flow:
        1. Always respond in threads Agent 7 already participated in.
        2. Skip short or trivial messages.
        3. Check keyword heuristic (free, instant).
        4. If keywords match, ask Claude (Haiku) to confirm relevance.
        5. If relevant, respond in-thread.
        """
        channel_id = event["channel"]
        existing_thread = event.get("thread_ts")
        trace_context = None

        # 1. Always respond in threads we already participated in
        if existing_thread:
            participated = await self._bot_in_thread(client, channel_id, existing_thread)
            if participated:
                # Strip our mention if present
                if self.bot_user_id and f"<@{self.bot_user_id}>" in text:
                    text = text.replace(f"<@{self.bot_user_id}>", "").strip()

                # Fetch thread context for full conversation awareness
                thread_ctx = await self._fetch_thread_context(
                    client, channel_id, existing_thread, event["ts"]
                )
                context_text = thread_ctx or ""

                msg = UnifiedMessage(
                    channel=ChannelType.SLACK,
                    channel_id=channel_id,
                    user_id=user_id,
                    thread_id=existing_thread,
                    text=text,
                    context_text=context_text,
                    timestamp=datetime.fromtimestamp(float(event["ts"])),
                    raw_event=event,
                )
                trace_context = await self._start_request_trace(
                    msg, source="slack.thread_reply"
                )
                response, reacted = await self._process_with_deferred_reaction(
                    client, channel_id, event["ts"], msg
                )
                try:
                    if self._reply_suppressed(response):
                        if reacted:
                            await self._clear_working_reaction(client, channel_id, event["ts"])
                    else:
                        await self._send_final_reply(
                            say, client, placeholder=None, text=response.text,
                            thread_ts=existing_thread,
                        )
                        if reacted:
                            await self._mark_reaction_done(client, channel_id, event["ts"])
                    await self._finish_request_trace(trace_context, response=response)
                    trace_context = None
                except Exception as send_exc:
                    await self._finish_request_trace(
                        trace_context, response=response, error=send_exc
                    )
                    trace_context = None
                    raise
                return

        # 2. Skip short / trivial messages
        if len(text) < _MIN_CHANNEL_MSG_LENGTH:
            return

        # 3. Keyword heuristic (free, instant)
        if not _RELEVANCE_KEYWORDS.search(text):
            return

        # 4. Claude relevance check (Haiku — fast and cheap)
        should_respond = await self._check_relevance_with_deepseek(text)
        if not should_respond:
            return

        # 5. Respond in-thread
        reply_thread = existing_thread or event["ts"]

        if self.bot_user_id and f"<@{self.bot_user_id}>" in text:
            text = text.replace(f"<@{self.bot_user_id}>", "").strip()

        # Fetch conversation context
        if existing_thread:
            thread_ctx = await self._fetch_thread_context(
                client, channel_id, existing_thread, event["ts"]
            )
            if thread_ctx:
                context_text = thread_ctx
        else:
            # Not in a thread — fetch recent channel history for context
            channel_ctx = await self._fetch_channel_context(
                client, channel_id, event["ts"]
            )
            if channel_ctx:
                context_text = channel_ctx

        msg = UnifiedMessage(
            channel=ChannelType.SLACK,
            channel_id=channel_id,
            user_id=user_id,
            thread_id=reply_thread,
            text=text,
            timestamp=datetime.fromtimestamp(float(event["ts"])),
            raw_event=event,
        )

        try:
            trace_context = await self._start_request_trace(
                msg, source="slack.channel_relevant"
            )
            response, reacted = await self._process_with_deferred_reaction(
                client, channel_id, event["ts"], msg
            )
            try:
                if self._reply_suppressed(response):
                    if reacted:
                        await self._clear_working_reaction(client, channel_id, event["ts"])
                else:
                    await self._send_final_reply(
                        say, client, placeholder=None, text=response.text, thread_ts=reply_thread,
                    )
                    if reacted:
                        await self._mark_reaction_done(client, channel_id, event["ts"])
                await self._finish_request_trace(trace_context, response=response)
                trace_context = None
            except Exception as send_exc:
                await self._finish_request_trace(
                    trace_context, response=response, error=send_exc
                )
                trace_context = None
                raise
        except Exception as exc:
            if trace_context:
                await self._finish_request_trace(trace_context, error=exc)
                trace_context = None
            raise

        # Track that we participated in this thread
        if self.redis:
            thread_key = f"agent7:thread:{channel_id}:{reply_thread}"
            await self.redis.redis.set(thread_key, "1", ex=86400 * 7)

    async def _bot_in_thread(
        self, client, channel_id: str, thread_ts: str
    ) -> bool:
        """Check if Agent 7 has already posted in this thread."""
        # Fast path: check Redis cache
        if self.redis:
            thread_key = f"agent7:thread:{channel_id}:{thread_ts}"
            if await self.redis.redis.exists(thread_key):
                return True

        # Slow path: check Slack API
        try:
            result = await client.conversations_replies(
                channel=channel_id, ts=thread_ts, limit=50,
            )
            for msg in result.get("messages", []):
                if msg.get("user") == self.bot_user_id or msg.get("bot_id"):
                    # Cache for future checks
                    if self.redis:
                        thread_key = f"agent7:thread:{channel_id}:{thread_ts}"
                        await self.redis.redis.set(thread_key, "1", ex=86400 * 7)
                    return True
        except Exception:
            logger.debug("Could not check thread participation for %s/%s", channel_id, thread_ts)

        return False

    async def _check_relevance_with_deepseek(self, text: str) -> bool:
        """Quick DeepSeek Flash call to decide if we should respond."""
        if not self.openrouter_keys:
            # No API key for classify — fall back to keyword match only
            return True

        try:
            answer_text = await simple_completion(
                keys=self.openrouter_keys,
                model=self.fast_model,
                max_tokens=10,
                messages=[{"role": "user", "content": text[:500]}],
                system=RELEVANCE_CLASSIFY_PROMPT,
            )
            return answer_text.strip().lower().startswith("yes")
        except Exception:
            logger.debug("Relevance classify call failed, skipping message")
            return False

    @staticmethod
    def _format_ts(ts: str) -> str:
        """Convert Slack timestamp to human-readable format (e.g. 'Apr 25, 2:30 PM')."""
        try:
            dt = datetime.fromtimestamp(float(ts))
            return dt.strftime("%b %d, %I:%M %p")
        except (ValueError, TypeError, OSError):
            return ""

    @staticmethod
    async def _add_working_reaction(client, channel: str, ts: str) -> None:
        """Reacts to the user's own message to show Agent 7 has started
        processing it, alongside the text placeholder. Best-effort — a
        reaction failure must never block the actual reply."""
        try:
            await client.reactions_add(channel=channel, timestamp=ts, name=_WORKING_REACTION)
        except Exception:
            logger.debug("Failed to add working reaction", exc_info=True)

    @staticmethod
    async def _mark_reaction_done(client, channel: str, ts: str) -> None:
        """Swaps the working reaction for a checkmark once the reply has
        been sent. Best-effort, same as _add_working_reaction."""
        try:
            await client.reactions_remove(channel=channel, timestamp=ts, name=_WORKING_REACTION)
        except Exception:
            logger.debug("Failed to remove working reaction", exc_info=True)
        try:
            await client.reactions_add(channel=channel, timestamp=ts, name=_DONE_REACTION)
        except Exception:
            logger.debug("Failed to add done reaction", exc_info=True)

    @staticmethod
    def _reply_suppressed(response) -> bool:
        """True when the bus asked for SILENCE — e.g. a duplicate event
        redelivery. Distinct from empty text (which _send_final_reply
        replaces with a fallback so real replies never vanish): a
        suppressed response must post nothing at all."""
        metadata = getattr(response, "metadata", None) or {}
        return bool(metadata.get("suppress_reply"))

    @staticmethod
    async def _clear_working_reaction(client, channel: str, ts: str) -> None:
        """Remove the 👀 without adding ✅ — used when the reply was
        suppressed (nothing was actually answered here)."""
        try:
            await client.reactions_remove(channel=channel, timestamp=ts, name=_WORKING_REACTION)
        except Exception:
            logger.debug("Failed to remove working reaction", exc_info=True)

    async def _process_with_deferred_reaction(
        self, client, channel: str, ts: str, msg, *, delay: float = 0.6
    ):
        """Process `msg`, showing the 👀 'working' reaction ONLY if it takes
        longer than `delay`s. An instant reply — a greeting from the local
        pool, a cache hit — gets NO reaction and NO flicker: the answer just
        appears in a single Slack call (~300ms), instead of the old
        add-👀 → reply → remove-👀 → add-✅ dance (4 sequential API calls,
        ~1.5s) that made "hey" feel sluggish. Slow, tool-using queries still
        get the 👀→✅ indicator so the user knows it's working.
        Returns (response, reacted)."""
        reacted = False

        async def _show_after_delay() -> None:
            nonlocal reacted
            try:
                await asyncio.sleep(delay)
                await self._add_working_reaction(client, channel, ts)
                reacted = True
            except asyncio.CancelledError:
                pass

        timer = asyncio.create_task(_show_after_delay())
        try:
            response = await self.bus.process(msg)
        finally:
            timer.cancel()
            try:
                await timer
            except asyncio.CancelledError:
                pass
        return response, reacted

    @staticmethod
    async def _post_processing_placeholder(say, *, thread_ts: str | None = None) -> dict | None:
        """No-op. The processing indicator is now the reaction on the user's
        message (see _add_working_reaction), not a placeholder message. Kept
        as a stub so the call sites stay uniform; always returns None, which
        makes _send_final_reply post the real reply as a fresh message."""
        return None

    @staticmethod
    def _convert_md_tables(text: str) -> str:
        """Convert Markdown pipe tables to space-aligned code blocks.

        Slack does NOT render `| a | b |` tables — they arrive as a wall of
        raw pipes (real incident 2026-07-08: an AWS cost table). The prompt
        forbids them, but models still emit them; this catches whatever
        slips through and renders it as a monospace block Slack displays
        cleanly. Non-table text passes through untouched."""
        lines = text.split("\n")
        out: list[str] = []
        i = 0
        while i < len(lines):
            # A table = 2+ consecutive lines that start and end with "|"
            j = i
            while j < len(lines) and lines[j].strip().startswith("|") and lines[j].strip().endswith("|"):
                j += 1
            block = lines[i:j]
            if len(block) >= 2:
                rows = []
                for line in block:
                    cells = [c.strip().strip("*_`") for c in line.strip().strip("|").split("|")]
                    # drop divider rows like |---|---|
                    if all(set(c) <= {"-", ":", " "} for c in cells):
                        continue
                    rows.append(cells)
                if rows:
                    ncols = max(len(r) for r in rows)
                    rows = [r + [""] * (ncols - len(r)) for r in rows]
                    widths = [max(len(r[k]) for r in rows) for k in range(ncols)]
                    rendered = "\n".join(
                        "  ".join(r[k].ljust(widths[k]) for k in range(ncols)).rstrip()
                        for r in rows
                    )
                    out.append(f"```\n{rendered}\n```")
                i = j
                continue
            out.append(lines[i])
            i += 1
        return "\n".join(out)

    @staticmethod
    async def _send_final_reply(
        say,
        client,
        *,
        placeholder: dict | None,
        text: str,
        thread_ts: str | None = None,
        blocks: list | None = None,
    ) -> None:
        """Replaces the placeholder message with the real reply (chat.update)
        so the conversation shows one message being edited in place, not a
        "thinking" message followed by a separate answer. Falls back to
        posting a fresh message if there was no placeholder, or if updating
        it fails for any reason (e.g. it was deleted) — the reply must
        always reach the user."""
        # Slack rejects empty text with {'error': 'no_text'}, which used to
        # kill the reply silently and leave the 👀 reaction stuck. Whatever
        # produced an empty reply upstream, the user must still get SOMETHING.
        if not (text or "").strip() and not blocks:
            logger.warning("Refusing to post an empty Slack reply — substituting fallback")
            text = "I came up empty on that one — mind sending it again?"
        # Normalize model Markdown (**bold**, ## heads, [x](url)) -> Slack mrkdwn.
        from agent7.utils.slack_format import markdown_to_mrkdwn
        text = markdown_to_mrkdwn(text or "")
        if "|" in (text or ""):
            text = SlackAdapter._convert_md_tables(text)
        if placeholder:
            placeholder_ts = placeholder.get("ts")
            placeholder_channel = placeholder.get("channel")
            if placeholder_ts and placeholder_channel:
                try:
                    update_kwargs: dict = {
                        "channel": placeholder_channel,
                        "ts": placeholder_ts,
                        "text": text,
                    }
                    if blocks:
                        update_kwargs["blocks"] = blocks
                    await client.chat_update(**update_kwargs)
                    return
                except Exception:
                    logger.debug(
                        "Failed to update processing placeholder, posting fresh reply instead",
                        exc_info=True,
                    )

        say_kwargs: dict = {"text": text}
        if thread_ts:
            say_kwargs["thread_ts"] = thread_ts
        if blocks:
            say_kwargs["blocks"] = blocks
        await say(**say_kwargs)

    async def _fetch_thread_context(
        self, client, channel_id: str, thread_ts: str, current_ts: str
    ) -> str:
        """Fetch recent thread messages from Slack and format as context.

        Returns a formatted string of prior messages in the thread so Claude
        has full conversation context — not just the latest message.
        Excludes the current message (identified by current_ts).
        """
        try:
            result = await client.conversations_replies(
                channel=channel_id, ts=thread_ts, limit=20,
            )
            messages = result.get("messages", [])
            if len(messages) <= 1:
                return ""

            now = datetime.now()
            lines = []
            for msg in messages:
                # Skip the current message and bot messages
                if msg.get("ts") == current_ts:
                    continue
                if msg.get("bot_id"):
                    user_label = "Agent 7"
                else:
                    # Raw <@U...> ids are opaque to the model (Slack renders
                    # them, the LLM can't) — resolve to a name so it knows
                    # WHO is speaking without a tool hunt.
                    uid = msg.get("user", "unknown")
                    from agent7.tools.mcp_servers.internal_tools import (
                        resolve_cached_member_name,
                    )
                    name = resolve_cached_member_name(uid)
                    user_label = f"{name} (<@{uid}>)" if name else f"<@{uid}>"
                text = msg.get("text", "").strip()
                ts_label = self._format_ts(msg.get("ts", ""))
                if text:
                    prefix = f"[{ts_label}] " if ts_label else ""
                    lines.append(f"{prefix}{user_label}: {text[:500]}")

            if not lines:
                return ""

            return (
                f"[Thread context — messages before yours. Today is {now.strftime('%A, %B %d, %Y at %I:%M %p')}.]\n"
                + "\n".join(lines[-15:])  # Last 15 messages max
                + "\n[End of thread context]\n\n"
            )
        except Exception:
            logger.debug("Failed to fetch thread context for %s/%s", channel_id, thread_ts)
            return ""

    async def _fetch_channel_context(
        self, client, channel_id: str, current_ts: str
    ) -> str:
        """Fetch recent messages from a channel/group DM for conversation context.

        Unlike _fetch_thread_context (which fetches replies in a specific thread),
        this fetches top-level channel history so Agent 7 knows what's been
        discussed recently in the channel before it responds.

        Auto-joins the channel if not a member (conversations.history requires
        membership even when the bot can post to public channels).
        """
        try:
            try:
                result = await client.conversations_history(
                    channel=channel_id, limit=30, latest=current_ts,
                )
            except Exception as e:
                if "not_in_channel" in str(e):
                    logger.info("Auto-joining channel %s to read context", channel_id)
                    try:
                        await client.conversations_join(channel=channel_id)
                        result = await client.conversations_history(
                            channel=channel_id, limit=30, latest=current_ts,
                        )
                    except Exception:
                        logger.debug("Failed to join/read channel %s", channel_id)
                        return ""
                else:
                    raise

            messages = result.get("messages", [])
            if not messages:
                return ""

            now = datetime.now()
            lines = []
            for msg in reversed(messages):  # Oldest first
                if msg.get("ts") == current_ts:
                    continue
                if msg.get("subtype"):
                    continue
                if msg.get("bot_id"):
                    user_label = "Agent 7"
                else:
                    # Raw <@U...> ids are opaque to the model (Slack renders
                    # them, the LLM can't) — resolve to a name so it knows
                    # WHO is speaking without a tool hunt.
                    uid = msg.get("user", "unknown")
                    from agent7.tools.mcp_servers.internal_tools import (
                        resolve_cached_member_name,
                    )
                    name = resolve_cached_member_name(uid)
                    user_label = f"{name} (<@{uid}>)" if name else f"<@{uid}>"
                text = msg.get("text", "").strip()
                ts_label = self._format_ts(msg.get("ts", ""))
                if text:
                    prefix = f"[{ts_label}] " if ts_label else ""
                    lines.append(f"{prefix}{user_label}: {text[:500]}")

            if not lines:
                return ""

            return (
                f"[Recent messages in this conversation. Today is {now.strftime('%A, %B %d, %Y at %I:%M %p')}. Messages are timestamped — pay attention to dates.]\n"
                + "\n".join(lines[-30:])
                + "\n[End of recent context]\n\n"
            )
        except Exception:
            logger.debug("Failed to fetch channel context for %s", channel_id)
            return ""

    async def _start_request_trace(self, message: UnifiedMessage, *, source: str):
        """Start a Slack-owned request trace so delivery can be captured too."""
        if not self.trace:
            return None

        request_id = message.metadata.get("request_id") or f"slack_{uuid.uuid4().hex[:12]}"
        message.metadata["request_id"] = request_id
        trace_context = await self.trace.start_run(
            run_type="request",
            request_id=request_id,
            session_id=message.thread_id or request_id,
            user_id=message.user_id,
            channel=message.channel.value,
            thread_id=message.thread_id or "",
        )
        if trace_context:
            bind_trace_context(trace_context)
            bind_component("slack_adapter")
            await self.trace.record_event(
                run_id=trace_context.run_id,
                phase="INGEST",
                event_type="slack.inbound.received",
                payload={
                    "source": source,
                    "channel_id": message.channel_id,
                    "thread_id": message.thread_id,
                    "text_preview": message.text[:240],
                },
                sampled_detail=trace_context.sampled_detail,
            )
        return trace_context

    async def _finish_request_trace(self, trace_context, *, response=None, error: Exception | None = None):
        """Finalize a Slack-owned request trace after delivery succeeds or fails."""
        if not trace_context or not self.trace:
            return

        try:
            bind_trace_context(trace_context)
            bind_component("slack_adapter")
            if error is not None:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="DELIVER",
                    event_type="slack.outbound.failed",
                    status="failed",
                    payload={
                        "error": str(error),
                        "response_preview": (response.text[:240] if response else ""),
                    },
                    sampled_detail=True,
                    capture_raw=True,
                )
                await self.trace.fail_run(
                    run_id=trace_context.run_id,
                    run_type=trace_context.run_type,
                    sampled_detail=True,
                    error_code="slack_delivery_failed",
                    error_summary=str(error),
                    response_preview=(response.text if response else ""),
                )
                return

            if response is not None:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="DELIVER",
                    event_type="slack.outbound.sent",
                    payload={
                        "response_preview": response.text[:240],
                        "blocks": bool(response.blocks),
                    },
                    sampled_detail=trace_context.sampled_detail,
                )
                trace_status = response.metadata.get("trace_status", "success")
                if trace_status == "failed":
                    await self.trace.fail_run(
                        run_id=trace_context.run_id,
                        run_type=trace_context.run_type,
                        sampled_detail=True,
                        error_code=response.metadata.get("error_code", "request_failed"),
                        error_summary=response.metadata.get("error_summary", response.text),
                        response_preview=response.text,
                    )
                else:
                    await self.trace.finish_run(
                        run_id=trace_context.run_id,
                        run_type=trace_context.run_type,
                        sampled_detail=trace_context.sampled_detail,
                        status=trace_status,
                        response_preview=response.text,
                    )
        finally:
            clear_trace_context()

    def _get_postgres_store(self):
        handler = getattr(self.bus, "handler", None)
        return getattr(handler, "postgres", None)

    async def _build_command_center_blocks(self, user_id: str) -> list[dict]:
        """A minimal, focused App Home: one glance line, one 'Needs you'
        list (only if there's something), and a quiet footer. No banners,
        no intro paragraph, no goal-reasoning noise."""
        blocks: list[dict] = [
            {"type": "header", "text": {"type": "plain_text", "text": "Agent 7"}},
        ]

        footer = {
            "type": "context",
            "elements": [{
                "type": "mrkdwn",
                "text": "DM me anything, or try `/agent7 today` · `/agent7 changed`",
            }],
        }

        postgres = self._get_postgres_store()
        if not postgres:
            blocks.append(footer)
            return blocks

        raw_open = await postgres.get_open_action_items(user_id)
        open_items = [
            item for item in (raw_open or [])
            if item.get("confidence", 0) >= 0.6
            and len(str(item.get("description", "") or "").strip()) > 20
        ]
        waiting_on = [
            comm for comm in await postgres.get_overdue_communications()
            if comm.get("user_id") == user_id
        ][:2]

        # One at-a-glance line — only the parts that are non-zero.
        glance = []
        if open_items:
            glance.append(f"*{len(open_items)}* open")
        if waiting_on:
            glance.append(f"*{len(waiting_on)}* waiting on replies")
        blocks.append({
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": "  ·  ".join(glance) if glance
                else "You're all clear. Nothing needs you right now.",
            },
        })

        # A single actionable list, combining open work + replies owed.
        needs: list[str] = []
        for item in open_items[:3]:
            desc = str(item.get("description", "")).strip()
            if desc:
                needs.append(f"• {desc[:90]}")
        for comm in waiting_on:
            sender = comm.get("sender", "Someone")
            subj = str(comm.get("subject") or comm.get("snippet") or "").strip()[:70]
            needs.append(f"• Reply owed to *{sender}*{f': {subj}' if subj else ''}")
        if needs:
            blocks.append({"type": "divider"})
            blocks.append({
                "type": "section",
                "text": {"type": "mrkdwn", "text": "*Needs you*\n" + "\n".join(needs)},
            })

        blocks.append(footer)
        return blocks

    async def _build_recent_change_lines(self, user_id: str) -> list[str]:
        postgres = self._get_postgres_store()
        if not postgres:
            return []

        def _is_real(item: dict) -> bool:
            return (
                item.get("confidence", 0) >= 0.6
                and len(str(item.get("description", "") or "").strip()) > 20
            )

        created = [i for i in await postgres.get_recent_action_items(hours=72, limit=20, user_id=user_id) if _is_real(i)]
        completed = [i for i in await postgres.get_recent_completed_action_items(user_id, hours=72, limit=20) if _is_real(i)]
        decisions = await postgres.get_recent_decisions(days=7)

        lines: list[str] = []
        if created:
            lines.append(
                "New work: "
                + ", ".join(
                    str(item.get("description", "")).strip()[:70]
                    for item in created[:2]
                    if item.get("description")
                )
            )
        if completed:
            lines.append(
                "Finished: "
                + ", ".join(
                    str(item.get("description", "")).strip()[:70]
                    for item in completed[:2]
                    if item.get("description")
                )
            )
        if decisions:
            lines.append(
                "Decisions: "
                + ", ".join(
                    str(decision.get("summary", "")).strip()[:80]
                    for decision in decisions[:2]
                    if decision.get("summary")
                )
            )
        return [line for line in lines if line.strip()][:3]

    async def _build_recent_changes_text(self, user_id: str) -> str:
        lines = await self._build_recent_change_lines(user_id)
        if not lines:
            return "I don't see much recent movement yet. Once work starts flowing through Agent 7, I’ll summarize it here."

        return "Here’s the short version of what changed:\n" + "\n".join(
            f"- {line}" for line in lines
        )

    async def _handle_debug_command(self, command: dict, client) -> None:
        """Handle /agent7-debug in plain language for any Slack user."""
        user_id = command["user_id"]
        channel_id = command["channel_id"]
        parsed = self._parse_debug_command(command.get("text") or "")

        if not self.debug_query:
            debug_commands_total.labels(command="unavailable", status="failed").inc()
            await client.chat_postEphemeral(
                channel=channel_id,
                user=user_id,
                text="The log viewer is not set up yet, so I can't pull a trace right now.",
            )
            return

        if parsed["command"] == "help":
            debug_commands_total.labels(command="help", status="success").inc()
            await client.chat_postEphemeral(
                channel=channel_id,
                user=user_id,
                text=(
                    "You can ask me for logs in plain English.\n"
                    "Try:\n"
                    "• `/agent7-debug recent failures`\n"
                    "• `/agent7-debug request <request_id>`\n"
                    "• `/agent7-debug request <request_id> raw`\n"
                    "• `/agent7-debug session <session_id>`\n"
                    "• `/agent7-debug job <job_id_or_job_name>`"
                ),
            )
            return

        command_name = parsed["command"]
        try:
            if command_name == "recent_failures":
                rows = await self.debug_query.get_recent_failures(limit=5)
                text = self._format_recent_failures(rows)
                debug_commands_total.labels(command=command_name, status="success").inc()
                await client.chat_postEphemeral(channel=channel_id, user=user_id, text=text)
                return

            if command_name == "request":
                trace = await self.debug_query.get_request_trace(
                    parsed["target"],
                    include_raw=parsed.get("include_raw", False),
                )
                if not trace:
                    debug_commands_total.labels(command=command_name, status="not_found").inc()
                    await client.chat_postEphemeral(
                        channel=channel_id,
                        user=user_id,
                        text=f"I couldn't find a request with ID `{parsed['target']}`.",
                    )
                    return

                debug_commands_total.labels(command=command_name, status="success").inc()
                await client.chat_postEphemeral(
                    channel=channel_id,
                    user=user_id,
                    text=self._format_run_trace(trace),
                )
                if parsed.get("include_raw"):
                    await client.chat_postEphemeral(
                        channel=channel_id,
                        user=user_id,
                        text=self._format_raw_trace(trace),
                    )
                return

            if command_name == "session":
                rows = await self.debug_query.get_session_runs(parsed["target"], limit=10)
                debug_commands_total.labels(command=command_name, status="success").inc()
                await client.chat_postEphemeral(
                    channel=channel_id,
                    user=user_id,
                    text=self._format_session_runs(parsed["target"], rows),
                )
                return

            if command_name == "job":
                rows = await self.debug_query.get_job_trace(job_id=parsed["target"], limit=5)
                if not rows:
                    rows = await self.debug_query.get_job_trace(
                        job_name=parsed["target"],
                        limit=5,
                    )
                debug_commands_total.labels(command=command_name, status="success").inc()
                await client.chat_postEphemeral(
                    channel=channel_id,
                    user=user_id,
                    text=self._format_job_runs(parsed["target"], rows),
                )
                return
        except Exception:
            debug_commands_total.labels(command=command_name, status="failed").inc()
            logger.exception("Error handling /agent7-debug")
            await client.chat_postEphemeral(
                channel=channel_id,
                user=user_id,
                text="I hit a snag while pulling that log trail. Please try again in a moment.",
            )

    @staticmethod
    def _parse_debug_command(text: str) -> dict:
        """Parse a plain-language /agent7-debug query."""
        normalized = (text or "").strip()
        if not normalized:
            return {"command": "help"}

        lowered = normalized.lower()
        if lowered == "recent failures":
            return {"command": "recent_failures"}

        request_match = re.match(r"^request\s+(\S+)(?:\s+(raw))?$", normalized, re.IGNORECASE)
        if request_match:
            return {
                "command": "request",
                "target": request_match.group(1),
                "include_raw": bool(request_match.group(2)),
            }

        session_match = re.match(r"^session\s+(\S+)$", normalized, re.IGNORECASE)
        if session_match:
            return {"command": "session", "target": session_match.group(1)}

        job_match = re.match(r"^job\s+(\S+)$", normalized, re.IGNORECASE)
        if job_match:
            return {"command": "job", "target": job_match.group(1)}

        return {"command": "help"}

    def _format_recent_failures(self, runs: list[dict]) -> str:
        if not runs:
            return "I didn't find any recent failures. That usually means the latest requests and jobs finished cleanly."

        lines = ["Here are the most recent things that went wrong:"]
        for run in runs[:5]:
            label = run.get("job_name") or run.get("request_id") or run.get("run_id")
            run_type = "background job" if run.get("run_type") == "job" else "request"
            error = run.get("error_summary") or "No error summary was saved."
            lines.append(
                f"- {label}: a {run_type} failed with `{error[:180]}`."
            )
        return "\n".join(lines)

    def _format_session_runs(self, session_id: str, runs: list[dict]) -> str:
        if not runs:
            return f"I couldn't find any saved runs for session `{session_id}`."

        lines = [f"Here are the latest runs I found for session `{session_id}`:"]
        for run in runs[:10]:
            status = run.get("status", "unknown")
            duration = run.get("duration_ms")
            duration_text = f" in {duration} ms" if duration else ""
            label = run.get("request_id") or run.get("run_id")
            lines.append(f"- {label}: finished with status `{status}`{duration_text}.")
        return "\n".join(lines)

    def _format_job_runs(self, job_ref: str, runs: list[dict]) -> str:
        if not runs:
            return f"I couldn't find any job runs matching `{job_ref}`."

        lines = [f"Here is what I found for job `{job_ref}`:"]
        for run in runs[:5]:
            status = run.get("status", "unknown")
            duration = run.get("duration_ms")
            error = run.get("error_summary")
            detail = f" It took {duration} ms." if duration else ""
            if error:
                detail += f" Main problem: {error[:180]}."
            lines.append(
                f"- Run `{run.get('job_id') or run.get('run_id')}` finished with status `{status}`.{detail}"
            )
        return "\n".join(lines)

    def _format_run_trace(self, trace: dict) -> str:
        run = trace["run"]
        events = trace.get("events", [])
        tools = trace.get("tools", [])
        approvals = trace.get("approvals", [])
        status = run.get("status", "unknown")
        duration = run.get("duration_ms")
        duration_text = f" in {duration} ms" if duration else ""

        lines = [
            f"Here’s the plain-English story for `{run.get('request_id') or run.get('run_id')}`.",
            f"It finished with status `{status}`{duration_text}.",
        ]

        if run.get("error_summary"):
            lines.append(f"Main problem: {run['error_summary']}")
        elif run.get("response_preview"):
            lines.append(f"Final reply preview: {run['response_preview'][:220]}")

        if events:
            lines.append("What happened step by step:")
            for event in events[:10]:
                lines.append(f"- {self._describe_event(event)}")

        if tools:
            lines.append("Tools involved:")
            for tool in tools[:5]:
                tool_status = tool.get("status", "unknown")
                latency = tool.get("latency_ms")
                latency_text = f" in {latency} ms" if latency else ""
                lines.append(
                    f"- `{tool.get('tool_name')}` via {tool.get('provider', 'unknown')} finished with `{tool_status}`{latency_text}."
                )

        if approvals:
            lines.append("Approval trail:")
            for approval in approvals[:5]:
                resolver = approval.get("resolver_user_id") or "no one"
                lines.append(
                    f"- `{approval.get('tool_name')}` was `{approval.get('status')}` by {resolver}."
                )

        return "\n".join(lines)

    def _format_raw_trace(self, trace: dict) -> str:
        snippets: list[str] = []

        for event in trace.get("events", []):
            raw_payload = event.get("payload_raw_json")
            if raw_payload:
                snippets.append(
                    f"Event `{event.get('event_type')}` raw snippet: {json.dumps(raw_payload, default=str)[:700]}"
                )

        for tool in trace.get("tools", []):
            if tool.get("input_raw_json"):
                snippets.append(
                    f"Tool `{tool.get('tool_name')}` input snippet: {json.dumps(tool.get('input_raw_json'), default=str)[:700]}"
                )
            if tool.get("output_raw_json"):
                snippets.append(
                    f"Tool `{tool.get('tool_name')}` output snippet: {json.dumps(tool.get('output_raw_json'), default=str)[:700]}"
                )

        if not snippets:
            return "I don't have any saved raw snippets for that trace. Either the run succeeded cleanly or raw capture was not needed."

        return "Here are the redacted raw snippets I kept:\n" + "\n".join(
            f"- {snippet}" for snippet in snippets[:6]
        )

    @staticmethod
    def _describe_event(event: dict) -> str:
        event_type = event.get("event_type", "")
        payload = event.get("payload_summary_json") or {}

        if event_type == "request.received":
            return f"I received the request: {payload.get('text_preview', 'no preview saved')}."
        if event_type == "slack.inbound.received":
            return f"The message came in through Slack from {payload.get('source', 'an unknown source')}."
        if event_type == "dedupe.duplicate":
            return "I skipped it because it looked like a duplicate."
        if event_type == "rate_limit.blocked":
            return "I paused because messages were arriving too fast."
        if event_type == "strategy.completed":
            strategy = payload.get("strategy", "a retrieval strategy")
            if event.get("status") == "failed":
                return f"My {strategy} lookup failed: {payload.get('error', 'unknown reason')}."
            return f"My {strategy} lookup found {payload.get('hits', 0)} useful memory items."
        if event_type == "retrieval.completed":
            return f"Overall, I gathered {payload.get('hits', 0)} pieces of context."
        if event_type == "model.call.started":
            return f"I started the model call with {payload.get('tool_count', 0)} tools available."
        if event_type == "model.call.completed":
            return f"The model responded in {payload.get('duration_ms', 0)} ms."
        if event_type == "tool.policy.decision":
            return f"Before using `{payload.get('tool_name', 'a tool')}`, I checked policy and got `{payload.get('decision', 'unknown')}`."
        if event_type == "approval.requested":
            return f"I needed approval before using `{payload.get('tool_name', 'a tool')}`."
        if event_type == "approval.resolved":
            approved = "approved" if payload.get("approved") else "denied"
            return f"The approval request was {approved}."
        if event_type == "approval.timed_out":
            return "I asked for approval, but nobody answered in time."
        if event_type == "phase.completed":
            phase = event.get("phase", "UNKNOWN")
            if phase == "ASSEMBLE":
                return f"I prepared the reply using {payload.get('attention_slots', 0)} memory snippets and {payload.get('tool_count', 0)} tools."
            if phase == "UPDATE":
                return (
                    f"I updated working memory, found {payload.get('action_items_detected', 0)} action items, "
                    f"and cross-session memory write happened: {payload.get('persisted_cross_session_context', False)}."
                )
            if phase == "PROACTIVE":
                return f"I generated {payload.get('suggestions_generated', 0)} proactive suggestions."
            return f"I finished the {phase.lower()} step."
        if event_type == "handler.completed":
            return "I finished the main request handler and prepared the reply."
        if event_type == "slack.outbound.sent":
            return "I sent the reply back to Slack successfully."
        if event_type == "slack.outbound.failed":
            return f"I prepared the reply, but Slack delivery failed: {payload.get('error', 'unknown reason')}."
        if event_type == "job.completed":
            return "The background job finished successfully."
        if event_type == "job.failed":
            return f"The background job failed: {payload.get('error', 'unknown reason')}."

        return f"{event_type or 'An event'} finished with status `{event.get('status', 'ok')}`."

    @staticmethod
    def _extract_pdf_text(pdf_bytes: bytes) -> str:
        """Extract text from PDF binary content using pdfplumber."""
        import io

        try:
            import pdfplumber
        except ImportError:
            logger.warning("pdfplumber not installed — cannot extract PDF text")
            return ""

        text_parts = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        return "\n\n".join(text_parts)

    async def start(self):
        """Start the Slack Socket Mode handler."""
        logger.info("Starting Slack adapter (Socket Mode)")
        await self.handler.start_async()

    async def stop(self):
        """Stop the Slack adapter."""
        await self.handler.close_async()
