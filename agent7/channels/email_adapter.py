"""Inbound email channel — lets people loop Agent 7 into an email thread.

When someone emails (or CCs) Agent 7's own mailbox (agent7@…), the triage job
hands the message here. This adapter normalizes it into a UnifiedMessage and
runs it through the SAME MessageBus -> handler pipeline as Slack, so email
triage reuses everything: memory, the native Google tools, approval policies,
and the Chief-of-Staff voice. Agent 7's reply goes back out on the thread via
the native Gmail client.

Identity: the sender's email is resolved to their Slack user id when known
(so their email and Slack activity share one memory/identity); otherwise the
email address itself is used as the user id.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

from agent7.channels.models import AgentResponse, UnifiedMessage
from agent7.models.sensory import ChannelType

if TYPE_CHECKING:
    from agent7.channels.message_bus import MessageBus
    from agent7.stores.postgres_store import PostgresStore
    from agent7.tools.google_workspace import GoogleWorkspaceClient

logger = logging.getLogger(__name__)

_ADDR_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def parse_address(value: str) -> str:
    """Extract the bare email address from a 'Name <a@b.com>' header."""
    match = _ADDR_RE.search(value or "")
    return match.group(0).lower() if match else ""


# First-line recipient directive the model can emit to target its reply at
# specific people instead of the whole thread (see the handler's email
# guidance). Stripped from the body before sending.
_RECIPIENT_DIRECTIVE_RE = re.compile(r"^\s*\[To:\s*([^\]]+)\]\s*\n?", re.IGNORECASE)

_BOLD_RE = re.compile(r"\*([^*\n]+)\*")
_ITALIC_RE = re.compile(r"(?<![\w])_([^_\n]+)_(?![\w])")
_SLACK_LINK_RE = re.compile(r"<(https?://[^|>]+)\|([^>]+)>")
_BARE_LINK_RE = re.compile(r"<(https?://[^>]+)>")
# Same link shapes but on HTML-escaped text (< and > become &lt; and &gt;)
_SLACK_LINK_ESC_RE = re.compile(r"&lt;(https?://[^|&]+)\|([^&]+)&gt;")
_BARE_LINK_ESC_RE = re.compile(r"&lt;(https?://[^&]+)&gt;")


def parse_recipient_directive(text: str) -> tuple[list[str], str]:
    """Extract a leading ``[To: a@x.com, b@y.com]`` directive if present.

    Returns (recipients, text_without_directive). Empty recipients means no
    directive — the caller should default to reply-all."""
    match = _RECIPIENT_DIRECTIVE_RE.match(text or "")
    if not match:
        return [], text
    recipients = _ADDR_RE.findall(match.group(1))
    return [r.lower() for r in recipients], text[match.end():]


def mrkdwn_to_plain(text: str) -> str:
    """Strip Slack mrkdwn to clean plain text for the text/plain email part.

    The model is instructed to write email-plain already (see the handler's
    email-channel guidance) — this is the safety net for any mrkdwn habits
    that leak through."""
    out = _SLACK_LINK_RE.sub(r"\2 (\1)", text)
    out = _BARE_LINK_RE.sub(r"\1", out)
    out = _BOLD_RE.sub(r"\1", out)
    out = _ITALIC_RE.sub(r"\1", out)
    return out


def mrkdwn_to_html(text: str) -> str:
    """Render the response as simple, clean HTML for the text/html part.

    Handles the mrkdwn the model may emit (*bold*, _italic_, <url|text>) and
    turns dash/bullet lines into a list. Deliberately minimal — an email
    should look like an email, not a web page."""
    import html as _html

    escaped = _html.escape(text)
    escaped = _SLACK_LINK_ESC_RE.sub(r'<a href="\1">\2</a>', escaped)
    escaped = _BARE_LINK_ESC_RE.sub(r'<a href="\1">\1</a>', escaped)
    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    escaped = _ITALIC_RE.sub(r"<em>\1</em>", escaped)

    blocks: list[str] = []
    list_items: list[str] = []
    for line in escaped.splitlines():
        stripped = line.strip()
        if stripped.startswith(("- ", "• ", "* ")):
            list_items.append(f"<li>{stripped[2:].strip()}</li>")
            continue
        if list_items:
            blocks.append("<ul>" + "".join(list_items) + "</ul>")
            list_items = []
        if stripped:
            blocks.append(f"<p>{stripped}</p>")
    if list_items:
        blocks.append("<ul>" + "".join(list_items) + "</ul>")

    body = "\n".join(blocks)
    return (
        '<div style="font-family: -apple-system, Segoe UI, Helvetica, Arial, '
        'sans-serif; font-size: 14px; color: #1d1c1d; line-height: 1.45;">'
        f"{body}</div>"
    )


class EmailAdapter:
    def __init__(
        self,
        google_client: GoogleWorkspaceClient,
        message_bus: MessageBus,
        postgres: PostgresStore,
        agent_email: str,
    ):
        self.google = google_client
        self.bus = message_bus
        self.postgres = postgres
        self.agent_email = agent_email

    async def handle_email(self, msg: dict[str, Any]) -> AgentResponse | None:
        """Triage one inbound email thread and reply on it.

        `msg` is a full message dict from GoogleWorkspaceClient.gmail_fetch_message
        (keys: id, threadId, from, to, subject, date, snippet, body).
        """
        sender = parse_address(msg.get("from", ""))
        if sender and sender == self.agent_email.lower():
            # Our own outbound message echoed back — never triage that.
            return None

        user_id = await self._resolve_user_id(sender)
        thread_id = msg.get("threadId", "") or msg.get("id", "")
        subject = msg.get("subject", "")

        unified = UnifiedMessage(
            channel=ChannelType.EMAIL,
            channel_id=thread_id,
            user_id=user_id,
            thread_id=thread_id,
            text=self._compose_text(sender, subject, msg.get("body", "") or msg.get("snippet", "")),
            raw_event=msg,
            metadata={
                "email_from": sender,
                "email_subject": subject,
                "gmail_message_id": msg.get("id", ""),
                "gmail_thread_id": thread_id,
            },
        )

        try:
            response = await self.bus.process(unified)
        except Exception:
            logger.exception("Email triage failed for thread %s", thread_id)
            return None

        await self._reply(thread_id, subject, sender, response)
        return response

    async def _resolve_user_id(self, sender: str) -> str:
        if not sender:
            return "email:unknown"
        try:
            slack_id = await self.postgres.find_identity_by_email(sender)
        except Exception:
            slack_id = None
        return slack_id or f"email:{sender}"

    @staticmethod
    def _compose_text(sender: str, subject: str, body: str) -> str:
        return (
            f"You've been looped into an email thread.\n"
            f"From: {sender}\nSubject: {subject}\n\n{body.strip()}"
        )

    async def _reply(
        self, thread_id: str, subject: str, sender: str, response: AgentResponse | None,
    ) -> None:
        if not response or not response.text or not sender or not thread_id:
            return
        # The model can target specific recipients with a leading
        # [To: ...] directive (e.g. asking one person to confirm a slot);
        # without one, reply-all keeps every thread participant in the loop.
        recipients, body_text = parse_recipient_directive(response.text)
        if not body_text.strip():
            return
        plain = mrkdwn_to_plain(body_text)
        html = mrkdwn_to_html(body_text)
        try:
            # Threading headers (In-Reply-To/References/Subject) are handled
            # inside gmail_reply_thread so the reply lands IN the thread for
            # recipients, not as a fresh email.
            if recipients:
                await self.google.gmail_reply_thread(
                    self.agent_email, thread_id, plain,
                    to=", ".join(recipients), reply_all=False, html_body=html,
                )
            else:
                await self.google.gmail_reply_thread(
                    self.agent_email, thread_id, plain,
                    reply_all=True, html_body=html,
                )
        except Exception:
            logger.exception("Failed to send email reply on thread %s", thread_id)
