"""Unit tests for inbound email triage — the adapter (normalize + route +
reply) and the polling job (fetch unread, dedupe, mark read)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.channels.email_adapter import EmailAdapter, parse_address
from agent7.channels.models import AgentResponse
from agent7.consolidation.jobs.email_triage import EmailTriageJob
from agent7.models.sensory import ChannelType

AGENT_EMAIL = "agent7@corp.com"


def _adapter(find_identity=None):
    google = MagicMock()
    google.gmail_reply_thread = AsyncMock(return_value={"status": "replied"})
    bus = MagicMock()
    bus.process = AsyncMock(return_value=AgentResponse(text="On it. I'll set up the meeting."))
    postgres = AsyncMock()
    postgres.find_identity_by_email = AsyncMock(return_value=find_identity)
    return EmailAdapter(google, bus, postgres, AGENT_EMAIL), google, bus, postgres


class TestEmailFormatting:
    def test_plain_strips_mrkdwn(self):
        from agent7.channels.email_adapter import mrkdwn_to_plain

        text = "*Alex tomorrow:*\n- *11:00* — Sync\nSee <https://x.com|the doc>."
        plain = mrkdwn_to_plain(text)
        assert "*" not in plain
        assert "the doc (https://x.com)" in plain

    def test_html_renders_bold_lists_links(self):
        from agent7.channels.email_adapter import mrkdwn_to_html

        text = "*Tomorrow:*\n- 11:00 Sync\n- 3:00 Design\nRate: <https://xe.com|xe.com>"
        html = mrkdwn_to_html(text)
        assert "<strong>Tomorrow:</strong>" in html
        assert html.count("<li>") == 2
        assert '<a href="https://xe.com">xe.com</a>' in html

    def test_html_escapes_injection(self):
        from agent7.channels.email_adapter import mrkdwn_to_html

        html = mrkdwn_to_html("<script>alert(1)</script>")
        assert "<script>" not in html
        assert "&lt;script&gt;" in html


class TestRecipientDirective:
    def test_directive_parsed_and_stripped(self):
        from agent7.channels.email_adapter import parse_recipient_directive

        to, body = parse_recipient_directive(
            "[To: dev@corp.com]\nDoes 2 PM work for you?"
        )
        assert to == ["dev@corp.com"]
        assert body == "Does 2 PM work for you?"

    def test_multiple_recipients(self):
        from agent7.channels.email_adapter import parse_recipient_directive

        to, _ = parse_recipient_directive("[To: a@x.com, b@y.com]\nhi")
        assert to == ["a@x.com", "b@y.com"]

    def test_no_directive_means_reply_all(self):
        from agent7.channels.email_adapter import parse_recipient_directive

        to, body = parse_recipient_directive("Just a normal reply.")
        assert to == []
        assert body == "Just a normal reply."

    @pytest.mark.asyncio
    async def test_targeted_reply_goes_to_directive_recipients_only(self):
        adapter, google, bus, _ = _adapter(find_identity="U777")
        bus.process = AsyncMock(return_value=AgentResponse(
            text="[To: dev@corp.com]\nDoes 2 PM work for you?"
        ))
        await adapter.handle_email({
            "id": "m9", "threadId": "t9", "from": "boss@corp.com",
            "subject": "Sync", "body": "coordinate please",
        })
        kwargs = google.gmail_reply_thread.call_args.kwargs
        assert kwargs["to"] == "dev@corp.com"
        assert kwargs["reply_all"] is False
        # directive stripped from what got sent
        assert "[To:" not in google.gmail_reply_thread.call_args.args[2]


class TestParseAddress:
    def test_extracts_from_display_name_header(self):
        assert parse_address("Jake Jones <jake@corp.com>") == "jake@corp.com"

    def test_bare_address(self):
        assert parse_address("alice@corp.com") == "alice@corp.com"

    def test_empty(self):
        assert parse_address("") == ""


class TestEmailAdapter:
    @pytest.mark.asyncio
    async def test_routes_as_email_channel_and_replies_in_thread(self):
        adapter, google, bus, _ = _adapter(find_identity="U777")
        msg = {
            "id": "m1", "threadId": "t1", "from": "Jake <jake@corp.com>",
            "subject": "Sync on Friday?", "body": "Can you find a time with Alice?",
        }

        response = await adapter.handle_email(msg)

        # Routed through the bus as an EMAIL-channel UnifiedMessage, identity
        # resolved to the sender's Slack id.
        unified = bus.process.call_args.args[0]
        assert unified.channel == ChannelType.EMAIL
        assert unified.user_id == "U777"
        assert unified.thread_id == "t1"
        assert "Sync on Friday?" in unified.text

        # Replied on the same thread, as the agent mailbox, reply-all with
        # an HTML alternative part.
        google.gmail_reply_thread.assert_awaited_once()
        args, kwargs = google.gmail_reply_thread.call_args
        assert args[0] == AGENT_EMAIL
        assert args[1] == "t1"
        assert kwargs["reply_all"] is True
        assert kwargs["html_body"]
        assert response.text.startswith("On it")

    @pytest.mark.asyncio
    async def test_unknown_sender_falls_back_to_email_user_id(self):
        adapter, _, bus, _ = _adapter(find_identity=None)
        await adapter.handle_email({"id": "m2", "threadId": "t2", "from": "x@ext.com", "subject": "hi", "body": "?"})
        assert bus.process.call_args.args[0].user_id == "email:x@ext.com"

    @pytest.mark.asyncio
    async def test_ignores_our_own_echoed_message(self):
        adapter, _, bus, _ = _adapter()
        result = await adapter.handle_email({"id": "m3", "from": f"Agent 7 <{AGENT_EMAIL}>", "subject": "x", "body": "y"})
        assert result is None
        bus.process.assert_not_called()


class TestEmailTriageJob:
    def _job(self, unread, seen=False):
        google = MagicMock()
        google.is_available = True
        google.gmail_fetch_emails = AsyncMock(return_value={"messages": unread})
        google.gmail_fetch_message = AsyncMock(side_effect=lambda email, mid: {"id": mid, "threadId": mid, "from": "a@corp.com", "subject": "s", "body": "b"})
        google.gmail_modify_labels = AsyncMock()
        adapter = MagicMock()
        adapter.handle_email = AsyncMock()
        redis = MagicMock()
        redis.redis = MagicMock()
        redis.redis.exists = AsyncMock(return_value=1 if seen else 0)
        redis.redis.set = AsyncMock()
        job = EmailTriageJob(google, adapter, redis, AGENT_EMAIL)
        return job, google, adapter, redis

    @pytest.mark.asyncio
    async def test_triages_unread_and_marks_read(self):
        job, google, adapter, redis = self._job([{"id": "m1"}, {"id": "m2"}])
        await job.run()
        assert adapter.handle_email.await_count == 2
        assert google.gmail_modify_labels.await_count == 2
        # Each marked read with UNREAD removed.
        assert google.gmail_modify_labels.call_args.kwargs["remove_labels"] == ["UNREAD"]

    @pytest.mark.asyncio
    async def test_skips_already_seen(self):
        job, _, adapter, _ = self._job([{"id": "m1"}], seen=True)
        await job.run()
        adapter.handle_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_noop_without_agent_email(self):
        job, google, adapter, _ = self._job([{"id": "m1"}])
        job.agent_email = ""
        await job.run()
        google.gmail_fetch_emails.assert_not_called()
        adapter.handle_email.assert_not_called()
