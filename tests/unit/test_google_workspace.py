"""Unit tests for the native Google Workspace client + tool registration.

Mocks googleapiclient so nothing hits the network. The key behaviors locked
down here: per-employee impersonation via domain-wide delegation
(.with_subject), the registration seam (each spec -> a user_id-aware custom
tool), Slack-id -> Google-email resolution, and directory tools acting as the
admin rather than the caller.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.tools.google_workspace import (
    GOOGLE_WORKSPACE_TOOL_NAMES,
    GoogleWorkspaceClient,
    _make_handler,
    register_google_workspace_tools,
)

SA_INFO = {"type": "service_account", "client_email": "sa@x.iam.gserviceaccount.com"}


def _patched_client(admin_email: str = "admin@corp.com"):
    """A client whose credential/service construction is fully mocked."""
    creds = MagicMock()
    creds.with_subject.return_value = creds
    client = GoogleWorkspaceClient(SA_INFO, admin_email=admin_email)
    return client, creds


class TestImpersonation:
    @pytest.mark.asyncio
    async def test_service_impersonates_the_target_employee(self):
        client, creds = _patched_client()
        with patch("agent7.tools.google_workspace.Credentials") as Creds, \
             patch("agent7.tools.google_workspace.build") as build:
            Creds.from_service_account_info.return_value = creds
            client._service("gmail", "v1", "alice@corp.com")

        Creds.from_service_account_info.assert_called_once()
        creds.with_subject.assert_called_once_with("alice@corp.com")
        build.assert_called_once()

    @pytest.mark.asyncio
    async def test_service_built_fresh_each_call_for_thread_safety(self):
        client, creds = _patched_client()
        with patch("agent7.tools.google_workspace.Credentials") as Creds, \
             patch("agent7.tools.google_workspace.build") as build:
            Creds.from_service_account_info.return_value = creds
            client._service("gmail", "v1", "alice@corp.com")
            client._service("gmail", "v1", "alice@corp.com")
        # Fresh service per call (no shared, non-thread-safe connection).
        assert build.call_count == 2
        # static discovery avoids a network round-trip
        assert build.call_args.kwargs.get("static_discovery") is True

    def test_unavailable_without_service_account(self):
        assert GoogleWorkspaceClient({}).is_available is False
        assert GoogleWorkspaceClient(SA_INFO).is_available is True


class TestRegistration:
    def test_registers_every_native_tool(self):
        registry = MagicMock()
        gw = MagicMock()
        registered = register_google_workspace_tools(registry, gw, AsyncMock())
        assert registered == GOOGLE_WORKSPACE_TOOL_NAMES
        assert registry.register_custom_tool.call_count == len(GOOGLE_WORKSPACE_TOOL_NAMES)


class TestHandlers:
    @pytest.mark.asyncio
    async def test_user_scoped_handler_resolves_email_and_impersonates(self):
        gw = MagicMock()
        gw.gmail_fetch_emails = AsyncMock(return_value={"messages": []})
        postgres = AsyncMock()
        postgres.get_user_identity = AsyncMock(return_value={"email": "bob@corp.com"})

        spec = next(s for s in _all_specs() if s.name == "gmail_fetch_emails")
        handler = _make_handler(gw, postgres, spec)
        result = await handler(user_id="U1", query="is:unread")

        postgres.get_user_identity.assert_awaited_once_with("U1")
        gw.gmail_fetch_emails.assert_awaited_once_with("bob@corp.com", query="is:unread")
        assert "messages" in result

    @pytest.mark.asyncio
    async def test_directory_handler_acts_as_admin_not_caller(self):
        gw = MagicMock()
        gw.admin_email = "admin@corp.com"
        gw.directory_list_users = AsyncMock(return_value={"users": [], "count": 0})
        postgres = AsyncMock()

        spec = next(s for s in _all_specs() if s.name == "directory_list_users")
        handler = _make_handler(gw, postgres, spec)
        await handler(user_id="U1", query="engineering")

        # Directory acts as the admin; the caller's identity is never resolved.
        postgres.get_user_identity.assert_not_called()
        gw.directory_list_users.assert_awaited_once_with("admin@corp.com", query="engineering")

    @pytest.mark.asyncio
    async def test_handler_returns_error_string_when_no_email_on_file(self):
        gw = MagicMock()
        gw.gmail_fetch_emails = AsyncMock()
        postgres = AsyncMock()
        postgres.get_user_identity = AsyncMock(return_value=None)

        spec = next(s for s in _all_specs() if s.name == "gmail_fetch_emails")
        handler = _make_handler(gw, postgres, spec)
        result = await handler(user_id="U1", query="x")

        assert "Error" in result
        gw.gmail_fetch_emails.assert_not_called()

    @pytest.mark.asyncio
    async def test_email_prefixed_user_id_acts_as_that_address(self):
        """Email-channel senders not in Slack arrive as 'email:<addr>' — the
        address itself is the Google identity, no Postgres lookup needed."""
        gw = MagicMock()
        gw.gmail_fetch_emails = AsyncMock(return_value={"messages": []})
        postgres = AsyncMock()

        spec = next(s for s in _all_specs() if s.name == "gmail_fetch_emails")
        handler = _make_handler(gw, postgres, spec)
        await handler(user_id="email:jane@corp.com", query="x")

        postgres.get_user_identity.assert_not_called()
        gw.gmail_fetch_emails.assert_awaited_once_with("jane@corp.com", query="x")

    @pytest.mark.asyncio
    async def test_calendar_targeting_another_person_impersonates_owner(self):
        """calendar_find_events with calendar_id=<someone else's email> acts
        as that person (org-wide COS access), querying their primary calendar."""
        gw = MagicMock()
        gw.calendar_find_events = AsyncMock(return_value={"events": [], "count": 0})
        postgres = AsyncMock()
        postgres.get_user_identity = AsyncMock(return_value={"email": "asker@corp.com"})

        spec = next(s for s in _all_specs() if s.name == "calendar_find_events")
        handler = _make_handler(gw, postgres, spec)
        await handler(user_id="U1", calendar_id="owner@corp.com", time_min="t1")

        gw.calendar_find_events.assert_awaited_once_with(
            "owner@corp.com", calendar_id="primary", time_min="t1"
        )

    @pytest.mark.asyncio
    async def test_calendar_own_calendar_keeps_caller_identity(self):
        gw = MagicMock()
        gw.calendar_find_events = AsyncMock(return_value={"events": [], "count": 0})
        postgres = AsyncMock()
        postgres.get_user_identity = AsyncMock(return_value={"email": "asker@corp.com"})

        spec = next(s for s in _all_specs() if s.name == "calendar_find_events")
        handler = _make_handler(gw, postgres, spec)
        await handler(user_id="U1", calendar_id="asker@corp.com")

        gw.calendar_find_events.assert_awaited_once_with(
            "asker@corp.com", calendar_id="primary"
        )


class TestReplyThreading:
    def _client_with_thread(self, last_headers_list):
        """Client whose Gmail service returns a canned thread."""
        client = GoogleWorkspaceClient(SA_INFO)
        svc = MagicMock()
        thread_resp = MagicMock()
        thread_resp.execute.return_value = {
            "messages": [{"payload": {"headers": last_headers_list}}]
        }
        svc.users().threads().get.return_value = thread_resp
        send_resp = MagicMock()
        send_resp.execute.return_value = {"id": "r1", "threadId": "t1"}
        svc.users().messages().send.return_value = send_resp
        client._service = MagicMock(return_value=svc)
        return client, svc

    @pytest.mark.asyncio
    async def test_reply_sets_in_reply_to_references_and_subject(self):
        import base64

        client, svc = self._client_with_thread([
            {"name": "Message-ID", "value": "<orig@mail.gmail.com>"},
            {"name": "Subject", "value": "Two quick things"},
            {"name": "From", "value": "Hello <hello@corp.com>"},
        ])
        await client.gmail_reply_thread("agent7@corp.com", "t1", "reply body")

        send_body = svc.users().messages().send.call_args.kwargs["body"]
        assert send_body["threadId"] == "t1"
        raw = base64.urlsafe_b64decode(send_body["raw"]).decode()
        assert "In-Reply-To: <orig@mail.gmail.com>" in raw
        assert "References: <orig@mail.gmail.com>" in raw
        assert "Subject: Re: Two quick things" in raw
        # Defaults to replying to the last sender
        assert "To: hello@corp.com" in raw

    @pytest.mark.asyncio
    async def test_reply_all_includes_other_participants_minus_self(self):
        import base64

        client, svc = self._client_with_thread([
            {"name": "Message-ID", "value": "<m2@mail>"},
            {"name": "Subject", "value": "Re: Sync"},
            {"name": "From", "value": "alice@corp.com"},
            {"name": "To", "value": "bob@corp.com, agent7@corp.com"},
            {"name": "Cc", "value": "carol@corp.com"},
        ])
        await client.gmail_reply_thread("agent7@corp.com", "t1", "x", reply_all=True)

        raw = base64.urlsafe_b64decode(
            svc.users().messages().send.call_args.kwargs["body"]["raw"]
        ).decode()
        assert "To: alice@corp.com, bob@corp.com" in raw
        assert "Cc: carol@corp.com" in raw
        assert "agent7@corp.com," not in raw.split("From:")[0]  # not a recipient

    @pytest.mark.asyncio
    async def test_html_body_builds_multipart(self):
        import base64

        client, svc = self._client_with_thread([
            {"name": "Message-ID", "value": "<m@x>"},
            {"name": "Subject", "value": "S"},
            {"name": "From", "value": "a@corp.com"},
        ])
        await client.gmail_reply_thread(
            "agent7@corp.com", "t1", "plain part", html_body="<p>html part</p>"
        )
        raw = base64.urlsafe_b64decode(
            svc.users().messages().send.call_args.kwargs["body"]["raw"]
        ).decode()
        assert "multipart/alternative" in raw
        assert "html part" in raw


class TestSendIdentity:
    @pytest.mark.asyncio
    async def test_agent_initiated_send_uses_agent_mailbox(self):
        gw = MagicMock()
        gw.agent_email = "agent7@corp.com"
        gw.gmail_send_email = AsyncMock(return_value={"status": "sent"})
        postgres = AsyncMock()
        postgres.get_user_identity = AsyncMock(return_value={"email": "asker@corp.com"})

        spec = next(s for s in _all_specs() if s.name == "gmail_send_email")
        handler = _make_handler(gw, postgres, spec)
        await handler(user_id="U1", to="dev@corp.com", subject="s", body="b")

        # Sent AS agent7@, not as the requester
        assert gw.gmail_send_email.call_args.args[0] == "agent7@corp.com"

    @pytest.mark.asyncio
    async def test_from_agent_false_sends_as_requester(self):
        gw = MagicMock()
        gw.agent_email = "agent7@corp.com"
        gw.gmail_send_email = AsyncMock(return_value={"status": "sent"})
        postgres = AsyncMock()
        postgres.get_user_identity = AsyncMock(return_value={"email": "asker@corp.com"})

        spec = next(s for s in _all_specs() if s.name == "gmail_send_email")
        handler = _make_handler(gw, postgres, spec)
        await handler(user_id="U1", to="x@corp.com", subject="s", body="b", from_agent=False)

        assert gw.gmail_send_email.call_args.args[0] == "asker@corp.com"
        # from_agent must not leak into the API call
        assert "from_agent" not in gw.gmail_send_email.call_args.kwargs


class TestMeetLink:
    @pytest.mark.asyncio
    async def test_create_event_attaches_meet_link(self):
        client = GoogleWorkspaceClient(SA_INFO)
        svc = MagicMock()
        insert_resp = MagicMock()
        insert_resp.execute.return_value = {
            "id": "e1", "htmlLink": "https://cal", "hangoutLink": "https://meet.google.com/abc",
        }
        svc.events().insert.return_value = insert_resp
        client._service = MagicMock(return_value=svc)

        result = await client.calendar_create_event(
            "a@corp.com", "Sync", "2026-07-08T14:00:00+05:30", "2026-07-08T14:30:00+05:30",
            attendees=["b@corp.com"], description="Agenda:\n- topic",
        )

        kwargs = svc.events().insert.call_args.kwargs
        assert kwargs["conferenceDataVersion"] == 1
        assert kwargs["body"]["conferenceData"]["createRequest"]["conferenceSolutionKey"]["type"] == "hangoutsMeet"
        assert kwargs["body"]["description"] == "Agenda:\n- topic"
        assert result["meetLink"] == "https://meet.google.com/abc"

    @pytest.mark.asyncio
    async def test_update_event_can_add_meet_link(self):
        client = GoogleWorkspaceClient(SA_INFO)
        svc = MagicMock()
        patch_resp = MagicMock()
        patch_resp.execute.return_value = {"id": "e1", "hangoutLink": "https://meet.google.com/xyz"}
        svc.events().patch.return_value = patch_resp
        client._service = MagicMock(return_value=svc)

        result = await client.calendar_update_event(
            "a@corp.com", "e1", add_meet_link=True,
        )
        kwargs = svc.events().patch.call_args.kwargs
        assert "conferenceData" in kwargs["body"]
        assert result["meetLink"] == "https://meet.google.com/xyz"


class TestHeaderParsing:
    def test_headers_ci_lowercases_names(self):
        from agent7.tools.google_workspace import _headers_ci

        msg = {"payload": {"headers": [
            {"name": "From", "value": "a@b.com"},
            {"name": "subject", "value": "hi"},
            {"name": "TO", "value": "c@d.com"},
        ]}}
        h = _headers_ci(msg)
        assert h["from"] == "a@b.com"
        assert h["subject"] == "hi"
        assert h["to"] == "c@d.com"

    def test_raw_message_uses_proper_case_headers(self):
        import base64

        from agent7.tools.google_workspace import _build_raw_message

        raw = base64.urlsafe_b64decode(
            _build_raw_message("s@x.com", "t@x.com", "Subj", "Body")
        ).decode()
        assert "From: s@x.com" in raw
        assert "To: t@x.com" in raw
        assert "Subject: Subj" in raw


def _all_specs():
    from agent7.tools.google_workspace import GOOGLE_WORKSPACE_TOOLS

    return GOOGLE_WORKSPACE_TOOLS


class TestCalendarNowStamp:
    """Regression (2026-07-08): the model confabulated the current time from
    a gap in a calendar it read ("right now (12:06)" at 5:37 PM). Calendar
    reads now stamp the actual current time onto the result so the model
    reads 'now' next to the events instead of guessing it."""

    @pytest.mark.asyncio
    async def test_find_events_stamps_now_ist(self):
        client, _ = _patched_client()
        with patch.object(client, "_service") as svc, \
             patch.object(client, "_run", new=AsyncMock(return_value={"items": [{"id": "e1"}]})):
            svc.return_value = MagicMock()
            result = await client.calendar_find_events("riley@corp.com")
        assert "now_ist" in result and "IST" in result["now_ist"]
        assert result["count"] == 1

    @pytest.mark.asyncio
    async def test_free_busy_stamps_now_ist(self):
        client, _ = _patched_client()
        with patch.object(client, "_service") as svc, \
             patch.object(client, "_run", new=AsyncMock(return_value={"calendars": {}})):
            svc.return_value = MagicMock()
            result = await client.calendar_free_busy(
                "p@corp.com", time_min="x", time_max="y",
            )
        assert "now_ist" in result and "calendars" in result
