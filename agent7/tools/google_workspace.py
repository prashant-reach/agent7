"""Native Google Workspace integration — direct Google API access via a
service account with domain-wide delegation (DWD).

This replaces the Composio per-user-OAuth path entirely. Instead of every
employee connecting their own Google account, a single service account (with
DWD authorized in the Workspace Admin console) impersonates any employee on
demand — so Agent 7 has org-wide access to everyone's Gmail, Calendar, Drive,
Sheets, and Docs, plus the employee Directory, with no per-user connect step.

The credential pattern extends the one already used for Drive ingestion in
``agent7/ingestion/sources/google_drive.py``, adding ``.with_subject(email)``
for per-employee impersonation.

Tool registration mirrors the seam that the (now-removed) Google Workspace MCP
adapter used: each tool is registered into ``ToolRegistry`` as a custom tool
whose handler declares a ``user_id`` parameter, so ``ToolRegistry.execute()``
forwards the calling Slack user's id (see registry.py's ``inspect.signature``
check). The handler resolves that id to a Google email via
``postgres.get_user_identity()`` and calls the API as that user. The model
never sees or fills the impersonated email — it's injected here.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any

from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build

logger = logging.getLogger(__name__)

_IST = timezone(timedelta(hours=5, minutes=30))


def _now_ist_str() -> str:
    """Current wall-clock time in IST, stamped onto calendar results so the
    model reads 'now' next to the events instead of guessing it."""
    return datetime.now(_IST).strftime("%A, %B %d, %Y at %I:%M %p IST")


# Scopes the service account's client ID must be authorized for in the Google
# Workspace Admin console (Security -> API controls -> Domain-wide delegation).
# Keep this list in sync with that grant — a missing scope surfaces as a 403
# ("unauthorized_client" / "access_denied") at call time, not at startup.
SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/admin.directory.user.readonly",
    "https://www.googleapis.com/auth/contacts.readonly",
]

# Google Docs / Sheets / Slides export formats when downloading via Drive.
_EXPORT_TYPES = {
    "application/vnd.google-apps.document": "text/plain",
    "application/vnd.google-apps.spreadsheet": "text/csv",
    "application/vnd.google-apps.presentation": "text/plain",
}


class GoogleWorkspaceClient:
    """Direct Google Workspace access via a domain-wide-delegated service account.

    Every method takes ``user_email`` — the employee to act as. Built API
    service objects are cached per ``(api, version, user_email)`` so repeated
    calls for the same user don't re-run service discovery. All blocking
    ``googleapiclient`` calls run in a worker thread via ``asyncio.to_thread``.
    """

    def __init__(
        self,
        service_account_info: dict,
        admin_email: str = "",
        scopes: list[str] | None = None,
        agent_email: str = "",
    ):
        self._sa_info = service_account_info or {}
        self.admin_email = admin_email
        # Agent 7's own mailbox — outbound emails the agent initiates are
        # sent from here (its honest identity), not from the requester's
        # account, unless the requester explicitly asks to send as themselves.
        self.agent_email = agent_email
        self._scopes = scopes or SCOPES

    @property
    def is_available(self) -> bool:
        return bool(self._sa_info)

    # -- credential / service plumbing --

    def _service(self, api: str, version: str, user_email: str):
        """Build a FRESH service per call — never cached.

        googleapiclient services wrap a single httplib2/http connection that
        is NOT thread-safe. Since every API call runs in a worker thread
        (asyncio.to_thread) and many run concurrently (background jobs sweep
        the whole org at once), a shared cached service corrupts its TLS
        stream — the "[SSL] record layer failure" / IncompleteRead errors.
        A fresh service per call gives each thread its own connection.
        static_discovery=True uses the bundled discovery docs so this costs
        no network round-trip (falls back to network only if an API isn't
        bundled)."""
        creds = Credentials.from_service_account_info(self._sa_info, scopes=self._scopes)
        if user_email:
            creds = creds.with_subject(user_email)
        try:
            return build(
                api, version, credentials=creds,
                cache_discovery=False, static_discovery=True,
            )
        except Exception:
            # Rare: an API/version not in the bundled static discovery set —
            # fall back to fetching the discovery doc over the network.
            return build(api, version, credentials=creds, cache_discovery=False)

    @staticmethod
    async def _run(request) -> Any:
        """Execute a googleapiclient request object in a worker thread."""
        return await asyncio.to_thread(request.execute)

    # ── Gmail ────────────────────────────────────────────────────────────
    async def gmail_fetch_emails(
        self, user_email: str, query: str = "", max_results: int = 10
    ) -> dict:
        svc = self._service("gmail", "v1", user_email)
        listing = await self._run(
            svc.users().messages().list(userId="me", q=query or "", maxResults=max_results)
        )
        out = []
        for m in listing.get("messages", []):
            msg = await self._run(
                svc.users().messages().get(
                    userId="me", id=m["id"], format="metadata",
                    metadataHeaders=["From", "To", "Subject", "Date"],
                )
            )
            headers = _headers_ci(msg)
            out.append({
                "id": msg.get("id"),
                "threadId": msg.get("threadId"),
                "from": headers.get("from", ""),
                "to": headers.get("to", ""),
                "subject": headers.get("subject", ""),
                "date": headers.get("date", ""),
                "snippet": msg.get("snippet", ""),
            })
        return {"messages": out, "count": len(out)}

    async def gmail_fetch_message(self, user_email: str, message_id: str) -> dict:
        svc = self._service("gmail", "v1", user_email)
        msg = await self._run(
            svc.users().messages().get(userId="me", id=message_id, format="full")
        )
        headers = _headers_ci(msg)
        return {
            "id": msg.get("id"),
            "threadId": msg.get("threadId"),
            "from": headers.get("from", ""),
            "to": headers.get("to", ""),
            "subject": headers.get("subject", ""),
            "date": headers.get("date", ""),
            "snippet": msg.get("snippet", ""),
            "body": _extract_plain_body(msg.get("payload", {})),
            "attachments": _list_attachments(msg.get("payload", {})),
        }

    async def gmail_read_attachment(
        self, user_email: str, message_id: str, attachment_id: str = "",
        filename: str = "",
    ) -> dict:
        """Download an attachment and extract its text (PDF/DOCX/txt/csv…).

        Give either attachment_id (from gmail_fetch_message's attachments)
        or filename (matched against the message's attachments)."""
        import base64

        from agent7.utils.doc_extract import extract_text

        svc = self._service("gmail", "v1", user_email)
        msg = await self._run(
            svc.users().messages().get(userId="me", id=message_id, format="full")
        )
        atts = _list_attachments(msg.get("payload", {}))
        target = None
        if attachment_id:
            target = next((a for a in atts if a["attachment_id"] == attachment_id), None)
        if target is None and filename:
            fl = filename.lower()
            target = next((a for a in atts if fl in a["filename"].lower()), None)
        if target is None and len(atts) == 1:
            target = atts[0]
        if target is None:
            return {"error": "attachment not found",
                    "available": [a["filename"] for a in atts]}

        att = await self._run(
            svc.users().messages().attachments().get(
                userId="me", messageId=message_id, id=target["attachment_id"],
            )
        )
        raw = base64.urlsafe_b64decode(att.get("data", "").encode("utf-8"))
        text = extract_text(raw, target["filename"], target["mime_type"])
        return {
            "filename": target["filename"],
            "mime_type": target["mime_type"],
            "size": target.get("size", 0),
            "text": text,
            "note": "" if text else "Could not extract text (unsupported or image-only file).",
        }

    async def gmail_send_email(
        self, user_email: str, to: str, subject: str, body: str, cc: str = "",
    ) -> dict:
        svc = self._service("gmail", "v1", user_email)
        raw = _build_raw_message(user_email, to, subject, body, cc=cc)
        sent = await self._run(
            svc.users().messages().send(userId="me", body={"raw": raw})
        )
        return {"id": sent.get("id"), "threadId": sent.get("threadId"), "status": "sent"}

    async def gmail_create_draft(
        self, user_email: str, to: str, subject: str, body: str, cc: str = "",
    ) -> dict:
        svc = self._service("gmail", "v1", user_email)
        raw = _build_raw_message(user_email, to, subject, body, cc=cc)
        draft = await self._run(
            svc.users().drafts().create(userId="me", body={"message": {"raw": raw}})
        )
        return {"id": draft.get("id"), "status": "draft_created"}

    async def gmail_reply_thread(
        self, user_email: str, thread_id: str, body: str, to: str = "",
        subject: str = "", reply_all: bool = False, html_body: str = "",
    ) -> dict:
        """Reply on an existing thread so it threads for EVERY participant.

        Gmail's ``threadId`` only groups the message in the SENDER's own
        mailbox — recipients' mail clients thread by the RFC 2822
        ``In-Reply-To``/``References`` headers plus a matching subject. So we
        fetch the thread's last message and mirror those headers. With
        ``reply_all`` the reply goes to everyone on the thread except
        ``user_email`` itself (needed when coordinating between parties).
        """
        svc = self._service("gmail", "v1", user_email)
        last = await self._last_thread_message_headers(svc, thread_id)

        message_id = last.get("message-id", "")
        references = f"{last.get('references', '')} {message_id}".strip()
        orig_subject = last.get("subject", "") or subject or ""
        reply_subject = (
            orig_subject if orig_subject.lower().startswith("re:")
            else f"Re: {orig_subject}" if orig_subject else (subject or "Re:")
        )

        if not to:
            to = _reply_recipients(last, exclude=user_email, reply_all=reply_all)
        cc = ""
        if reply_all:
            cc = _cc_recipients(last, exclude=user_email, to_line=to)

        extra_headers = {}
        if message_id:
            extra_headers["In-Reply-To"] = message_id
            extra_headers["References"] = references

        raw = _build_raw_message(
            user_email, to, reply_subject, body, cc=cc,
            extra_headers=extra_headers, html_body=html_body,
        )
        sent = await self._run(
            svc.users().messages().send(
                userId="me", body={"raw": raw, "threadId": thread_id}
            )
        )
        return {"id": sent.get("id"), "threadId": sent.get("threadId"), "status": "replied", "to": to}

    async def _last_thread_message_headers(self, svc, thread_id: str) -> dict:
        """Lowercase-keyed headers of the newest message in a thread."""
        try:
            thread = await self._run(
                svc.users().threads().get(
                    userId="me", id=thread_id, format="metadata",
                    metadataHeaders=[
                        "Message-ID", "Subject", "References", "From", "To", "Cc",
                    ],
                )
            )
            messages = thread.get("messages", [])
            if messages:
                return _headers_ci(messages[-1])
        except Exception:
            logger.debug("Could not fetch thread %s for reply headers", thread_id, exc_info=True)
        return {}

    async def gmail_modify_labels(
        self, user_email: str, message_id: str,
        add_labels: list[str] | None = None, remove_labels: list[str] | None = None,
    ) -> dict:
        svc = self._service("gmail", "v1", user_email)
        msg = await self._run(
            svc.users().messages().modify(
                userId="me", id=message_id,
                body={"addLabelIds": add_labels or [], "removeLabelIds": remove_labels or []},
            )
        )
        return {"id": msg.get("id"), "labelIds": msg.get("labelIds", [])}

    # ── Calendar ─────────────────────────────────────────────────────────
    async def calendar_find_events(
        self, user_email: str, time_min: str = "", time_max: str = "",
        query: str = "", max_results: int = 10, calendar_id: str = "primary",
    ) -> dict:
        svc = self._service("calendar", "v3", user_email)
        params: dict[str, Any] = {
            "calendarId": calendar_id, "maxResults": max_results,
            "singleEvents": True, "orderBy": "startTime",
        }
        if time_min:
            params["timeMin"] = time_min
        if time_max:
            params["timeMax"] = time_max
        if query:
            params["q"] = query
        result = await self._run(svc.events().list(**params))
        # Stamp "now" onto the RESULT: the model reasons about availability
        # ("is he free right now") from the events, which arrive far from the
        # system prompt's current-time line — so it used to confabulate the
        # current time from a gap in the schedule (real incident 2026-07-08:
        # said "right now (12:06)" at 5:37 PM). Putting now next to the
        # events removes the guesswork.
        return {
            "now_ist": _now_ist_str(),
            "events": result.get("items", []),
            "count": len(result.get("items", [])),
        }

    async def calendar_free_busy(
        self, user_email: str, time_min: str, time_max: str, calendars: list[str] | None = None,
    ) -> dict:
        svc = self._service("calendar", "v3", user_email)
        items = [{"id": c} for c in (calendars or [user_email])]
        result = await self._run(
            svc.freebusy().query(
                body={"timeMin": time_min, "timeMax": time_max, "items": items}
            )
        )
        return {"now_ist": _now_ist_str(), "calendars": result.get("calendars", {})}

    async def calendar_get_calendar(self, user_email: str, calendar_id: str = "primary") -> dict:
        svc = self._service("calendar", "v3", user_email)
        return await self._run(svc.calendars().get(calendarId=calendar_id))

    async def calendar_create_event(
        self, user_email: str, summary: str, start: str, end: str,
        attendees: list[str] | None = None, description: str = "",
        location: str = "", calendar_id: str = "primary",
        add_meet_link: bool = True,
    ) -> dict:
        svc = self._service("calendar", "v3", user_email)
        body: dict[str, Any] = {
            "summary": summary,
            "start": _event_time(start),
            "end": _event_time(end),
        }
        if description:
            body["description"] = description
        if location:
            body["location"] = location
        if attendees:
            body["attendees"] = [{"email": a} for a in attendees]
        if add_meet_link:
            # Attach a Google Meet link. requestId just needs to be unique
            # per creation attempt; conferenceDataVersion=1 tells the API to
            # honor conferenceData in the payload.
            import uuid as _uuid

            body["conferenceData"] = {
                "createRequest": {
                    "requestId": _uuid.uuid4().hex,
                    "conferenceSolutionKey": {"type": "hangoutsMeet"},
                }
            }
        event = await self._run(
            svc.events().insert(
                calendarId=calendar_id, body=body, sendUpdates="all",
                conferenceDataVersion=1,
            )
        )
        return {
            "id": event.get("id"),
            "htmlLink": event.get("htmlLink"),
            "meetLink": event.get("hangoutLink", ""),
            "status": "created",
        }

    async def calendar_update_event(
        self, user_email: str, event_id: str, calendar_id: str = "primary",
        summary: str = "", start: str = "", end: str = "",
        description: str = "", location: str = "", add_meet_link: bool = False,
    ) -> dict:
        svc = self._service("calendar", "v3", user_email)
        patch: dict[str, Any] = {}
        if summary:
            patch["summary"] = summary
        if start:
            patch["start"] = _event_time(start)
        if end:
            patch["end"] = _event_time(end)
        if description:
            patch["description"] = description
        if location:
            patch["location"] = location
        if add_meet_link:
            import uuid as _uuid

            patch["conferenceData"] = {
                "createRequest": {
                    "requestId": _uuid.uuid4().hex,
                    "conferenceSolutionKey": {"type": "hangoutsMeet"},
                }
            }
        event = await self._run(
            svc.events().patch(
                calendarId=calendar_id, eventId=event_id, body=patch,
                sendUpdates="all", conferenceDataVersion=1,
            )
        )
        return {
            "id": event.get("id"),
            "htmlLink": event.get("htmlLink"),
            "meetLink": event.get("hangoutLink", ""),
            "status": "updated",
        }

    async def calendar_add_attendees(
        self, user_email: str, event_id: str, emails: list[str],
        calendar_id: str = "primary",
    ) -> dict:
        """Add guests to an existing event WITHOUT notifying anyone
        (sendUpdates=none). Used by the auto-invite job — not registered as
        an agent tool. Acting as the organizer always works; acting as an
        attendee works when the event allows guests to invite others."""
        svc = self._service("calendar", "v3", user_email)
        event = await self._run(
            svc.events().get(calendarId=calendar_id, eventId=event_id)
        )
        attendees = event.get("attendees", []) or []
        have = {str(a.get("email", "")).lower() for a in attendees}
        new = [e for e in emails if e.lower() not in have]
        if not new:
            return {"status": "unchanged", "id": event_id}
        updated = await self._run(
            svc.events().patch(
                calendarId=calendar_id, eventId=event_id,
                body={"attendees": attendees + [{"email": e} for e in new]},
                sendUpdates="none",
            )
        )
        return {"status": "updated", "id": updated.get("id"), "added": new}

    async def calendar_delete_event(
        self, user_email: str, event_id: str, calendar_id: str = "primary",
    ) -> dict:
        svc = self._service("calendar", "v3", user_email)
        await self._run(
            svc.events().delete(calendarId=calendar_id, eventId=event_id, sendUpdates="all")
        )
        return {"id": event_id, "status": "deleted"}

    # ── Drive ────────────────────────────────────────────────────────────
    async def drive_list_files(
        self, user_email: str, query: str = "", max_results: int = 50,
    ) -> dict:
        svc = self._service("drive", "v3", user_email)
        # The model usually passes plain text ("AWS Cost Report"), but Drive's
        # q parameter wants query syntax and 400s on bare words. Wrap plain
        # text as a name-contains search; pass real query syntax through.
        q = (query or "").strip()
        if q and not any(
            op in q for op in ("contains", "=", " in ", "mimeType", "trashed", "modifiedTime")
        ):
            escaped = q.replace("\\", "\\\\").replace("'", "\\'")
            q = f"name contains '{escaped}' and trashed = false"
        result = await self._run(
            svc.files().list(
                q=q or "trashed = false", pageSize=max_results,
                fields="files(id, name, mimeType, modifiedTime, size, webViewLink)",
                orderBy="modifiedTime desc",
                includeItemsFromAllDrives=True, supportsAllDrives=True,
            )
        )
        return {"files": result.get("files", [])}

    async def drive_get_metadata(self, user_email: str, file_id: str) -> dict:
        svc = self._service("drive", "v3", user_email)
        return await self._run(
            svc.files().get(
                fileId=file_id,
                fields="id, name, mimeType, modifiedTime, size, owners, webViewLink",
                supportsAllDrives=True,
            )
        )

    async def drive_download_file(self, user_email: str, file_id: str) -> dict:
        svc = self._service("drive", "v3", user_email)
        meta = await self._run(
            svc.files().get(fileId=file_id, fields="id,name,mimeType", supportsAllDrives=True)
        )
        mime = meta.get("mimeType", "")
        if mime in _EXPORT_TYPES:
            content = await self._run(
                svc.files().export(fileId=file_id, mimeType=_EXPORT_TYPES[mime])
            )
        else:
            content = await self._run(svc.files().get_media(fileId=file_id))
        text = content.decode("utf-8", "replace") if isinstance(content, bytes) else str(content)
        return {"id": file_id, "name": meta.get("name", ""), "mimeType": mime, "text": text}

    # parse_file is a semantic alias for download — both return text content.
    async def drive_parse_file(self, user_email: str, file_id: str) -> dict:
        return await self.drive_download_file(user_email, file_id)

    async def drive_create_file(
        self, user_email: str, name: str, content: str = "",
        mime_type: str = "text/plain", parent_folder_id: str = "",
    ) -> dict:
        from googleapiclient.http import MediaInMemoryUpload

        # Native Google types (Docs/Sheets/Slides) can't be created through
        # the media-upload path — the API 400s (real incident 2026-07-08: the
        # model tried mime application/vnd.google-apps.spreadsheet, failed,
        # and fell back to dumping a .txt + .csv into Drive). Redirect to the
        # tools that create them properly with content.
        if mime_type.startswith("application/vnd.google-apps"):
            if "spreadsheet" in mime_type:
                return {"error": "Use sheets_create to make a Google Sheet (it takes tabs + data in one call)."}
            if "document" in mime_type:
                return {"error": "Use docs_create to make a Google Doc with content."}
            if "folder" in mime_type:
                return {"error": "Use drive_create_folder for folders."}
            return {"error": f"Cannot create native Google type {mime_type} with content upload."}

        svc = self._service("drive", "v3", user_email)
        metadata: dict[str, Any] = {"name": name}
        if parent_folder_id:
            metadata["parents"] = [parent_folder_id]
        media = MediaInMemoryUpload(content.encode("utf-8"), mimetype=mime_type)
        created = await self._run(
            svc.files().create(
                body=metadata, media_body=media, fields="id, name, webViewLink",
                supportsAllDrives=True,
            )
        )
        return {"id": created.get("id"), "name": created.get("name"), "status": "created"}

    async def drive_create_folder(
        self, user_email: str, name: str, parent_folder_id: str = "",
    ) -> dict:
        svc = self._service("drive", "v3", user_email)
        metadata: dict[str, Any] = {
            "name": name, "mimeType": "application/vnd.google-apps.folder",
        }
        if parent_folder_id:
            metadata["parents"] = [parent_folder_id]
        created = await self._run(
            svc.files().create(body=metadata, fields="id, name", supportsAllDrives=True)
        )
        return {"id": created.get("id"), "name": created.get("name"), "status": "created"}

    async def drive_upload_file(
        self, user_email: str, name: str, content: str,
        mime_type: str = "text/plain", parent_folder_id: str = "",
    ) -> dict:
        return await self.drive_create_file(
            user_email, name, content=content, mime_type=mime_type,
            parent_folder_id=parent_folder_id,
        )

    # ── Sheets ───────────────────────────────────────────────────────────
    async def sheets_get_info(self, user_email: str, spreadsheet_id: str) -> dict:
        svc = self._service("sheets", "v4", user_email)
        info = await self._run(
            svc.spreadsheets().get(spreadsheetId=spreadsheet_id, includeGridData=False)
        )
        return {
            "spreadsheetId": info.get("spreadsheetId"),
            "title": info.get("properties", {}).get("title", ""),
            "sheets": [s.get("properties", {}).get("title") for s in info.get("sheets", [])],
        }

    async def sheets_batch_get(
        self, user_email: str, spreadsheet_id: str, ranges: list[str],
    ) -> dict:
        svc = self._service("sheets", "v4", user_email)
        result = await self._run(
            svc.spreadsheets().values().batchGet(spreadsheetId=spreadsheet_id, ranges=ranges)
        )
        return {"valueRanges": result.get("valueRanges", [])}

    async def sheets_search(self, user_email: str, query: str = "", max_results: int = 20) -> dict:
        svc = self._service("drive", "v3", user_email)
        q = "mimeType = 'application/vnd.google-apps.spreadsheet' and trashed = false"
        if query:
            q += f" and name contains '{query}'"
        result = await self._run(
            svc.files().list(
                q=q, pageSize=max_results,
                fields="files(id, name, modifiedTime, webViewLink)",
                orderBy="modifiedTime desc", supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
        )
        return {"files": result.get("files", [])}

    async def sheets_create(
        self, user_email: str, title: str, tabs: list[dict] | None = None,
    ) -> dict:
        """Create a NEW spreadsheet, optionally with named tabs and initial
        rows, in one call. Exists so building a fresh report doesn't need
        the approval-gated sheets_batch_update (that gate protects EXISTING
        sheets other people rely on; a brand-new artifact has no such risk).
        tabs: [{"title": "Summary", "rows": [["Period", "Gross"], ...]}]"""
        svc = self._service("sheets", "v4", user_email)
        tabs = tabs or []
        body: dict[str, Any] = {"properties": {"title": title}}
        if tabs:
            body["sheets"] = [
                {"properties": {"title": t.get("title", f"Sheet{i+1}")}}
                for i, t in enumerate(tabs)
            ]
        created = await self._run(svc.spreadsheets().create(body=body))
        sheet_id = created["spreadsheetId"]
        data = [
            {"range": f"'{t.get('title', f'Sheet{i+1}')}'!A1", "values": t["rows"]}
            for i, t in enumerate(tabs)
            if t.get("rows")
        ]
        if data:
            await self._run(
                svc.spreadsheets().values().batchUpdate(
                    spreadsheetId=sheet_id,
                    body={"valueInputOption": "USER_ENTERED", "data": data},
                )
            )
        return {
            "id": sheet_id,
            "title": title,
            "url": created.get("spreadsheetUrl", ""),
            "tabs": [t.get("title", f"Sheet{i+1}") for i, t in enumerate(tabs)] or ["Sheet1"],
        }

    async def sheets_batch_update(
        self, user_email: str, spreadsheet_id: str, data: list[dict],
        value_input_option: str = "USER_ENTERED",
    ) -> dict:
        svc = self._service("sheets", "v4", user_email)
        result = await self._run(
            svc.spreadsheets().values().batchUpdate(
                spreadsheetId=spreadsheet_id,
                body={"valueInputOption": value_input_option, "data": data},
            )
        )
        return {"updatedCells": result.get("totalUpdatedCells", 0), "status": "updated"}

    # ── Docs ─────────────────────────────────────────────────────────────
    async def docs_get(self, user_email: str, document_id: str) -> dict:
        svc = self._service("docs", "v1", user_email)
        doc = await self._run(svc.documents().get(documentId=document_id))
        return {
            "documentId": doc.get("documentId"),
            "title": doc.get("title", ""),
            "text": _extract_doc_text(doc),
        }

    async def docs_create(self, user_email: str, title: str, body: str = "") -> dict:
        svc = self._service("docs", "v1", user_email)
        doc = await self._run(svc.documents().create(body={"title": title}))
        doc_id = doc.get("documentId")
        if body and doc_id:
            await self._run(
                svc.documents().batchUpdate(
                    documentId=doc_id,
                    body={"requests": [{"insertText": {"location": {"index": 1}, "text": body}}]},
                )
            )
        return {"documentId": doc_id, "title": title, "status": "created"}

    # ── Directory (org-wide employee roster; impersonates an admin) ───────
    async def directory_list_users(
        self, acting_email: str, query: str = "", max_results: int = 100, domain: str = "",
    ) -> dict:
        svc = self._service("admin", "directory_v1", acting_email or self.admin_email)
        params: dict[str, Any] = {"maxResults": max_results, "orderBy": "email"}
        if domain:
            params["domain"] = domain
        else:
            params["customer"] = "my_customer"
        if query:
            params["query"] = query
        result = await self._run(svc.users().list(**params))
        users = [
            {
                "email": u.get("primaryEmail", ""),
                "name": u.get("name", {}).get("fullName", ""),
                "title": (u.get("organizations") or [{}])[0].get("title", ""),
                "department": (u.get("organizations") or [{}])[0].get("department", ""),
                "suspended": u.get("suspended", False),
            }
            for u in result.get("users", [])
        ]
        return {"users": users, "count": len(users)}

    async def directory_get_user(self, acting_email: str, user_key: str) -> dict:
        svc = self._service("admin", "directory_v1", acting_email or self.admin_email)
        u = await self._run(svc.users().get(userKey=user_key))
        return {
            "email": u.get("primaryEmail", ""),
            "name": u.get("name", {}).get("fullName", ""),
            "title": (u.get("organizations") or [{}])[0].get("title", ""),
            "department": (u.get("organizations") or [{}])[0].get("department", ""),
            "suspended": u.get("suspended", False),
        }


# ── helpers ──────────────────────────────────────────────────────────────
def _headers_ci(msg: dict) -> dict:
    """Gmail payload headers as a lowercase-keyed dict (RFC 5322 header
    names are case-insensitive; raw-MIME senders may use any casing)."""
    return {
        h["name"].lower(): h["value"]
        for h in msg.get("payload", {}).get("headers", [])
        if h.get("name")
    }


def _build_raw_message(
    sender: str, to: str, subject: str, body: str, cc: str = "",
    extra_headers: dict | None = None, html_body: str = "",
) -> str:
    if html_body:
        msg: Any = MIMEMultipart("alternative")
        msg.attach(MIMEText(body, "plain"))
        msg.attach(MIMEText(html_body, "html"))
    else:
        msg = MIMEText(body)
    msg["To"] = to
    msg["From"] = sender
    msg["Subject"] = subject
    if cc:
        msg["Cc"] = cc
    for name, value in (extra_headers or {}).items():
        msg[name] = value
    return base64.urlsafe_b64encode(msg.as_bytes()).decode()


def _addresses(header_value: str) -> list[str]:
    """Bare lowercase addresses from a To/Cc/From header line."""
    return [a.lower() for a in re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", header_value or "")]


def _reply_recipients(last_headers: dict, *, exclude: str, reply_all: bool) -> str:
    """The To line for a reply: the last sender, plus (for reply-all) every
    other To recipient — minus ourselves."""
    sender_addrs = _addresses(last_headers.get("from", ""))
    recipients = list(sender_addrs)
    if reply_all:
        for addr in _addresses(last_headers.get("to", "")):
            if addr not in recipients:
                recipients.append(addr)
    recipients = [a for a in recipients if a != exclude.lower()]
    return ", ".join(recipients)


def _cc_recipients(last_headers: dict, *, exclude: str, to_line: str) -> str:
    """Cc line for a reply-all: the original Cc minus ourselves and anyone
    already on the To line."""
    already = set(_addresses(to_line)) | {exclude.lower()}
    cc = [a for a in _addresses(last_headers.get("cc", "")) if a not in already]
    return ", ".join(cc)


def _event_time(value: str) -> dict:
    """A date-only string becomes an all-day event; anything else a dateTime."""
    if len(value) == 10 and value.count("-") == 2:
        return {"date": value}
    return {"dateTime": value}


def _extract_plain_body(payload: dict) -> str:
    """Pull the text/plain body out of a Gmail message payload (recursively)."""
    if payload.get("mimeType") == "text/plain":
        data = payload.get("body", {}).get("data", "")
        if data:
            return base64.urlsafe_b64decode(data).decode("utf-8", "replace")
    for part in payload.get("parts", []) or []:
        text = _extract_plain_body(part)
        if text:
            return text
    return ""


def _list_attachments(payload: dict, out: list | None = None) -> list[dict]:
    """Walk a Gmail payload for real file attachments (parts with a filename
    and an attachmentId). Returns [{filename, mime_type, attachment_id, size}]."""
    if out is None:
        out = []
    filename = payload.get("filename") or ""
    body = payload.get("body", {}) or {}
    att_id = body.get("attachmentId")
    if filename and att_id:
        out.append({
            "filename": filename,
            "mime_type": payload.get("mimeType", ""),
            "attachment_id": att_id,
            "size": body.get("size", 0),
        })
    for part in payload.get("parts", []) or []:
        _list_attachments(part, out)
    return out


def _extract_doc_text(doc: dict) -> str:
    """Flatten a Google Docs document body into plain text."""
    chunks: list[str] = []
    for element in doc.get("body", {}).get("content", []):
        para = element.get("paragraph")
        if not para:
            continue
        for el in para.get("elements", []):
            text = el.get("textRun", {}).get("content")
            if text:
                chunks.append(text)
    return "".join(chunks)


# ── tool specs + registration ─────────────────────────────────────────────
@dataclass(frozen=True)
class _ToolSpec:
    name: str
    description: str
    method: str
    input_schema: dict
    admin_scoped: bool = False


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


_STR = {"type": "string"}
_INT = {"type": "integer"}


# The full native tool surface. Names are lowercase (matching the slack_* /
# query_org_directory convention) and become the approval-policy keys and the
# tool names referenced in the system prompt.
GOOGLE_WORKSPACE_TOOLS: list[_ToolSpec] = [
    # Gmail
    _ToolSpec("gmail_fetch_emails", "Fetch recent emails for the user, optionally filtered by a Gmail search query (e.g. 'is:unread newer_than:3d').", "gmail_fetch_emails",
              _obj({"query": _STR, "max_results": _INT})),
    _ToolSpec("gmail_fetch_message", "Fetch a single email's full content by message id. The result lists any file attachments (filename + attachment_id) — use gmail_read_attachment to read a PDF/DOCX/doc.", "gmail_fetch_message",
              _obj({"message_id": _STR}, ["message_id"])),
    _ToolSpec("gmail_read_attachment", "Read the TEXT of an email attachment (PDF, DOCX, txt, csv). Pass the message_id plus either the attachment_id (from gmail_fetch_message) or a filename to match. Use this whenever someone refers to a form/doc/questionnaire/PDF sent in an email.", "gmail_read_attachment",
              _obj({"message_id": _STR, "attachment_id": _STR, "filename": _STR}, ["message_id"])),
    _ToolSpec("gmail_create_draft", "Create a draft email (does not send).", "gmail_create_draft",
              _obj({"to": _STR, "subject": _STR, "body": _STR, "cc": _STR}, ["to", "subject", "body"])),
    _ToolSpec("gmail_send_email", "Send an email. By default it is sent from Agent 7's own mailbox; set from_agent=false only if the requester explicitly wants it sent from their own account.", "gmail_send_email",
              _obj({"to": _STR, "subject": _STR, "body": _STR, "cc": _STR, "from_agent": {"type": "boolean", "description": "Default true: send as Agent 7. False: send as the requesting user."}}, ["to", "subject", "body"])),
    _ToolSpec("gmail_reply_thread", "Reply to an existing email thread.", "gmail_reply_thread",
              _obj({"thread_id": _STR, "body": _STR, "to": _STR, "subject": _STR}, ["thread_id", "body"])),
    _ToolSpec("gmail_modify_labels", "Add or remove Gmail labels on a message (e.g. mark read, archive).", "gmail_modify_labels",
              _obj({"message_id": _STR, "add_labels": {"type": "array", "items": _STR}, "remove_labels": {"type": "array", "items": _STR}}, ["message_id"])),
    # Calendar
    _ToolSpec("calendar_find_events", "Find calendar events in a time range (RFC3339 timeMin/timeMax).", "calendar_find_events",
              _obj({"time_min": _STR, "time_max": _STR, "query": _STR, "max_results": _INT, "calendar_id": _STR})),
    _ToolSpec("calendar_free_busy", "Check free/busy for one or more people in a time range.", "calendar_free_busy",
              _obj({"time_min": _STR, "time_max": _STR, "calendars": {"type": "array", "items": _STR}}, ["time_min", "time_max"])),
    _ToolSpec("calendar_get_calendar", "Get metadata for a calendar.", "calendar_get_calendar",
              _obj({"calendar_id": _STR})),
    _ToolSpec("calendar_create_event", "Create a calendar event with a Google Meet link attached automatically. start/end are RFC3339 dateTimes (or YYYY-MM-DD for all-day). Put the meeting agenda in description.", "calendar_create_event",
              _obj({"summary": _STR, "start": _STR, "end": _STR, "attendees": {"type": "array", "items": _STR}, "description": {"type": "string", "description": "Agenda / context for the meeting — shows in the invite."}, "location": _STR, "calendar_id": _STR}, ["summary", "start", "end"])),
    _ToolSpec("calendar_update_event", "Update fields on an existing calendar event. Set add_meet_link=true to attach a Google Meet link if missing.", "calendar_update_event",
              _obj({"event_id": _STR, "calendar_id": _STR, "summary": _STR, "start": _STR, "end": _STR, "description": _STR, "location": _STR, "add_meet_link": {"type": "boolean"}}, ["event_id"])),
    _ToolSpec("calendar_delete_event", "Delete a calendar event by id.", "calendar_delete_event",
              _obj({"event_id": _STR, "calendar_id": _STR}, ["event_id"])),
    # Drive
    _ToolSpec("drive_list_files", "List Drive files, optionally with a Drive query (e.g. \"name contains 'Transcript'\").", "drive_list_files",
              _obj({"query": _STR, "max_results": _INT})),
    _ToolSpec("drive_get_metadata", "Get metadata for a Drive file by id.", "drive_get_metadata",
              _obj({"file_id": _STR}, ["file_id"])),
    _ToolSpec("drive_download_file", "Download/export a Drive file's text content by id.", "drive_download_file",
              _obj({"file_id": _STR}, ["file_id"])),
    _ToolSpec("drive_parse_file", "Parse a Drive file to text (alias of download for Docs/Sheets/Slides/text).", "drive_parse_file",
              _obj({"file_id": _STR}, ["file_id"])),
    _ToolSpec("drive_create_file", "Create a Drive file with text content.", "drive_create_file",
              _obj({"name": _STR, "content": _STR, "mime_type": _STR, "parent_folder_id": _STR}, ["name"])),
    _ToolSpec("drive_create_folder", "Create a Drive folder.", "drive_create_folder",
              _obj({"name": _STR, "parent_folder_id": _STR}, ["name"])),
    _ToolSpec("drive_upload_file", "Upload a file with text content to Drive.", "drive_upload_file",
              _obj({"name": _STR, "content": _STR, "mime_type": _STR, "parent_folder_id": _STR}, ["name", "content"])),
    # Sheets
    _ToolSpec("sheets_get_info", "Get a spreadsheet's title and sheet/tab names.", "sheets_get_info",
              _obj({"spreadsheet_id": _STR}, ["spreadsheet_id"])),
    _ToolSpec("sheets_batch_get", "Read values from one or more A1 ranges in a spreadsheet.", "sheets_batch_get",
              _obj({"spreadsheet_id": _STR, "ranges": {"type": "array", "items": _STR}}, ["spreadsheet_id", "ranges"])),
    _ToolSpec("sheets_search", "Search Drive for spreadsheets by name.", "sheets_search",
              _obj({"query": _STR, "max_results": _INT})),
    _ToolSpec("sheets_create", "Create a NEW Google Sheet with tabs and data in ONE call — no approval needed. Use this to build a fresh spreadsheet/report; tabs is a list of {title, rows} where rows is a 2D array. Only use sheets_batch_update (approval-gated) for editing sheets that ALREADY exist.", "sheets_create",
              _obj({"title": _STR, "tabs": {"type": "array", "items": {"type": "object"}, "description": "[{'title': 'Summary', 'rows': [['Period','Gross'],['30d','$442']]}]"}}, ["title"])),
    _ToolSpec("sheets_batch_update", "Write values to ranges in an EXISTING spreadsheet (requires user approval — it mutates data others rely on). For a NEW sheet use sheets_create instead. data is a list of {range, values}.", "sheets_batch_update",
              _obj({"spreadsheet_id": _STR, "data": {"type": "array", "items": {"type": "object"}}}, ["spreadsheet_id", "data"])),
    # Docs
    _ToolSpec("docs_get", "Read a Google Doc's text by document id.", "docs_get",
              _obj({"document_id": _STR}, ["document_id"])),
    _ToolSpec("docs_create", "Create a Google Doc with a title and optional body text.", "docs_create",
              _obj({"title": _STR, "body": _STR}, ["title"])),
    # Directory (org-wide; acts as an admin)
    _ToolSpec("directory_list_users", "THE authoritative company roster. Use this to list, count, or browse everyone on the team / in the org (name, email, title, department). One call answers 'who's on the team' / 'how many people' — do not stack Slack lookups for that.", "directory_list_users",
              _obj({"query": _STR, "max_results": _INT, "domain": _STR}), admin_scoped=True),
    _ToolSpec("directory_get_user", "Get one employee's directory record by email or id.", "directory_get_user",
              _obj({"user_key": _STR}, ["user_key"]), admin_scoped=True),
]

# Convenience export for approval-policy coverage tests.
GOOGLE_WORKSPACE_TOOL_NAMES = [t.name for t in GOOGLE_WORKSPACE_TOOLS]


async def _resolve_google_email(postgres: Any, user_id: str) -> str:
    # Email-channel senders who aren't Slack members arrive as "email:<addr>"
    # (see channels/email_adapter.py) — the address IS the Google identity.
    if user_id.startswith("email:"):
        addr = user_id.removeprefix("email:")
        if "@" in addr:
            return addr
    identity = await postgres.get_user_identity(user_id)
    email = (identity or {}).get("email")
    if not email:
        raise RuntimeError(
            f"No Google email on file for user {user_id} — cannot execute a "
            "Google Workspace action on their behalf."
        )
    return email


# Tool params that carry a Drive file/folder identity — checked against the
# protected-folders privilege guard before the call executes.
_PRIVILEGE_CHECKED_PARAMS = ("file_id", "document_id", "spreadsheet_id",
                             "folder_id", "parent_folder_id")


def _make_handler(gw_client: GoogleWorkspaceClient, postgres: Any, spec: _ToolSpec,
                  privilege_guard: Any = None):
    """Build a ToolRegistry custom-tool handler for one native Google tool.

    Declares ``user_id`` so ToolRegistry.execute() forwards the caller (see
    registry.py's inspect.signature check). Resolves it to a Google email and
    calls the client as that user. Directory tools act as the workspace admin
    instead of the caller.
    """
    method = getattr(gw_client, spec.method)

    async def handler(user_id: str, **tool_input: Any) -> str:
        try:
            if spec.admin_scoped:
                acting_email = gw_client.admin_email
                if not acting_email:
                    return "The org directory isn't configured (no admin email set)."
            else:
                acting_email = await _resolve_google_email(postgres, user_id)

            # Protected-folder privilege check: Drive/Docs/Sheets calls that
            # target a file or folder are gated per-requester when the target
            # sits inside a folder declared in AGENT7_PROTECTED_FOLDERS.
            # Runs BEFORE the API call, as the requester — on top of
            # Google's own ACLs (reads already impersonate the requester).
            if privilege_guard is not None and getattr(privilege_guard, "is_active", False):
                for param in _PRIVILEGE_CHECKED_PARAMS:
                    target_id = str(tool_input.get(param, "") or "")
                    if target_id:
                        denial = await privilege_guard.check(
                            gw_client, acting_email, target_id
                        )
                        if denial:
                            return denial

            # Agent-initiated outbound email sends from Agent 7's OWN mailbox
            # by default — its honest identity. from_agent=false sends from
            # the requester's account instead (only when they explicitly ask
            # to send as themselves).
            if spec.name == "gmail_send_email":
                from_agent = tool_input.pop("from_agent", True)
                if from_agent and gw_client.agent_email:
                    acting_email = gw_client.agent_email

            # Org-wide calendar access: when a calendar tool targets ANOTHER
            # person's calendar (calendar_id is an email address), act as that
            # calendar's owner via domain-wide delegation. This is what lets
            # "what's on Alex's calendar tomorrow?" work without any
            # per-user sharing setup. Writes to someone else's calendar are
            # still approval-gated by the policy engine before reaching here.
            if spec.name.startswith("calendar_"):
                target = str(tool_input.get("calendar_id", "") or "")
                if "@" in target:
                    acting_email = target
                    tool_input["calendar_id"] = "primary"

            result = await method(acting_email, **tool_input)
        except Exception as e:  # noqa: BLE001 — tool errors become model-visible strings
            logger.warning("Google tool %s failed for %s: %s", spec.name, user_id, e)
            return f"Error: {e}"
        return str(result)

    return handler


def register_google_workspace_tools(
    registry: Any, gw_client: GoogleWorkspaceClient, postgres: Any,
    privilege_guard: Any = None,
) -> list[str]:
    """Register every native Google Workspace tool into the ToolRegistry.

    Returns the registered tool names.
    """
    registered: list[str] = []
    for spec in GOOGLE_WORKSPACE_TOOLS:
        registry.register_custom_tool(
            name=spec.name,
            description=spec.description,
            input_schema=spec.input_schema,
            handler=_make_handler(gw_client, postgres, spec, privilege_guard),
        )
        registered.append(spec.name)
    logger.info("Registered %d native Google Workspace tools", len(registered))
    return registered
