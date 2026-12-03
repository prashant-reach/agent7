
from agent7.org import ORG_NAME

"""Post-meeting MoM (Minutes of Meeting) — automatically generates and sends meeting summaries.

Runs every 10 minutes. After meetings with 2+ attendees end, searches Google Drive for
Gemini-generated transcripts and meeting notes (the native Google Meet + Gemini output),
then generates a structured MoM via Claude and DMs it to the organizer.
Falls back to Granola, then to asking about follow-ups if nothing is found.

Window: meetings that ended 15-75 minutes ago (15 min minimum gives Gemini time to finish).
"""

import logging
import re
import uuid
from datetime import UTC, datetime, timedelta, timezone

from agent7.engine.agent import Agent7Engine
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore
from agent7.tools.registry import ToolRegistry
from agent7.utils.identity_resolver import IdentityResolver
from agent7.utils.proactive_guardrails import (
    is_quiet_hours,
    looks_like_meeting_only_item,
    parse_datetime_like,
)

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))
POST_MEETING_FALLBACK_DAILY_LIMIT = 2
POST_MEETING_FALLBACK_FAMILY_COOLDOWN_SECONDS = 18 * 3600

MOM_PROMPT = """You are Agent 7, Chief of Staff at __ORG_NAME__. A meeting just ended and you have access to the transcript or notes.

Write a clean, structured Minutes of Meeting (MoM) in Slack mrkdwn format.

Use this structure:
*{meeting_name}* — {date}
_Attendees:_ {attendees}

*Key Decisions*
- [decision 1]
- [decision 2]

*Action Items*
- [name]: [what they need to do] (by [date if mentioned])

*Next Steps*
[1-2 sentences on what happens next]

Rules:
- Be factual. Only include what's in the transcript.
- Keep action items specific: who, what, when.
- If no decisions were made, write "No formal decisions — discussion only."
- If no action items, write "No action items captured."
- Skip sections that don't apply rather than writing "N/A."
- No emojis. No exclamation marks.
- *bold* for names and key terms.
- Keep it tight. Busy people will scan this.

Return just the MoM text.""".replace("__ORG_NAME__", ORG_NAME)

FALLBACK_PROMPT = """You are Agent 7, Chief of Staff at __ORG_NAME__. A meeting just ended and no transcript was found.

Write a very brief message (1-2 sentences) asking if there are any action items or decisions to track.

Rules:
- Mention the meeting name and who was in it.
- Be casual, like a colleague.
- No emojis. No exclamation marks.
- *bold* for names.
- Never say the user missed, skipped, or needs to reschedule the meeting unless the data explicitly says that.
- Calendar timing alone is not proof of attendance.

Examples:
- "Your meeting with *Jake* and *Sarah* just wrapped up. Any action items or decisions to track?"
- "The product roadmap review ended 30 min ago. Should I capture any follow-ups?"

Return just the message text.""".replace("__ORG_NAME__", ORG_NAME)


class PostMeetingFollowupJob:
    """Generates and sends MoMs after meetings end."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        agent_engine: Agent7Engine,
        tool_registry: ToolRegistry,
        identity_resolver: IdentityResolver | None = None,
        mom_slack_channel: str = "",
        tldv_client=None,
        mom_approver_email: str = "",
    ):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine
        self.tools = tool_registry
        self.resolver = identity_resolver
        # Dedicated channel that receives a condensed MoM after every meeting
        # (e.g. "#meeting-notes"). Empty disables channel posting.
        self.mom_slack_channel = mom_slack_channel
        # TldvClient — highest-quality transcript source when tl;dv recorded
        # the meeting. None/unconfigured falls through to Gemini/Granola.
        self.tldv = tldv_client
        # When set, the CHANNEL MoM is queued for this person's approval
        # instead of posted directly (attendee DMs/email are not gated).
        self.mom_approver_email = (mom_approver_email or "").strip().lower()

    async def run(self) -> dict:
        """Check recently-ended meetings, generate MoMs, and send them."""
        from agent7.tools.mcp_servers.internal_tools import send_proactive_dm

        followups_sent = 0

        connected_users = await self._get_calendar_users()
        if not connected_users:
            return {"followups_sent": 0, "note": "no calendar connections"}

        for user_id in connected_users:
            try:
                timezone_name = await self._timezone_for_user(user_id)
                events = await self._get_recently_ended_events(user_id)
                for event in events[:3]:
                    event_id = event.get("event_id", "")
                    attendees = event.get("attendees", [])
                    summary = event.get("summary", "Untitled")

                    # Skip solo events
                    if len(attendees) < 2:
                        continue

                    # Dedup: one MoM per event per day
                    cache_key = f"post_meeting:{user_id}:{event_id or summary}"
                    if await self.redis.cache_get(cache_key):
                        continue

                    # --- Step 1: Try to find a transcript ---
                    transcript = await self._find_transcript(user_id, event)

                    if transcript:
                        if not await self.redis.can_send_proactive_message(
                            user_id,
                            daily_limit=3,
                        ):
                            break
                        # Generate a full MoM
                        now_ist = datetime.now(IST)
                        date_str = now_ist.strftime("%b %d, %Y")
                        attendee_names = ", ".join(f"*{a}*" for a in attendees[:8])

                        context = (
                            f"Meeting: {summary}\n"
                            f"Date: {date_str}\n"
                            f"Attendees: {', '.join(attendees[:8])}\n\n"
                            f"Transcript/Notes:\n{transcript[:4000]}"
                        )

                        prompt = MOM_PROMPT.replace("{meeting_name}", summary).replace(
                            "{date}", date_str
                        ).replace("{attendees}", attendee_names)

                        msg = (await self.agent.run_agentic_loop(
                            system_prompt=prompt,
                            messages=[{"role": "user", "content": context}],
                            tool_schemas=[],
                            max_iterations=1,
                            user_id=user_id,
                        )).text
                        msg_type = "mom"
                    else:
                        if is_quiet_hours(timezone_name=timezone_name):
                            logger.info(
                                "Post-meeting followup: skipping low-confidence fallback for '%s' during quiet hours",
                                summary,
                            )
                            continue
                        if not await self.redis.can_send_proactive_message(
                            user_id,
                            daily_limit=POST_MEETING_FALLBACK_DAILY_LIMIT,
                            family="post_meeting_followup",
                            family_cooldown_seconds=POST_MEETING_FALLBACK_FAMILY_COOLDOWN_SECONDS,
                        ):
                            logger.info(
                                "Post-meeting followup: follow-up budget/cooldown reached for %s",
                                user_id,
                            )
                            continue
                        # Low-confidence fallback: use deterministic phrasing so
                        # we never invent attendance or reschedule issues.
                        msg = self._build_safe_followup_message(event)
                        msg_type = "post_meeting_followup"

                    if not msg or len(msg.strip()) < 10:
                        continue

                    sent = await self._distribute_mom(
                        organizer_id=user_id,
                        event=event,
                        mom_text=msg.strip(),
                        msg_type=msg_type,
                        send_proactive_dm=send_proactive_dm,
                    )
                    if sent:
                        await self.redis.record_proactive_message_sent(
                            user_id,
                            family="post_meeting_followup" if msg_type == "post_meeting_followup" else None,
                            family_cooldown_seconds=(
                                POST_MEETING_FALLBACK_FAMILY_COOLDOWN_SECONDS
                                if msg_type == "post_meeting_followup" else 0
                            ),
                        )
                        if msg_type == "mom":
                            await self._capture_meeting_follow_through(
                                organizer_id=user_id,
                                event=event,
                                mom_text=msg.strip(),
                            )
                        await self.redis.cache_set(cache_key, "sent", ttl=86400)
                        await self.postgres.log_proactive_message(
                            message_id=str(uuid.uuid4()),
                            user_id=user_id,
                            message_type=msg_type,
                            channel_id="multi",
                            content_summary=f"{msg_type}: {summary[:100]}",
                        )
                        followups_sent += 1
                        logger.info(
                            "Post-meeting %s distributed for '%s' (organizer: %s, transcript: %s)",
                            msg_type, summary, user_id, transcript is not None,
                        )
                    else:
                        logger.warning("Post-meeting distribution failed for %s / '%s'", user_id, summary)

            except Exception:
                logger.exception("Post-meeting followup failed for user %s", user_id)

        return {"followups_sent": followups_sent}

    async def _find_transcript(self, user_id: str, event: dict) -> str | None:
        """Find a transcript for this meeting.

        Search order:
        1. tl;dv — the recorder's own transcript (best quality when present)
        2. Google Drive — Gemini-generated "Transcript" docs (Google Meet native)
        3. Google Drive — Gemini-generated "Meeting notes" docs (structured summary)
        4. Granola (fallback if team uses it alongside Google Meet)

        Returns transcript/notes text, or None if nothing found.
        """
        summary = event.get("summary", "")
        attendees = event.get("attendees", [])

        # --- tl;dv recording (if the recorder was in this meeting) ---
        try:
            transcript = await self._find_tldv_transcript(summary)
            if transcript:
                logger.info("Found tl;dv transcript for '%s'", summary)
                return transcript
        except Exception:
            logger.debug("tl;dv transcript search failed for '%s'", summary)

        # --- Primary: Google Drive Gemini transcript ---
        try:
            transcript = await self._find_gemini_transcript(user_id, summary)
            if transcript:
                logger.info("Found Gemini transcript in Drive for '%s'", summary)
                return transcript
        except Exception:
            logger.debug("Drive Gemini transcript search failed for '%s'", summary)

        # --- Secondary: Google Drive Gemini meeting notes ---
        try:
            notes = await self._find_gemini_meeting_notes(user_id, summary)
            if notes:
                logger.info("Found Gemini meeting notes in Drive for '%s'", summary)
                return notes
        except Exception:
            logger.debug("Drive Gemini meeting notes search failed for '%s'", summary)

        # --- Fallback: Granola ---
        try:
            transcript = await self._find_granola_transcript(summary, attendees)
            if transcript:
                logger.info("Found Granola transcript for '%s'", summary)
                return transcript
        except Exception:
            logger.debug("Granola transcript search failed for '%s'", summary)

        return None

    async def _find_tldv_transcript(self, meeting_title: str) -> str | None:
        """Match a recent tl;dv recording to this meeting by title."""
        if not self.tldv or not getattr(self.tldv, "is_configured", False):
            return None
        from agent7.utils.proactive_guardrails import normalize_action_description

        from_iso = (datetime.now(UTC) - timedelta(hours=6)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        wanted = normalize_action_description(meeting_title)
        if not wanted:
            return None
        for meeting in await self.tldv.list_meetings(from_iso=from_iso):
            name = normalize_action_description(meeting.get("name", ""))
            if name and (name == wanted or name in wanted or wanted in name):
                transcript = await self.tldv.get_transcript_text(meeting["id"])
                if len(transcript) > 200:
                    return transcript
        return None

    async def _find_granola_transcript(self, meeting_title: str, attendees: list[str]) -> str | None:
        """Search Granola for recent notes matching this meeting."""
        from agent7.tools.mcp_servers.internal_tools import granola_get_note, granola_list_notes

        # Fetch notes from the last 2 hours
        now = datetime.now(IST)
        two_hours_ago = (now - timedelta(hours=2)).isoformat()

        try:
            notes_result = await granola_list_notes(created_after=two_hours_ago, limit=10)
        except Exception:
            return None

        if not notes_result or isinstance(notes_result, dict) and notes_result.get("error"):
            return None

        notes = notes_result if isinstance(notes_result, list) else notes_result.get("notes", [])
        if not notes:
            return None

        # Find note matching meeting title or attendees
        title_lower = meeting_title.lower()
        attendee_names_lower = {a.lower().split()[0] for a in attendees if a}

        best_note_id = None
        for note in notes[:10]:
            note_title = str(note.get("title", note.get("name", ""))).lower()
            # Match by title keywords
            if title_lower and any(word in note_title for word in title_lower.split() if len(word) > 3):
                best_note_id = note.get("id", note.get("note_id", ""))
                break
            # Match by attendee first names
            note_str = str(note).lower()
            if any(name in note_str for name in attendee_names_lower if len(name) > 2):
                best_note_id = note.get("id", note.get("note_id", ""))
                # Don't break — title match is preferred, keep searching

        if not best_note_id:
            return None

        # Fetch full transcript
        try:
            full_note = await granola_get_note(note_id=best_note_id, include_transcript=True)
            if not full_note or isinstance(full_note, dict) and full_note.get("error"):
                return None

            # Extract transcript text
            if isinstance(full_note, dict):
                transcript = (
                    full_note.get("transcript", "")
                    or full_note.get("content", "")
                    or full_note.get("notes", "")
                    or str(full_note)
                )
            else:
                transcript = str(full_note)

            return transcript.strip() if len(transcript.strip()) > 100 else None
        except Exception:
            return None

    async def _find_gemini_transcript(self, user_id: str, meeting_title: str) -> str | None:
        """Search Google Drive for a Gemini-generated transcript doc.

        Google Meet + Gemini saves transcripts as Google Docs with titles like:
        "Transcript - <Meeting Title>" modified in the last 2 hours.
        The Drive API name-based query is: name contains 'Transcript' and modifiedTime > ...
        """
        two_hours_ago = (datetime.now(UTC) - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Drive API query: Gemini transcripts always have "Transcript" in the title
        drive_query = f"name contains 'Transcript' and modifiedTime > '{two_hours_ago}' and trashed = false"

        return await self._search_and_download_drive_doc(user_id, drive_query, meeting_title)

    async def _find_gemini_meeting_notes(self, user_id: str, meeting_title: str) -> str | None:
        """Search Google Drive for a Gemini-generated meeting notes doc.

        Google Meet + Gemini also saves structured notes as Google Docs with titles like:
        "Meeting notes - <Meeting Title>" or "Notes from <Meeting Title>".
        """
        two_hours_ago = (datetime.now(UTC) - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Try "Meeting notes" first (Gemini's default naming), then "Notes"
        for name_prefix in ("Meeting notes", "Notes from", "Notes"):
            drive_query = (
                f"name contains '{name_prefix}' and "
                f"modifiedTime > '{two_hours_ago}' and trashed = false"
            )
            result = await self._search_and_download_drive_doc(user_id, drive_query, meeting_title)
            if result:
                return result

        return None

    async def _search_and_download_drive_doc(
        self, user_id: str, drive_query: str, meeting_title: str
    ) -> str | None:
        """Run a Drive files.list query and download the best matching doc."""
        result = None

        # List files with the Drive API query string
        try:
            result = await self.tools.execute_tool(
                "drive_list_files",
                {"query": drive_query, "max_results": 10},
                entity_id=user_id,
            )
        except Exception:
            result = None

        if not result:
            return None

        # Pick the file whose title best matches the meeting title
        file_id = self._best_matching_file_id(result, meeting_title)
        if not file_id:
            return None

        return await self._download_drive_file(user_id, file_id)

    async def _download_drive_file(self, user_id: str, file_id: str) -> str | None:
        """Download a Drive file and return its text content."""
        for tool_name in ("drive_download_file", "drive_parse_file"):
            try:
                result = await self.tools.execute_tool(
                    tool_name,
                    {"file_id": file_id},
                    entity_id=user_id,
                )
                if isinstance(result, str) and len(result) > 50:
                    return result
                if isinstance(result, dict):
                    content = result.get("content", result.get("text", result.get("data", "")))
                    if content and len(str(content)) > 50:
                        return str(content)
            except Exception:
                continue
        return None

    @staticmethod
    def _best_matching_file_id(result, meeting_title: str) -> str | None:
        """Pick the Drive file ID that best matches the meeting title.

        Prefers files whose name contains keywords from the meeting title.
        Falls back to the first file in the list (most recently modified).
        """
        if not result:
            return None
        files: list = []
        if isinstance(result, list):
            files = result
        elif isinstance(result, dict):
            files = result.get("files", result.get("items", result.get("data", [])))

        if not files:
            return None

        # Try to find a file whose name contains meeting title keywords
        title_keywords = [w.lower() for w in meeting_title.split() if len(w) > 3]
        for f in files[:10]:
            if not isinstance(f, dict):
                continue
            file_name = str(f.get("name", f.get("title", ""))).lower()
            if any(kw in file_name for kw in title_keywords):
                fid = f.get("id", f.get("file_id", ""))
                if fid:
                    return fid

        # Fall back to first result (most recently modified, per orderBy)
        for f in files[:5]:
            if isinstance(f, dict):
                fid = f.get("id", f.get("file_id", ""))
                if fid:
                    return fid
        return None

    async def _distribute_mom(
        self,
        organizer_id: str,
        event: dict,
        mom_text: str,
        msg_type: str,
        send_proactive_dm,
    ) -> bool:
        """Send MoM to all participants via Slack DM and email.

        Delivery:
        - Email: one email to all attendees using the organizer's Gmail/Google Super account
        - Slack: individual DM to each internal participant whose email resolves to a Slack ID

        Returns True if at least one delivery succeeded.
        """
        summary = event.get("summary", "Untitled")
        attendee_emails: list[str] = event.get("attendee_emails", [])
        now_ist = datetime.now(IST)
        any_sent = False

        # --- Email: send to all attendees as one email ---
        if attendee_emails and msg_type == "mom":
            try:
                subject = f"MoM: {summary} — {now_ist.strftime('%b %d, %Y')}"
                # Convert Slack mrkdwn to plain text for email
                plain_body = mom_text.replace("*", "").replace("_", "")
                to_addresses = ", ".join(attendee_emails[:20])

                try:
                    result = await self.tools.execute_tool(
                        "gmail_send_email",
                        {
                            "to": to_addresses,
                            "subject": subject,
                            "body": plain_body,
                        },
                        entity_id=organizer_id,
                    )
                    if result and not (isinstance(result, dict) and result.get("error")):
                        logger.info("MoM emailed to %d attendees for '%s'", len(attendee_emails), summary)
                        any_sent = True
                except Exception:
                    logger.debug("Email send failed for '%s'", summary)
            except Exception:
                logger.debug("Email distribution failed for '%s'", summary)

        # --- Slack DMs: send to each internal participant ---
        slacked: set[str] = set()

        # Always DM the organizer
        try:
            result = await send_proactive_dm(organizer_id, mom_text)
            if result.get("ok") or result.get("channel"):
                slacked.add(organizer_id)
                any_sent = True
        except Exception:
            logger.debug("Slack DM to organizer %s failed", organizer_id)

        # DM other attendees by resolving their emails → Slack IDs
        if self.resolver and attendee_emails:
            for email in attendee_emails[:15]:
                try:
                    slack_id = await self.resolver.resolve_email(email)
                    if slack_id and slack_id not in slacked:
                        result = await send_proactive_dm(slack_id, mom_text)
                        if result.get("ok") or result.get("channel"):
                            slacked.add(slack_id)
                            any_sent = True
                except Exception:
                    continue

        # --- Dedicated MoM channel: condensed summary for the whole team ---
        # Cross-job dedup: the tl;dv sync may already have posted/queued this
        # meeting's MoM from the recording — one MoM per meeting, ever.
        # Approval gate: when an approver is configured, the channel MoM is
        # queued and DM'd to them instead of posted directly.
        if self.mom_slack_channel and msg_type == "mom":
            try:
                from agent7.utils.proactive_guardrails import mom_channel_fingerprint

                fingerprint = mom_channel_fingerprint(summary, now_ist)
                already = (
                    await self.redis.cache_get(f"mom_channel_posted:{fingerprint}")
                    or await self.redis.cache_get(f"mom_pending:{fingerprint}")
                )
                if already:
                    logger.info(
                        "MoM for '%s' already posted/queued for %s — skipping",
                        summary, self.mom_slack_channel,
                    )
                else:
                    condensed = self._condense_mom(summary, mom_text, now_ist)
                    approver_slack = ""
                    if self.mom_approver_email:
                        from agent7.utils.slack_identity import resolve_to_slack_id

                        approver_slack = await resolve_to_slack_id(
                            self.postgres, self.mom_approver_email,
                        )
                    if self.mom_approver_email:
                        # Approver configured: the MoM is ALWAYS held for
                        # approval — even if the approver identity doesn't
                        # resolve, hold rather than bypass the gate (live
                        # 2026-07-22: unresolvable alias caused a direct post).
                        from agent7.tools.mom_approval import queue_mom_for_approval

                        mom_id = await queue_mom_for_approval(
                            self.redis, title=summary,
                            channel=self.mom_slack_channel,
                            text=condensed, fingerprint=fingerprint,
                        )
                        if approver_slack:
                            await send_proactive_dm(
                                approver_slack,
                                (f"MoM ready for *{summary}* — reply *post it* to "
                                 f"publish to <#{self.mom_slack_channel}>, or "
                                 f"*drop it*. (id {mom_id})\n\n{condensed}"),
                            )
                            logger.info("MoM queued for approval (%s): '%s'", mom_id, summary)
                        else:
                            logger.warning(
                                "MoM approver %r does not resolve to Slack — "
                                "MoM for '%s' HELD in queue (%s), not posted",
                                self.mom_approver_email, summary, mom_id,
                            )
                        any_sent = True
                    else:
                        result = await self.tools.execute_tool(
                            "slack_send_message",
                            {"channel": self.mom_slack_channel, "text": condensed},
                        )
                        if result and "error" not in str(result).lower()[:40]:
                            any_sent = True
                            await self.redis.cache_set(
                                f"mom_channel_posted:{fingerprint}",
                                "post_meeting", ttl=86400 * 3,
                            )
                            logger.info("MoM posted to %s for '%s'", self.mom_slack_channel, summary)
            except Exception:
                logger.debug("MoM channel post failed for '%s'", summary, exc_info=True)

        logger.info(
            "MoM distribution for '%s': emailed=%s, slacked=%d users",
            summary, bool(attendee_emails and msg_type == "mom"), len(slacked),
        )
        return any_sent

    @staticmethod
    def _condense_mom(summary: str, mom_text: str, now_ist: datetime) -> str:
        """A channel-friendly condensed MoM: header + the meat, capped so the
        channel stays scannable. Full MoM still goes out via email/DM."""
        body = mom_text.strip()
        if len(body) > 1500:
            body = body[:1500].rsplit("\n", 1)[0] + "\n_…full notes sent to attendees._"
        return f"*MoM — {summary}* ({now_ist.strftime('%b %d, %I:%M %p')})\n{body}"

    async def _capture_meeting_follow_through(
        self,
        organizer_id: str,
        event: dict,
        mom_text: str,
    ) -> None:
        """Extract decisions and action items from the MoM so follow-through starts immediately."""
        summary = event.get("summary", "Untitled")
        event_id = event.get("event_id", event.get("id", summary))
        attendees = event.get("attendees", [])

        for decision_text in self._extract_decisions_from_mom(mom_text):
            decision_id = f"mom_decision_{uuid.uuid5(uuid.NAMESPACE_URL, f'{event_id}:{decision_text}')}"
            await self.postgres.save_decision(decision_id, {
                "summary": decision_text,
                "context": f"Captured from post-meeting follow-up for {summary}",
                "decided_by": attendees,
                "source_type": "meeting_mom",
                "source_id": event_id,
                "topics": summary.split()[:5],
                "confidence": 0.85,
                "decided_at": datetime.now(IST),
            })

        for action_item in self._extract_action_items_from_mom(mom_text):
            await self.postgres.save_action_item({
                "item_id": str(uuid.uuid4()),
                "user_id": action_item["assignee"],
                "assigned_by": organizer_id,
                "description": action_item["description"],
                "source_type": "meeting_mom",
                "source_id": event_id,
                "source_channel": "slack",
                "due_date": action_item.get("due_date"),
                "confidence": action_item.get("confidence", 0.85),
                "extracted_text": action_item.get("source_text", ""),
            })

    @staticmethod
    def _build_safe_followup_message(event: dict) -> str:
        summary = str(event.get("summary", "your meeting") or "your meeting").strip()
        attendees = [str(a).strip() for a in (event.get("attendees") or []) if str(a).strip()]
        if attendees:
            attendee_names = ", ".join(f"*{name}*" for name in attendees[:3])
            return (
                f"*{summary}* with {attendee_names} ended a little while ago. "
                "If there were decisions or follow-ups from it, I can capture them."
            )
        return (
            f"*{summary}* ended a little while ago. "
            "If there were decisions or follow-ups from it, I can capture them."
        )

    @staticmethod
    def _extract_section_lines(mom_text: str, section_title: str) -> list[str]:
        pattern = re.compile(
            rf"\*{re.escape(section_title)}\*\s*(.*?)(?:\n\*[A-Za-z ].*?\*|\Z)",
            re.DOTALL,
        )
        match = pattern.search(mom_text)
        if not match:
            return []
        block = match.group(1)
        lines = []
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if line.startswith("- "):
                lines.append(line[2:].strip())
        return lines

    @classmethod
    def _extract_decisions_from_mom(cls, mom_text: str) -> list[str]:
        decisions = []
        for line in cls._extract_section_lines(mom_text, "Key Decisions"):
            if line and "discussion only" not in line.lower():
                decisions.append(line)
        return decisions[:6]

    @classmethod
    def _extract_action_items_from_mom(cls, mom_text: str) -> list[dict]:
        items: list[dict] = []
        for line in cls._extract_section_lines(mom_text, "Action Items"):
            if not line or "no action items" in line.lower():
                continue
            assignee = "unknown"
            description = line
            due_date = None

            if ":" in line:
                possible_assignee, remainder = line.split(":", 1)
                if possible_assignee.strip():
                    assignee = possible_assignee.strip("* ").strip()
                    description = remainder.strip()

            due_match = re.search(r"\((?:by|due)\s+([^)]+)\)$", description, re.IGNORECASE)
            if due_match:
                due_raw = due_match.group(1).strip()
                description = re.sub(r"\((?:by|due)\s+([^)]+)\)$", "", description).strip()
                try:
                    due_date = datetime.fromisoformat(due_raw)
                except ValueError:
                    due_date = None

            if len(description) < 10:
                continue
            if looks_like_meeting_only_item(description):
                continue

            items.append({
                "assignee": assignee,
                "description": description,
                "due_date": due_date,
                "confidence": 0.85,
                "source_text": line,
            })
        return items[:8]

    async def _get_recently_ended_events(self, user_id: str) -> list[dict]:
        """Get events that ended 15-75 minutes ago.

        15 min minimum: gives Gemini enough time to finish generating the transcript/notes.
        75 min maximum: don't process very old meetings.
        """
        now = datetime.now(IST)
        window_start = (now - timedelta(minutes=75)).isoformat()
        window_end = (now - timedelta(minutes=15)).isoformat()

        try:
            events_result = await self.tools.execute_tool(
                "calendar_find_events",
                {"time_min": window_start, "time_max": window_end, "max_results": 10},
                entity_id=user_id,
            )
        except Exception:
            return []

        events = self._extract_events(events_result)
        filtered = []
        for event in events:
            if str(event.get("status", "") or "").lower() == "cancelled":
                continue
            if str(event.get("user_response_status", "") or "").lower() == "declined":
                continue

            start_dt = parse_datetime_like(event.get("start"))
            end_dt = parse_datetime_like(event.get("end"))
            if not start_dt or not end_dt:
                continue

            # Skip all-day placeholders that don't carry a real meeting time.
            if end_dt <= start_dt or (
                start_dt.hour == 0 and start_dt.minute == 0
                and end_dt.hour == 0 and end_dt.minute == 0
            ):
                continue

            minutes_since_end = (now - end_dt.astimezone(IST)).total_seconds() / 60
            if 15 <= minutes_since_end <= 75:
                filtered.append(event)

        return filtered

    async def _timezone_for_user(self, slack_id: str) -> str | None:
        if not self.resolver:
            return None
        try:
            user_info = await self.resolver.get_user_info(slack_id)
            if not user_info:
                return None
            timezone_name = str(user_info.get("timezone", "") or "").strip()
            return timezone_name or None
        except Exception:
            return None

    async def _get_calendar_users(self) -> list[str]:
        """Get user IDs from the org roster (domain-wide delegation reaches all)."""
        try:
            identities = await self.tools.postgres.get_all_user_identities()
            return [i["slack_id"] for i in identities if i.get("slack_id")]
        except Exception:
            logger.debug("Could not fetch org roster from Postgres")
        return []

    @staticmethod
    def _extract_events(events_result) -> list[dict]:
        if isinstance(events_result, list):
            raw = events_result
        elif isinstance(events_result, dict):
            raw = events_result.get("items", events_result.get("events", events_result.get("data", [])))
        else:
            return []

        events = []
        for item in raw[:10]:
            if not isinstance(item, dict):
                continue
            start_raw = item.get("start", {})
            start = start_raw.get("dateTime", start_raw.get("date", "")) if isinstance(start_raw, dict) else str(start_raw)
            end_raw = item.get("end", {})
            end = end_raw.get("dateTime", end_raw.get("date", "")) if isinstance(end_raw, dict) else str(end_raw)

            attendees_raw = item.get("attendees", [])
            attendees = []
            attendee_emails = []
            user_response_status = ""
            for a in attendees_raw:
                if isinstance(a, dict):
                    name = a.get("displayName", "") or a.get("email", "")
                    email = a.get("email", "")
                    if name:
                        attendees.append(name)
                    if email and "@" in email:
                        attendee_emails.append(email)
                    if a.get("self"):
                        user_response_status = str(a.get("responseStatus", "") or "")
                else:
                    attendees.append(str(a))

            events.append({
                "summary": item.get("summary", "Untitled"),
                "start": start,
                "end": end,
                "attendees": attendees,
                "attendee_emails": attendee_emails,
                "event_id": item.get("id", ""),
                "description": item.get("description", ""),
                "status": item.get("status", ""),
                "user_response_status": user_response_status,
            })
        return events
