"""Calendar auto-invite — adds the founder's address to every real meeting.

Requested 2026-07-21 (Alex): hello@example.com must be on every
workspace meeting invite, no matter who created it — EXCEPT meetings where
the only internal participant is on the solo-exempt list (Sam's solo
external calls stay private).

Every 30 minutes, sweeps the next 7 days of every workspace user's calendar
(domain-wide delegation) and silently (sendUpdates=none — no notification
spam) patches the invite in. Scope guard: only events with at least one
OTHER attendee count as meetings — personal blocks/reminders are left
alone. Acting user is the organizer when they're in-domain (always allowed
to add guests), else the calendar owner (allowed unless the organizer
disabled guests-can-invite-others).
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

logger = logging.getLogger(__name__)

WINDOW_DAYS = 7
_MARKER_TTL = 86400 * 14


class CalendarAutoInviteJob:
    def __init__(
        self,
        postgres,
        redis,
        google_client,
        invite_email: str = "",
        solo_exempt: str = "",
        bot_email: str = "",
    ):
        self.postgres = postgres
        self.redis = redis
        self.google = google_client
        self.invite_email = (invite_email or "").strip().lower()
        self.solo_exempt = {
            e.strip().lower() for e in (solo_exempt or "").split(",") if e.strip()
        }
        self.bot_email = (bot_email or "").strip().lower()
        self.domain = self.invite_email.split("@")[-1] if "@" in self.invite_email else ""

    async def run(self) -> dict:
        if not self.invite_email or not self.domain:
            return {"error": "not_configured", "events_updated": 0}

        emails = await self._roster_emails()
        now = datetime.now(UTC)
        time_min = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        time_max = (now + timedelta(days=WINDOW_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")

        scanned = updated = 0
        for user_email in emails:
            try:
                result = await self.google.calendar_find_events(
                    user_email, time_min=time_min, time_max=time_max, max_results=50,
                )
            except Exception:
                logger.debug("auto-invite: calendar read failed for %s", user_email)
                continue
            for event in result.get("events", []):
                scanned += 1
                try:
                    updated += int(await self._maybe_invite(user_email, event))
                except Exception:
                    logger.exception(
                        "auto-invite failed for event %s", event.get("id"),
                    )

        logger.info("Calendar auto-invite: %d events scanned, %d updated", scanned, updated)
        return {"events_scanned": scanned, "events_updated": updated}

    async def _maybe_invite(self, owner_email: str, event: dict) -> bool:
        event_id = str(event.get("id") or "")
        if not event_id or event.get("status") == "cancelled":
            return False
        marker = f"autoinvite:{event_id}"
        if await self.redis.cache_get(marker):
            return False

        attendees = event.get("attendees", []) or []
        attendee_emails = {
            str(a.get("email", "")).lower() for a in attendees if a.get("email")
        }
        organizer = str((event.get("organizer") or {}).get("email", "")).lower()
        everyone = attendee_emails | ({organizer} if organizer else set()) | {owner_email.lower()}
        everyone.discard("")

        # Personal blocks / reminders (nobody else invited) are not meetings.
        if len(everyone - {owner_email.lower()}) == 0:
            await self.redis.cache_set(marker, "solo_block", ttl=_MARKER_TTL)
            return False

        if self.invite_email in everyone:
            await self.redis.cache_set(marker, "already_present", ttl=_MARKER_TTL)
            return False

        internal = {
            e for e in everyone
            if e.endswith("@" + self.domain)
            and e not in (self.invite_email, self.bot_email)
        }
        if not internal:
            await self.redis.cache_set(marker, "no_internal", ttl=_MARKER_TTL)
            return False
        # The carve-out: solo-exempt person is the ONLY internal participant.
        if internal <= self.solo_exempt:
            await self.redis.cache_set(marker, "solo_exempt", ttl=_MARKER_TTL)
            return False

        acting = organizer if organizer.endswith("@" + self.domain) else owner_email
        try:
            result = await self.google.calendar_add_attendees(
                acting, event_id, [self.invite_email],
            )
        except Exception:
            if acting != owner_email:
                # Organizer copy failed — retry via the owner's attendee copy.
                result = await self.google.calendar_add_attendees(
                    owner_email, event_id, [self.invite_email],
                )
            else:
                raise
        await self.redis.cache_set(marker, result.get("status", "done"), ttl=_MARKER_TTL)
        if result.get("status") == "updated":
            logger.info(
                "auto-invite: added %s to '%s' (%s)",
                self.invite_email, event.get("summary", "?"), event_id,
            )
            return True
        return False

    async def _roster_emails(self) -> list[str]:
        try:
            identities = await self.postgres.get_all_user_identities()
        except Exception:
            logger.debug("auto-invite: could not load roster")
            return []
        return sorted({
            str(i.get("email", "")).lower()
            for i in identities
            if str(i.get("email", "")).lower().endswith("@" + self.domain)
            and str(i.get("email", "")).lower() not in (self.bot_email,)
        })
