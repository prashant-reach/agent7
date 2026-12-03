"""Calendar sync job — background ingestion of calendar context.

Runs every 4 hours. For each user with an active Google Calendar connection,
fetches upcoming and recent events. Stores meeting patterns, participant
relationships, and upcoming context in the memory store.
"""

import logging
from datetime import UTC, datetime, timedelta

from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore
from agent7.tools.registry import ToolRegistry
from agent7.utils.proactive_guardrails import parse_datetime_like

logger = logging.getLogger(__name__)


class CalendarSyncJob:
    """Syncs Google Calendar for all connected users."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        tool_registry: ToolRegistry,
        memory_store=None,
    ):
        self.postgres = postgres
        self.redis = redis
        self.tools = tool_registry
        self.memory = memory_store

    async def run(self) -> dict:
        """Sync calendars for all connected users."""
        users_processed = 0
        events_synced = 0

        connected_users = await self._get_calendar_users()
        if not connected_users:
            return {"users_processed": 0, "note": "no calendar connections found"}

        for user_id in connected_users:
            try:
                count = await self._sync_user_calendar(user_id)
                events_synced += count
                users_processed += 1
            except Exception:
                logger.exception("Calendar sync failed for user %s", user_id)
                await self.postgres.update_sync_state(user_id, "calendar", errors=1)

        return {"users_processed": users_processed, "events_synced": events_synced}

    async def _get_calendar_users(self) -> list[str]:
        """Get user IDs from the org roster (domain-wide delegation reaches all)."""
        try:
            identities = await self.tools.postgres.get_all_user_identities()
            return [i["slack_id"] for i in identities if i.get("slack_id")]
        except Exception:
            logger.debug("Could not fetch org roster from Postgres")
        return []

    async def _sync_user_calendar(self, user_id: str) -> int:
        """Sync one user's calendar and return count of events processed."""
        now_utc = datetime.now(UTC)
        time_min = (now_utc - timedelta(days=2)).isoformat()
        time_max = (now_utc + timedelta(days=7)).isoformat()

        # Fetch events via native Calendar tool
        try:
            events_result = await self.tools.execute_tool(
                "calendar_find_events",
                {"time_min": time_min, "time_max": time_max, "max_results": 50},
                entity_id=user_id,
            )
        except Exception:
            logger.debug("Calendar find_events failed for %s", user_id)
            return 0

        if not events_result or isinstance(events_result, dict) and events_result.get("error"):
            return 0

        events = self._extract_events(events_result)
        if not events:
            await self.postgres.update_sync_state(user_id, "calendar", items_synced=0)
            return 0

        # Store only durable meeting context in the memory store.
        # Routine upcoming events stay in operational state, not long-term memory.
        if self.memory and self.memory.is_available:
            for event in events[:20]:
                summary = event.get("summary", "Untitled")
                start = event.get("start", "")
                event_id = event.get("event_id", "")

                # Skip past events — they'll already be in the memory store
                # from a prior sync and re-writing them wastes embedding calls
                start_dt = parse_datetime_like(start, default_tz=UTC)
                if start_dt and start_dt.astimezone(UTC) < now_utc:
                    continue

                # Skip events without a title (all-day placeholders etc)
                if not summary or summary == "Untitled":
                    continue

                if not event_id or not self._should_persist_event(event):
                    continue

                attendees = event.get("attendees", [])
                attendee_names = ", ".join(attendees[:5]) if attendees else "no attendees listed"

                content = (
                    f"Meeting context: {summary} at {start}. "
                    f"Attendees: {attendee_names}."
                )
                if event.get("description"):
                    content += f" Notes: {event['description'][:400]}"

                await self.memory.upsert_source_memory(
                    external_key=f"calendar:{user_id}:{event_id}",
                    scope="user",
                    user_id=user_id,
                    content=content,
                    memory_type="semantic_memory",
                    metadata={
                        "source": "calendar",
                        "event_id": event_id,
                        "event_summary": summary,
                        "event_start": start,
                        "attendees": attendees[:10],
                        "has_description": bool(event.get("description")),
                    },
                    write_policy="best_effort",
                )

        await self.postgres.update_sync_state(
            user_id, "calendar",
            cursor=now_utc.isoformat(),
            items_synced=len(events),
        )

        return len(events)

    @staticmethod
    def _extract_events(events_result) -> list[dict]:
        """Normalize event results into a list of dicts."""
        if isinstance(events_result, list):
            raw = events_result
        elif isinstance(events_result, dict):
            raw = events_result.get("items", events_result.get("events", events_result.get("data", [])))
        else:
            return []

        events = []
        for item in raw[:50]:
            if not isinstance(item, dict):
                continue
            start_raw = item.get("start", {})
            start = start_raw.get("dateTime", start_raw.get("date", "")) if isinstance(start_raw, dict) else str(start_raw)
            end_raw = item.get("end", {})
            end = end_raw.get("dateTime", end_raw.get("date", "")) if isinstance(end_raw, dict) else str(end_raw)

            attendees_raw = item.get("attendees", [])
            attendees = []
            user_response_status = ""
            for a in attendees_raw:
                if isinstance(a, dict):
                    attendee_name = a.get("displayName", a.get("email", ""))
                    if attendee_name:
                        attendees.append(attendee_name)
                    if a.get("self"):
                        user_response_status = str(a.get("responseStatus", "") or "")
                else:
                    attendee_name = str(a or "").strip()
                    if attendee_name:
                        attendees.append(attendee_name)

            events.append({
                "summary": item.get("summary", "Untitled"),
                "start": start,
                "end": end,
                "attendees": attendees,
                "description": item.get("description", ""),
                "event_id": item.get("id", ""),
                "status": item.get("status", ""),
                "user_response_status": user_response_status,
            })
        return events

    @staticmethod
    def _should_persist_event(event: dict) -> bool:
        """Keep only durable meeting context, not routine calendar noise."""
        if str(event.get("status", "") or "").lower() == "cancelled":
            return False
        if str(event.get("user_response_status", "") or "").lower() == "declined":
            return False

        summary = str(event.get("summary", "") or "").lower()
        description = str(event.get("description", "") or "").strip()
        attendees = [a for a in (event.get("attendees") or []) if a]
        start_dt = parse_datetime_like(event.get("start"), default_tz=UTC)
        end_dt = parse_datetime_like(event.get("end"), default_tz=UTC)

        if not start_dt or not end_dt or end_dt <= start_dt:
            return False
        if start_dt.hour == 0 and start_dt.minute == 0 and end_dt.hour == 0 and end_dt.minute == 0:
            return False

        if len(description) >= 40:
            return True
        if len(attendees) >= 2:
            return True
        return any(
            marker in summary
            for marker in ("1:1", "review", "planning", "retro", "sync", "standup")
        ) and bool(attendees)
