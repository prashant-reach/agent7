"""tl;dv sync — meeting transcripts → MoM in #meeting-notes + org context.

Runs every 10 minutes. Polls the tl;dv API for newly recorded meetings
(polling, not webhooks: agent7 has no public endpoint — see
tools/tldv_client.py). For each new meeting with a ready transcript:

1. Generate a structured MoM and post it to the meeting-notes channel
   (skipped if the post-meeting job already posted one for this meeting —
   shared Redis fingerprint keeps the channel to ONE MoM per meeting).
2. Extract action items / decisions / topics (granola_sync-style) and store
   them: action items into Postgres (Slack-id resolved), decisions into the
   decision log, a summary into org memory — so Agent 7 keeps context from
   every recorded meeting.

Transcripts that aren't ready yet are retried on the next tick (no
processed-marker until we actually got text). No API key = clean no-op.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta, timezone

from agent7.consolidation.jobs.granola_sync import GRANOLA_EXTRACTION_PROMPT, GranolaSyncJob
from agent7.engine.agent import Agent7Engine
from agent7.org import ORG_NAME
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore
from agent7.tools.tldv_client import TldvClient
from agent7.utils.proactive_guardrails import (
    mom_channel_fingerprint,
    parse_datetime_like,
)

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))
LOOKBACK_HOURS = 48
_PROCESSED_TTL = 86400 * 30
_TRANSCRIPT_MIN_CHARS = 200

# Richer than the post-meeting DM prompt: with a full recording transcript
# in hand, the channel MoM should read like real minutes — substance per
# topic, positions taken, numbers quoted — not a 5-line teaser
# (user feedback 2026-07-22: "the MoM are not detailed and enriched").
DETAILED_MOM_PROMPT = """You are Agent 7, Chief of Staff at __ORG_NAME__. You have
the full transcript of a recorded meeting. Write proper, detailed Minutes
of Meeting in Slack mrkdwn.

Structure (skip any section with nothing real in it):
*{meeting_name}* — {date}
_Attendees:_ {attendees}

*Context*
One or two lines: what this meeting was and why it happened.

*Discussion*
Group by topic. For each topic: a *bold topic label*, then 2-4 tight
bullets capturing the SUBSTANCE — positions people took, numbers and
dates quoted, concerns raised, alternatives considered. Use names.

*Decisions*
- Each decision on one line, with who made/backed it.
- If none: "No formal decisions — discussion only."

*Action Items*
- [name]: what they committed to (by [date] if mentioned)

*Open Questions / Risks*
- Unresolved points someone should own.

*Next Steps*
One or two lines on what happens next.

Rules:
- ONLY what is in the transcript. Never invent or embellish.
- Keep specific numbers, amounts, dates, and commitments exactly as stated.
- Names and key terms in *bold*. No emojis. No exclamation marks.
- Detailed but dense — every bullet earns its place. No filler phrases.

Return just the MoM text.""".replace("__ORG_NAME__", ORG_NAME)


class TldvSyncJob:
    """Ingests tl;dv recordings: MoM to channel + structured knowledge."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        agent_engine: Agent7Engine,
        tldv_client: TldvClient,
        memory_store=None,
        mom_slack_channel: str = "",
        mom_approver_email: str = "",
    ):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine
        self.tldv = tldv_client
        self.memory = memory_store
        self.mom_slack_channel = mom_slack_channel
        # When set, channel MoMs are queued and DM'd to this person for
        # approval instead of posted directly (Alex's 2026-07-21 ask:
        # every MoM needs his sign-off before it hits the channel).
        self.mom_approver_email = (mom_approver_email or "").strip().lower()

    async def run(self) -> dict:
        if not self.tldv.is_configured:
            return {"error": "not_configured", "meetings_processed": 0}

        from_iso = (
            datetime.now(UTC) - timedelta(hours=LOOKBACK_HOURS)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        meetings = await self.tldv.list_meetings(from_iso=from_iso)
        processed = moms_posted = items_extracted = 0

        for meeting in meetings:
            mid = meeting["id"]
            cache_key = f"tldv:processed:{mid}"
            if await self.redis.cache_get(cache_key):
                continue
            try:
                transcript = await self.tldv.get_transcript_text(mid)
                if transcript == "__forbidden__":
                    # Organized by a Free-plan tl;dv user — the API will
                    # never serve this transcript. Mark and move on.
                    logger.warning(
                        "tl;dv: '%s' organized by a Free-plan user — transcript "
                        "inaccessible via API (upgrade that seat to fix)",
                        meeting.get("name", mid),
                    )
                    await self.redis.cache_set(cache_key, "free_user_blocked",
                                               ttl=_PROCESSED_TTL)
                    continue
                if len(transcript) < _TRANSCRIPT_MIN_CHARS:
                    # Still processing (or an empty recording) — retry next
                    # tick; only very old meetings get given up on.
                    happened = parse_datetime_like(meeting.get("happened_at"))
                    if happened and datetime.now(UTC) - happened.astimezone(
                        UTC
                    ) > timedelta(hours=24):
                        await self.redis.cache_set(cache_key, "no_transcript", ttl=_PROCESSED_TTL)
                    continue

                posted, extracted = await self._process_meeting(meeting, transcript)
                moms_posted += int(posted)
                items_extracted += extracted
                await self.redis.cache_set(cache_key, "done", ttl=_PROCESSED_TTL)
                processed += 1
            except Exception:
                logger.exception("tl;dv sync failed for meeting %s", mid)

        if processed:
            await self.postgres.update_sync_state(
                "system", "tldv", cursor="", items_synced=processed,
            )
        logger.info(
            "tl;dv sync: %d meetings processed, %d MoMs posted, %d action items",
            processed, moms_posted, items_extracted,
        )
        return {
            "meetings_processed": processed,
            "moms_posted": moms_posted,
            "items_extracted": items_extracted,
        }

    async def _deliver_channel_mom(
        self, title: str, condensed: str, fingerprint: str,
    ) -> bool:
        """Queue the MoM for approval (DM to the approver) when an approver
        is configured; post directly only when approval is not set up."""
        from agent7.tools.mcp_servers.internal_tools import (
            send_proactive_dm,
            slack_send_message,
        )

        approver_slack = ""
        if self.mom_approver_email:
            from agent7.utils.slack_identity import resolve_to_slack_id

            approver_slack = await resolve_to_slack_id(
                self.postgres, self.mom_approver_email,
            )
            if not approver_slack:
                # An approver IS configured but unreachable — HOLD the MoM,
                # never bypass the gate (live 2026-07-22: hello@ is a
                # calendar alias with no Slack account, and the old fallback
                # posted the OWLED MoM straight to the channel).
                from agent7.tools.mom_approval import queue_mom_for_approval

                mom_id = await queue_mom_for_approval(
                    self.redis, title=title, channel=self.mom_slack_channel,
                    text=condensed, fingerprint=fingerprint,
                )
                logger.warning(
                    "MoM approver %r does not resolve to a Slack identity — "
                    "MoM for '%s' HELD in the approval queue (%s), not posted",
                    self.mom_approver_email, title, mom_id,
                )
                return True

        if approver_slack:
            from agent7.tools.mom_approval import queue_mom_for_approval

            mom_id = await queue_mom_for_approval(
                self.redis, title=title, channel=self.mom_slack_channel,
                text=condensed, fingerprint=fingerprint,
            )
            await send_proactive_dm(
                approver_slack,
                (f"MoM ready for *{title}* — reply *post it* to publish to "
                 f"<#{self.mom_slack_channel}>, or *drop it*. (id {mom_id})\n\n"
                 f"{condensed}"),
            )
            logger.info("tl;dv MoM queued for approval (%s): '%s'", mom_id, title)
            return True

        result = await slack_send_message(channel=self.mom_slack_channel, text=condensed)
        if result.get("ok") or result.get("ts"):
            await self.redis.cache_set(
                f"mom_channel_posted:{fingerprint}", "tldv", ttl=86400 * 3,
            )
            logger.info("tl;dv MoM posted to %s for '%s'", self.mom_slack_channel, title)
            return True
        logger.warning("tl;dv MoM channel post failed for '%s': %s",
                       title, result.get("error", "unknown"))
        return False

    async def _process_meeting(self, meeting: dict, transcript: str) -> tuple[bool, int]:
        title = meeting.get("name") or "Untitled meeting"
        happened = parse_datetime_like(meeting.get("happened_at"))
        when_ist = (happened or datetime.now(UTC)).astimezone(IST)
        attendees = [
            i.get("name") or i.get("email", "")
            for i in meeting.get("invitees", []) if (i.get("name") or i.get("email"))
        ]

        # ── 1. MoM to the meeting-notes channel (approval-gated) ─────
        posted = False
        if self.mom_slack_channel:
            fingerprint = mom_channel_fingerprint(title, when_ist)
            already = (
                await self.redis.cache_get(f"mom_channel_posted:{fingerprint}")
                or await self.redis.cache_get(f"mom_pending:{fingerprint}")
            )
            if not already:
                prompt = (
                    DETAILED_MOM_PROMPT
                    .replace("{meeting_name}", title)
                    .replace("{date}", when_ist.strftime("%b %d, %Y"))
                    .replace("{attendees}", ", ".join(attendees) or "unknown")
                )
                # Retry transient empties — the model occasionally returns an
                # empty response (stop=None); without a retry that produced a
                # blank MoM (2026-07-27). Never deliver an empty/degenerate MoM.
                mom_text = ""
                for _attempt in range(2):
                    mom_text = (await self.agent.run_agentic_loop(
                        system_prompt=prompt,
                        messages=[{"role": "user",
                                   "content": f"Transcript (via tl;dv):\n{transcript[:24000]}"}],
                        tool_schemas=[],
                        max_iterations=1,
                        user_id="system",
                    )).text
                    if mom_text and len(mom_text.strip()) > 40:
                        break
                if mom_text and len(mom_text.strip()) > 40:
                    # Store the FULL MoM — long ones thread across messages at
                    # post time (post_pending_mom / _deliver_channel_mom),
                    # never truncated (user complaint 2026-07-23).
                    posted = await self._deliver_channel_mom(
                        title, mom_text.strip(), fingerprint,
                    )
                else:
                    logger.warning(
                        "tl;dv: MoM generation returned empty for '%s' — skipping "
                        "MoM (will retry next tick)", title,
                    )

        # ── 2. Structured extraction → tasks / decisions / memory ────
        extraction_text = (await self.agent.run_agentic_loop(
            system_prompt=GRANOLA_EXTRACTION_PROMPT,
            messages=[{"role": "user", "content": (
                f"Meeting: {title}\nDate: {when_ist.strftime('%Y-%m-%d')}\n"
                f"Attendees: {', '.join(attendees)}\n\n{transcript[:15000]}"
            )}],
            tool_schemas=[],
            max_iterations=1,
            user_id="system",
        )).text
        extraction = GranolaSyncJob._parse_json(extraction_text) or {}

        items_extracted = 0
        for item in extraction.get("action_items", []):
            description = (item.get("description") or "").strip()
            if len(description) < 10:
                continue
            assignee = (item.get("assignee") or "unknown").strip() or "unknown"
            owner = await self.postgres.resolve_name_to_slack_id(assignee) or assignee
            due_date = None
            if item.get("due_date"):
                try:
                    due_date = datetime.fromisoformat(item["due_date"])
                except (ValueError, TypeError):
                    pass
            await self.postgres.save_action_item({
                "item_id": str(uuid.uuid4()),
                "user_id": owner,
                "assignee_name": assignee,
                "assigned_by": meeting.get("organizer_name") or "meeting",
                "description": description,
                "source_type": "tldv",
                "source_id": meeting["id"],
                "due_date": due_date,
                "confidence": item.get("confidence", 0.7),
                "extracted_text": description,
            })
            items_extracted += 1

        for dec in extraction.get("decisions", []):
            decision = (dec.get("decision") or "").strip()
            if len(decision) < 10:
                continue
            try:
                await self.postgres.save_decision(
                    f"tldv_{meeting['id']}_{uuid.uuid4().hex[:8]}",
                    {
                        "summary": decision,
                        "context": f"{title} ({when_ist.strftime('%b %d')}): "
                                   f"{(dec.get('context') or '').strip()}",
                        "decided_by": dec.get("participants") or [],
                        "source_type": "tldv",
                        "source_id": meeting["id"],
                        "topics": extraction.get("key_topics", []),
                        "confidence": 0.8,
                        "decided_at": when_ist,
                    },
                )
            except Exception:
                logger.exception("tl;dv sync: could not save decision for %s", meeting["id"])

        if self.memory and self.memory.is_available:
            summary = extraction.get("summary") or f"Meeting: {title}"
            topics = extraction.get("key_topics", [])
            await self.memory.upsert_source_memory(
                external_key=f"tldv:{meeting['id']}",
                scope="org",
                content=(
                    f"Meeting '{title}' on {when_ist.strftime('%Y-%m-%d')}"
                    f" (attendees: {', '.join(attendees) or 'unknown'}): {summary}"
                    + (f"\nTopics: {', '.join(topics)}" if topics else "")
                ),
                memory_type="org_knowledge",
                metadata={
                    "source": "tldv",
                    "meeting_id": meeting["id"],
                    "title": title,
                    "topics": topics,
                },
                write_policy="best_effort",
            )

        return posted, items_extracted
