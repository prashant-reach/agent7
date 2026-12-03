"""External-thread tracker — nobody drops a ball with someone outside the company.

Requested 2026-07-21 (Alex, top-3 build). Agent 7 already reads every
mailbox; this job watches the EXTERNAL conversations (VCs, partners,
vendors) and keeps score of who owes whom a reply:

- WAITING ON US: their last mail sat unanswered for >= 3 days -> nudge the
  mailbox owner.
- GONE QUIET: our last mail got no reply for >= 5 days -> suggest a bump.

Runs weekday mornings (10:15 IST, after the daily brief). Deterministic —
direction and age come from message headers, no model in the loop, so it
cannot invent threads. Anti-spam: 72h per-thread cooldown, max 3 threads
per DM, quiet hours + proactive budget respected. Noise (newsletters,
no-reply senders, calendar notifications) is filtered out.
"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import UTC, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

from agent7.utils.proactive_guardrails import is_quiet_hours

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))
WAITING_ON_US_DAYS = 3
GONE_QUIET_DAYS = 5
LOOKBACK_DAYS = 14
_THREAD_COOLDOWN = 72 * 3600
MAX_THREADS_PER_DM = 3

_NOISE_SENDER_RE = re.compile(
    r"no-?reply|notifications?@|mailer-daemon|calendar-notification|"
    r"drive-shares|comments-noreply|billing@|invoice|newsletter|digest@",
    re.IGNORECASE,
)
_NOISE_SUBJECT_RE = re.compile(
    r"^(invitation|accepted|declined|updated invitation|canceled event|"
    r"reminder)[:\s]", re.IGNORECASE,
)


def _addr(value: str) -> str:
    """Extract the bare address from 'Name <a@b.com>'."""
    m = re.search(r"[\w.+-]+@[\w.-]+", value or "")
    return m.group(0).lower() if m else ""


class ExternalThreadsJob:
    def __init__(self, postgres, redis, google_client, domain: str = "example.com",
                 bot_email: str = ""):
        self.postgres = postgres
        self.redis = redis
        self.google = google_client
        self.domain = domain.lower()
        self.bot_email = (bot_email or "").lower()

    async def run(self) -> dict:
        from agent7.tools.mcp_servers.internal_tools import send_proactive_dm

        identities = await self._roster()
        nudges = threads_flagged = 0

        for ident in identities:
            email = ident["email"]
            slack_id = ident["slack_id"]
            try:
                flagged = await self._scan_mailbox(email)
            except Exception:
                logger.exception("external-threads: scan failed for %s", email)
                continue
            if not flagged:
                continue

            # Cooldown filter + cap
            fresh = []
            for f in flagged:
                key = f"extthread:{slack_id}:{f['thread_id']}"
                if not await self.redis.cache_get(key):
                    fresh.append(f)
            fresh = fresh[:MAX_THREADS_PER_DM]
            if not fresh:
                continue
            threads_flagged += len(fresh)

            if is_quiet_hours():
                continue
            if not await self.redis.can_send_proactive_message(
                slack_id, daily_limit=2, family="external_threads",
                family_cooldown_seconds=20 * 3600,
            ):
                continue

            text = self._format_dm(fresh)
            result = await send_proactive_dm(slack_id, text)
            if result.get("ok") or result.get("channel"):
                nudges += 1
                for f in fresh:
                    await self.redis.cache_set(
                        f"extthread:{slack_id}:{f['thread_id']}", "nudged",
                        ttl=_THREAD_COOLDOWN,
                    )
                await self.redis.record_proactive_message_sent(
                    slack_id, family="external_threads",
                    family_cooldown_seconds=20 * 3600,
                )
                await self.postgres.log_proactive_message(
                    message_id=str(uuid.uuid4()),
                    user_id=slack_id,
                    message_type="external_thread_nudge",
                    channel_id=result.get("channel", ""),
                    content_summary=text[:200],
                )

        logger.info("External threads: %d flagged, %d nudge DMs", threads_flagged, nudges)
        return {"threads_flagged": threads_flagged, "nudges_sent": nudges}

    async def _scan_mailbox(self, user_email: str) -> list[dict]:
        """Group recent mail by thread; classify threads with an external
        counterpart by who spoke last and how long ago."""
        result = await self.google.gmail_fetch_emails(
            user_email,
            query=(f"newer_than:{LOOKBACK_DAYS}d -category:promotions "
                   "-category:social -category:forums"),
            max_results=40,
        )
        threads: dict[str, list[dict]] = {}
        for msg in result.get("messages", []):
            tid = msg.get("threadId")
            if tid:
                threads.setdefault(tid, []).append(msg)

        now = datetime.now(UTC)
        flagged = []
        for tid, msgs in threads.items():
            parsed = []
            for m in msgs:
                try:
                    when = parsedate_to_datetime(m.get("date", ""))
                    if when.tzinfo is None:
                        when = when.replace(tzinfo=UTC)
                except (TypeError, ValueError):
                    continue
                parsed.append((when, m))
            if not parsed:
                continue
            parsed.sort(key=lambda p: p[0])
            last_when, last = parsed[-1]

            sender = _addr(last.get("from", ""))
            subject = last.get("subject", "")
            if not sender or _NOISE_SENDER_RE.search(last.get("from", "")):
                continue
            if _NOISE_SUBJECT_RE.match(subject or ""):
                continue

            participants = {
                _addr(p)
                for m in msgs
                for p in re.split(r"[,;]", str(m.get("from", "")) + "," + str(m.get("to", "")))
                if _addr(p)
            }
            external = {
                p for p in participants
                if not p.endswith("@" + self.domain) and p != self.bot_email
                and not _NOISE_SENDER_RE.search(p)
            }
            if not external:
                continue

            age_days = (now - last_when.astimezone(UTC)).days
            entry = {
                "thread_id": tid,
                "subject": subject or "(no subject)",
                "counterpart": sorted(external)[0],
                "age_days": age_days,
            }
            if not sender.endswith("@" + self.domain):
                if age_days >= WAITING_ON_US_DAYS:
                    flagged.append({**entry, "kind": "waiting_on_us"})
            elif age_days >= GONE_QUIET_DAYS:
                flagged.append({**entry, "kind": "gone_quiet"})
        # Most urgent first: owed replies before bumps, oldest first.
        flagged.sort(key=lambda f: (f["kind"] != "waiting_on_us", -f["age_days"]))
        return flagged

    @staticmethod
    def _format_dm(items: list[dict]) -> str:
        """Deterministic wording — direction and age are facts, not prose."""
        owed = [f for f in items if f["kind"] == "waiting_on_us"]
        quiet = [f for f in items if f["kind"] == "gone_quiet"]
        lines = []
        if owed:
            lines.append("*Waiting on you* (external mail unanswered):")
            lines.extend(
                f"- *{f['subject'][:60]}* — {f['counterpart']} wrote {f['age_days']}d ago"
                for f in owed
            )
        if quiet:
            if lines:
                lines.append("")
            lines.append("*Gone quiet* (no reply to your last mail):")
            lines.extend(
                f"- *{f['subject'][:60]}* — {f['counterpart']}, your mail "
                f"{f['age_days']}d ago. Want me to draft a bump?"
                for f in quiet
            )
        return "\n".join(lines)

    async def _roster(self) -> list[dict]:
        try:
            identities = await self.postgres.get_all_user_identities()
        except Exception:
            return []
        out = []
        for i in identities:
            email = str(i.get("email", "")).lower()
            if email.endswith("@" + self.domain) and email != self.bot_email and i.get("slack_id"):
                out.append({"email": email, "slack_id": i["slack_id"]})
        return out
