"""Email triage job — polls Agent 7's own mailbox and triages new threads.

Every few minutes this reads unread mail in agent7@… (via the native Gmail
client, impersonating that mailbox) and hands each thread to EmailAdapter,
which runs it through the full agent pipeline and replies on the thread. Once
handled, the message is marked read so it isn't picked up again; a short-lived
Redis marker guards against double-processing if the mark-read call fails.

Polling (not Gmail push/Pub-Sub) is deliberate for v1: no extra infra, and a
few-minute latency is fine for triage. Push is a later optimization.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent7.channels.email_adapter import EmailAdapter
    from agent7.stores.redis_store import RedisStore
    from agent7.tools.google_workspace import GoogleWorkspaceClient

logger = logging.getLogger(__name__)

_SEEN_KEY = "agent7:email_triaged:"
_SEEN_TTL = 60 * 60 * 24 * 3  # 3 days


class EmailTriageJob:
    def __init__(
        self,
        google_client: GoogleWorkspaceClient,
        adapter: EmailAdapter,
        redis: RedisStore,
        agent_email: str,
        max_per_run: int = 10,
    ):
        self.google = google_client
        self.adapter = adapter
        self.redis = redis
        self.agent_email = agent_email
        self.max_per_run = max_per_run

    async def run(self) -> None:
        if not self.agent_email or not self.google.is_available:
            return

        try:
            result = await self.google.gmail_fetch_emails(
                self.agent_email, query="is:unread in:inbox", max_results=self.max_per_run,
            )
        except Exception:
            logger.exception("Email triage: failed to fetch unread mail for %s", self.agent_email)
            return

        messages = result.get("messages", []) if isinstance(result, dict) else []
        if not messages:
            return

        logger.info("Email triage: %d unread thread(s) to review", len(messages))
        for meta in messages:
            message_id = meta.get("id")
            if not message_id or await self._already_seen(message_id):
                continue
            await self._triage_one(message_id)

    async def _triage_one(self, message_id: str) -> None:
        try:
            full = await self.google.gmail_fetch_message(self.agent_email, message_id)
            await self.adapter.handle_email(full)
        except Exception:
            logger.exception("Email triage: error handling message %s", message_id)
            return
        finally:
            await self._mark_seen(message_id)

        # Mark read so the next poll skips it.
        try:
            await self.google.gmail_modify_labels(
                self.agent_email, message_id, remove_labels=["UNREAD"],
            )
        except Exception:
            logger.debug("Email triage: could not mark %s read", message_id, exc_info=True)

    async def _already_seen(self, message_id: str) -> bool:
        try:
            return bool(await self.redis.redis.exists(f"{_SEEN_KEY}{message_id}"))
        except Exception:
            return False

    async def _mark_seen(self, message_id: str) -> None:
        try:
            await self.redis.redis.set(f"{_SEEN_KEY}{message_id}", "1", ex=_SEEN_TTL)
        except Exception:
            logger.debug("Email triage: could not mark %s seen", message_id, exc_info=True)
