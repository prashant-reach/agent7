"""Stale thread watcher — nudges on unanswered Slack questions.

Runs every 4 hours. Searches for Slack threads where a question was asked
but hasn't been answered in >24 hours. Sends a gentle in-thread nudge.
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone

from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))


class StaleThreadWatcherJob:
    """Watches for stale Slack threads and nudges for responses."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
    ):
        self.postgres = postgres
        self.redis = redis

    async def run(self) -> dict:
        """Search for stale threads and send nudges."""
        from agent7.tools.mcp_servers.internal_tools import (
            _get_slack_client,
        )

        client = _get_slack_client()
        if not client:
            return {"error": "no slack client", "nudges_sent": 0}

        nudges_sent = 0

        try:
            # Search for messages with question marks from the last 48h
            # that have few or no replies
            now = datetime.now(IST)
            search_after = now - timedelta(hours=48)

            # Use Slack search to find unanswered questions
            # Note: search requires a user token; bot tokens can use conversations.history
            # We'll scan recent channels instead
            channels = await self._get_active_channels(client)

            for channel_id in channels[:10]:
                try:
                    stale_messages = await self._find_stale_questions(
                        client, channel_id, search_after
                    )

                    for msg in stale_messages[:3]:
                        thread_ts = msg.get("ts", "")
                        if not thread_ts:
                            continue

                        # Deduplicate: one nudge per thread per 48h
                        cache_key = f"stale_thread:{channel_id}:{thread_ts}"
                        if await self.redis.cache_get(cache_key):
                            continue

                        # Send in-thread nudge
                        try:
                            await client.chat_postMessage(
                                channel=channel_id,
                                thread_ts=thread_ts,
                                text="This seems to still need a response. Anyone able to help here?",
                            )
                            await self.redis.cache_set(cache_key, "nudged", ttl=86400 * 2)

                            await self.postgres.log_proactive_message(
                                message_id=str(uuid.uuid4()),
                                user_id="system",
                                message_type="stale_thread_nudge",
                                channel_id=channel_id,
                                thread_ts=thread_ts,
                                content_summary="Nudged stale thread",
                            )
                            nudges_sent += 1
                        except Exception:
                            logger.debug("Failed to nudge thread %s in %s", thread_ts, channel_id)

                except Exception:
                    logger.debug("Failed to scan channel %s for stale threads", channel_id)

        except Exception:
            logger.exception("Stale thread watcher failed")

        return {"nudges_sent": nudges_sent}

    async def _get_active_channels(self, client) -> list[str]:
        """Get channels the bot is a member of."""
        try:
            result = await client.conversations_list(
                types="public_channel,private_channel",
                limit=50,
            )
            channels = result.get("channels", [])
            return [
                ch["id"] for ch in channels
                if ch.get("is_member") and not ch.get("is_archived")
            ]
        except Exception:
            logger.debug("Could not list channels for stale thread watcher")
            return []

    async def _find_stale_questions(
        self, client, channel_id: str, after: datetime
    ) -> list[dict]:
        """Find messages with questions that have no replies after 24h."""
        stale = []

        try:
            oldest = str(after.timestamp())
            result = await client.conversations_history(
                channel=channel_id,
                oldest=oldest,
                limit=50,
            )

            messages = result.get("messages", [])
            now_ts = datetime.now(IST).timestamp()

            for msg in messages:
                text = msg.get("text", "")
                ts = float(msg.get("ts", "0"))
                reply_count = msg.get("reply_count", 0)

                # Must be a question (has ?) and older than 24h with no replies
                if (
                    "?" in text
                    and reply_count == 0
                    and (now_ts - ts) > 86400
                    and len(text) > 20
                    and not msg.get("bot_id")  # Ignore bot messages
                ):
                    stale.append(msg)

        except Exception:
            logger.debug("Could not fetch history for channel %s", channel_id)

        return stale
