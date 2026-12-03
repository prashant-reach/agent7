"""Slack history source — fetches channel messages for ingestion."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from slack_sdk.web.async_client import AsyncWebClient

logger = logging.getLogger(__name__)


class SlackHistorySource:
    """Fetches historical messages from Slack channels for ingestion.

    Useful for building organizational context from past discussions.
    Groups messages by thread to preserve conversation structure.
    """

    def __init__(self, bot_token: str):
        self.client = AsyncWebClient(token=bot_token)

    async def list_channels(self) -> list[dict]:
        """List all accessible public channels."""
        result = await self.client.conversations_list(
            types="public_channel", limit=200
        )
        return [
            {
                "id": ch["id"],
                "name": ch["name"],
                "topic": ch.get("topic", {}).get("value", ""),
                "num_members": ch.get("num_members", 0),
            }
            for ch in result.get("channels", [])
        ]

    async def fetch_channel_history(
        self,
        channel_id: str,
        days_back: int = 30,
        max_messages: int = 500,
    ) -> dict | None:
        """Fetch recent messages from a channel and format as a document."""
        oldest = (datetime.utcnow() - timedelta(days=days_back)).timestamp()

        try:
            # Get channel info for the title
            info = await self.client.conversations_info(channel=channel_id)
            channel_name = info["channel"]["name"]

            # Fetch messages
            messages = []
            cursor = None

            while len(messages) < max_messages:
                params = {
                    "channel": channel_id,
                    "oldest": str(oldest),
                    "limit": min(200, max_messages - len(messages)),
                }
                if cursor:
                    params["cursor"] = cursor

                result = await self.client.conversations_history(**params)
                messages.extend(result.get("messages", []))

                if not result.get("has_more"):
                    break
                cursor = result.get("response_metadata", {}).get("next_cursor")

            if not messages:
                return None

            # Convert messages to plain text
            text = self._format_messages(messages)

            return {
                "text": text,
                "source": "slack",
                "source_id": f"slack_{channel_id}_{days_back}d",
                "title": f"#{channel_name} (last {days_back} days)",
                "metadata": {
                    "channel_id": channel_id,
                    "channel_name": channel_name,
                    "message_count": len(messages),
                    "days_back": days_back,
                },
            }

        except Exception:
            logger.exception("Failed to fetch Slack channel %s", channel_id)
            return None

    async def fetch_thread(self, channel_id: str, thread_ts: str) -> str:
        """Fetch all replies in a thread."""
        result = await self.client.conversations_replies(
            channel=channel_id, ts=thread_ts, limit=100
        )
        messages = result.get("messages", [])
        return self._format_messages(messages)

    def _format_messages(self, messages: list[dict]) -> str:
        """Convert Slack messages to readable text."""
        lines = []

        # Messages are returned newest-first, reverse for chronological order
        for msg in reversed(messages):
            if msg.get("subtype") in ("channel_join", "channel_leave", "bot_message"):
                continue

            user = msg.get("user", "unknown")
            text = msg.get("text", "")
            ts = msg.get("ts", "")

            # Convert timestamp to readable format
            try:
                dt = datetime.fromtimestamp(float(ts))
                time_str = dt.strftime("%Y-%m-%d %H:%M")
            except (ValueError, TypeError):
                time_str = ""

            lines.append(f"[{time_str}] {user}: {text}")

            # Include thread summary if it has replies
            reply_count = msg.get("reply_count", 0)
            if reply_count > 0:
                lines.append(f"  ({reply_count} replies in thread)")

        return "\n".join(lines)
