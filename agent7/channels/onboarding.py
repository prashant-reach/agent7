"""Slack onboarding — a light-touch hello, since there's nothing to connect.

Google Workspace access now comes from a company-wide service account with
domain-wide delegation, not a per-user OAuth grant. So there is no "connect
your Google account" step anymore: the moment someone talks to Agent 7 it can
already reach their Gmail, Calendar, Drive, Sheets, and Docs. Onboarding is
just a one-time friendly note, and the connections view is now a read-only
status of what's available org-wide.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent7.stores.redis_store import RedisStore

logger = logging.getLogger(__name__)

# Redis key prefix for tracking who has already seen the welcome note.
ONBOARD_KEY_PREFIX = "agent7:onboarded:"

APP_ICONS = {
    "gmail": ":email:",
    "googlecalendar": ":calendar:",
    "googledrive": ":file_folder:",
    "googlesheets": ":bar_chart:",
    "googledocs": ":memo:",
    "web_search": ":mag:",
    "granola": ":memo:",
}


class OnboardingManager:
    """One-time welcome + a read-only view of what Agent 7 can reach."""

    def __init__(self, redis: RedisStore):
        self.redis = redis

    async def is_onboarded(self, user_id: str) -> bool:
        key = f"{ONBOARD_KEY_PREFIX}{user_id}"
        return await self.redis.redis.exists(key) > 0

    async def mark_onboarded(self, user_id: str) -> None:
        key = f"{ONBOARD_KEY_PREFIX}{user_id}"
        await self.redis.redis.set(key, "1")

    def is_primary_connected(self, user_id: str) -> bool:
        """Google Workspace is always available via domain-wide delegation."""
        return True

    async def check_and_prompt(self, user_id: str) -> list[dict] | None:
        """Show the welcome note once; nothing to nag about afterward."""
        if await self.is_onboarded(user_id):
            return None
        await self.mark_onboarded(user_id)
        return self._build_welcome_blocks()

    @staticmethod
    def _build_welcome_blocks() -> list[dict]:
        return [
            {"type": "header", "text": {"type": "plain_text", "text": "You're all set"}},
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        "Google Workspace already works for you — no connection needed. "
                        "I can use your Gmail, Calendar, Drive, Sheets, and Docs whenever "
                        "the work calls for it. Just tell me what you need."
                    ),
                },
            },
            {"type": "divider"},
            {
                "type": "context",
                "elements": [{
                    "type": "mrkdwn",
                    "text": "Check `/agent7 connections` anytime to see what's available.",
                }],
            },
        ]

    def build_connection_status_blocks(self, user_id: str) -> list[dict]:
        """Read-only overview: everything is available org-wide."""
        blocks: list[dict] = [
            {"type": "header", "text": {"type": "plain_text", "text": "What I can reach"}},
            {"type": "divider"},
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        ":white_check_mark: *Google Workspace* — Gmail, Calendar, Drive, "
                        "Sheets, and Docs. Available automatically through a company-wide "
                        "integration; there's no connect or disconnect step."
                    ),
                },
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": ":mag: *Web search* — available."},
            },
        ]
        return self._append_org_managed_status(blocks)

    def _append_org_managed_status(self, blocks: list[dict]) -> list[dict]:
        api_key_apps = self._get_api_key_app_status()
        if api_key_apps:
            blocks.append({"type": "divider"})
            blocks.append({
                "type": "context",
                "elements": [{"type": "mrkdwn", "text": "*Org-managed integrations:*"}],
            })
            for app_name, is_configured in api_key_apps.items():
                icon = APP_ICONS.get(app_name, ":link:")
                name = app_name.replace("_", " ").title()
                state = ":white_check_mark: Available" if is_configured else "— Not configured (ask your admin)"
                blocks.append({
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": f"{icon} *{name}* {state}"},
                })

        blocks.append({"type": "divider"})
        blocks.append({
            "type": "context",
            "elements": [{
                "type": "mrkdwn",
                "text": ":lock: I use these to get work done, not to wander around.",
            }],
        })
        return blocks

    @staticmethod
    def _get_api_key_app_status() -> dict[str, bool]:
        import os

        granola_key = os.getenv("AGENT7_GRANOLA_API_KEY", "")
        return {"granola": bool(granola_key and granola_key.strip())}
