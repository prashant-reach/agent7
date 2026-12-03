"""Shared user identity resolver — persistent name/email/Slack-ID mapping.

Auto-populated from the Slack workspace. Backed by PostgreSQL with Redis
caching. Used by all proactive jobs to resolve assignee names to Slack IDs.
"""

import logging
import time

from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore

logger = logging.getLogger(__name__)

# Re-sync from Slack at most once per hour
_MIN_SYNC_INTERVAL = 3600


class IdentityResolver:
    """Resolves human names and emails to Slack user IDs.

    Backed by a PostgreSQL table (user_identities) with Redis caching.
    """

    def __init__(self, postgres: PostgresStore, redis: RedisStore):
        self.postgres = postgres
        self.redis = redis
        self._last_sync: float = 0

    async def sync_from_slack(self) -> int:
        """Bulk-sync all non-bot Slack users into PostgreSQL.

        Called at startup and every hour. Uses _fetch_slack_users() from
        internal_tools which already caches + paginates the Slack API.
        """
        now = time.time()
        if now - self._last_sync < _MIN_SYNC_INTERVAL:
            return 0

        try:
            from agent7.tools.mcp_servers.internal_tools import _fetch_slack_users

            users = await _fetch_slack_users()
            if not users:
                logger.warning("Identity sync: no users returned from Slack")
                return 0

            count = 0
            for u in users:
                await self.postgres.upsert_user_identity(
                    slack_id=u["slack_id"],
                    real_name=u["name"],
                    display_name=u.get("display_name", ""),
                    email=u.get("email", ""),
                    title=u.get("title", ""),
                    timezone=u.get("timezone", ""),
                )
                count += 1

            self._last_sync = now
            logger.info("Identity sync: synced %d users from Slack", count)
            return count
        except Exception:
            logger.exception("Identity sync failed")
            return 0

    async def resolve_name(self, name: str) -> str | None:
        """Resolve a human name to a Slack user ID.

        Strategy:
        1. Redis cache (1hr TTL)
        2. PostgreSQL fuzzy match (real_name, display_name, email prefix)
        3. Cache result (hit or miss) in Redis
        Returns None if no match found.
        """
        if not name or name in ("unknown", "someone"):
            return None

        name_lower = name.strip().lower()
        cache_key = f"agent7:cache:identity:name:{name_lower}"

        # 1. Check Redis cache
        cached = await self.redis.cache_get(cache_key)
        if cached is not None:
            return cached if cached else None

        # 2. Query PostgreSQL
        slack_id = await self.postgres.find_identity_by_name(name_lower)

        # 3. Cache result
        await self.redis.cache_set(cache_key, slack_id or "", ttl=3600)
        return slack_id

    async def resolve_email(self, email: str) -> str | None:
        """Resolve an email address to a Slack user ID."""
        if not email:
            return None

        email_lower = email.strip().lower()
        cache_key = f"agent7:cache:identity:email:{email_lower}"

        cached = await self.redis.cache_get(cache_key)
        if cached is not None:
            return cached if cached else None

        slack_id = await self.postgres.find_identity_by_email(email_lower)
        await self.redis.cache_set(cache_key, slack_id or "", ttl=3600)
        return slack_id

    async def get_user_info(self, slack_id: str) -> dict | None:
        """Get full user record by Slack ID."""
        if not slack_id:
            return None
        return await self.postgres.get_user_identity(slack_id)
