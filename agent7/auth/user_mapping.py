"""User mapping — resolves channel-specific user IDs to internal Agent 7 user profiles."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class UserMapping:
    """Maps external user IDs (Slack, WhatsApp) to internal Agent 7 user IDs.

    When a new user is seen for the first time, a mapping is auto-created.
    Admins can manually link accounts (e.g., Slack U123 = WhatsApp +1555...).
    """

    def __init__(self, postgres_pool):
        self.pool = postgres_pool

    async def ensure_schema(self) -> None:
        """Create the user_mappings table if it doesn't exist."""
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_mappings (
                    internal_user_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    external_user_id TEXT NOT NULL,
                    display_name TEXT,
                    email TEXT,
                    first_seen TIMESTAMPTZ DEFAULT NOW(),
                    last_seen TIMESTAMPTZ DEFAULT NOW(),
                    PRIMARY KEY (channel, external_user_id)
                );
                CREATE INDEX IF NOT EXISTS idx_user_mapping_internal
                    ON user_mappings(internal_user_id);
                """
            )

    async def resolve(self, channel: str, external_user_id: str) -> str:
        """Resolve an external user ID to an internal one.

        If the user hasn't been seen before, creates a new mapping
        using the external ID as the internal ID (can be merged later).
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT internal_user_id FROM user_mappings
                WHERE channel = $1 AND external_user_id = $2
                """,
                channel,
                external_user_id,
            )

            if row:
                # Update last_seen timestamp
                await conn.execute(
                    """
                    UPDATE user_mappings SET last_seen = NOW()
                    WHERE channel = $1 AND external_user_id = $2
                    """,
                    channel,
                    external_user_id,
                )
                return row["internal_user_id"]

            # New user — create mapping using external ID
            internal_id = f"{channel}_{external_user_id}"
            await conn.execute(
                """
                INSERT INTO user_mappings (internal_user_id, channel, external_user_id)
                VALUES ($1, $2, $3)
                ON CONFLICT DO NOTHING
                """,
                internal_id,
                channel,
                external_user_id,
            )

            logger.info(
                "New user mapping: %s/%s -> %s",
                channel,
                external_user_id,
                internal_id,
            )
            return internal_id

    async def link_accounts(
        self,
        internal_user_id: str,
        channel: str,
        external_user_id: str,
    ) -> None:
        """Manually link an external account to an existing internal user.

        Used when an admin wants to merge identities (e.g., same person's
        Slack and WhatsApp accounts).
        """
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO user_mappings (internal_user_id, channel, external_user_id)
                VALUES ($1, $2, $3)
                ON CONFLICT (channel, external_user_id) DO UPDATE SET
                    internal_user_id = EXCLUDED.internal_user_id,
                    last_seen = NOW()
                """,
                internal_user_id,
                channel,
                external_user_id,
            )

    async def get_all_channels(self, internal_user_id: str) -> list[dict]:
        """Get all channel identities for an internal user."""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT channel, external_user_id, display_name, email, last_seen
                FROM user_mappings
                WHERE internal_user_id = $1
                """,
                internal_user_id,
            )
            return [dict(row) for row in rows]

    async def update_profile(
        self,
        channel: str,
        external_user_id: str,
        display_name: str | None = None,
        email: str | None = None,
    ) -> None:
        """Update display name or email for a user mapping."""
        updates = []
        params = [channel, external_user_id]
        idx = 3

        if display_name is not None:
            updates.append(f"display_name = ${idx}")
            params.append(display_name)
            idx += 1
        if email is not None:
            updates.append(f"email = ${idx}")
            params.append(email)
            idx += 1

        if not updates:
            return

        async with self.pool.acquire() as conn:
            await conn.execute(
                f"""
                UPDATE user_mappings SET {', '.join(updates)}
                WHERE channel = $1 AND external_user_id = $2
                """,
                *params,
            )
