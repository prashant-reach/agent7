"""Token store — encrypted persistence for OAuth tokens in PostgreSQL."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from cryptography.fernet import Fernet

logger = logging.getLogger(__name__)


class TokenStore:
    """Stores and retrieves encrypted OAuth tokens from PostgreSQL.

    Tokens are encrypted at rest using Fernet symmetric encryption.
    The encryption key should be derived from a secret stored in
    AWS Secrets Manager or equivalent.
    """

    def __init__(self, postgres_pool, encryption_key: str):
        """
        Args:
            postgres_pool: asyncpg connection pool
            encryption_key: Base64-encoded 32-byte Fernet key
        """
        self.pool = postgres_pool
        self.fernet = Fernet(encryption_key.encode())

    async def ensure_schema(self) -> None:
        """Create the oauth_tokens table if it doesn't exist."""
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS oauth_tokens (
                    user_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    access_token_encrypted TEXT NOT NULL,
                    refresh_token_encrypted TEXT,
                    expires_at TIMESTAMPTZ NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    updated_at TIMESTAMPTZ DEFAULT NOW(),
                    PRIMARY KEY (user_id, provider)
                )
                """
            )

    async def save_tokens(
        self,
        user_id: str,
        provider: str,
        access_token: str,
        refresh_token: str | None,
        expires_in: int = 3600,
    ) -> None:
        """Encrypt and store OAuth tokens."""
        access_encrypted = self.fernet.encrypt(access_token.encode()).decode()
        refresh_encrypted = (
            self.fernet.encrypt(refresh_token.encode()).decode()
            if refresh_token
            else None
        )
        expires_at = datetime.utcnow() + timedelta(seconds=expires_in)

        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO oauth_tokens (
                    user_id, provider, access_token_encrypted,
                    refresh_token_encrypted, expires_at, updated_at
                ) VALUES ($1, $2, $3, $4, $5, NOW())
                ON CONFLICT (user_id, provider) DO UPDATE SET
                    access_token_encrypted = EXCLUDED.access_token_encrypted,
                    refresh_token_encrypted = COALESCE(
                        EXCLUDED.refresh_token_encrypted,
                        oauth_tokens.refresh_token_encrypted
                    ),
                    expires_at = EXCLUDED.expires_at,
                    updated_at = NOW()
                """,
                user_id,
                provider,
                access_encrypted,
                refresh_encrypted,
                expires_at,
            )

    async def get_tokens(self, user_id: str, provider: str) -> dict | None:
        """Retrieve and decrypt OAuth tokens."""
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT access_token_encrypted, refresh_token_encrypted, expires_at
                FROM oauth_tokens
                WHERE user_id = $1 AND provider = $2
                """,
                user_id,
                provider,
            )

        if not row:
            return None

        access_token = self.fernet.decrypt(
            row["access_token_encrypted"].encode()
        ).decode()
        refresh_token = (
            self.fernet.decrypt(row["refresh_token_encrypted"].encode()).decode()
            if row["refresh_token_encrypted"]
            else None
        )
        is_expired = datetime.utcnow() > row["expires_at"].replace(tzinfo=None)

        return {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "expires_at": row["expires_at"].isoformat(),
            "is_expired": is_expired,
        }

    async def revoke_tokens(self, user_id: str, provider: str) -> None:
        """Delete stored tokens for a user/provider pair."""
        async with self.pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM oauth_tokens WHERE user_id = $1 AND provider = $2",
                user_id,
                provider,
            )

    async def has_tokens(self, user_id: str, provider: str) -> bool:
        """Check if a user has stored tokens for a provider."""
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT 1 FROM oauth_tokens WHERE user_id = $1 AND provider = $2",
                user_id,
                provider,
            )
            return row is not None
