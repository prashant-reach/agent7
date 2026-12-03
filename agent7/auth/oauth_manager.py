"""OAuth2 manager — handles authorization flows for Google Workspace and other providers."""

from __future__ import annotations

import logging
import secrets
from urllib.parse import urlencode

from agent7.auth.token_store import TokenStore

logger = logging.getLogger(__name__)

# Supported OAuth providers and their endpoints
PROVIDERS = {
    "google": {
        "auth_url": "https://accounts.google.com/o/oauth2/v2/auth",
        "token_url": "https://oauth2.googleapis.com/token",
        "scopes": [
            "https://www.googleapis.com/auth/gmail.modify",
            "https://www.googleapis.com/auth/calendar",
            "https://www.googleapis.com/auth/drive.readonly",
            "https://www.googleapis.com/auth/spreadsheets",
        ],
    },
}


class OAuthManager:
    """Manages OAuth2 authorization code flows for third-party services.

    Flow:
    1. generate_auth_url() — creates URL with state param, user clicks it
    2. handle_callback() — receives auth code, exchanges for tokens
    3. Tokens stored encrypted in PostgreSQL via TokenStore
    4. get_valid_token() — returns a valid access token, refreshing if needed
    """

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        redirect_uri: str,
        token_store: TokenStore,
    ):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        self.token_store = token_store
        # In-memory state store for CSRF protection (short-lived)
        self._pending_states: dict[str, dict] = {}

    def generate_auth_url(
        self,
        provider: str,
        user_id: str,
        extra_scopes: list[str] | None = None,
    ) -> str:
        """Generate an OAuth2 authorization URL for a user."""
        if provider not in PROVIDERS:
            raise ValueError(f"Unsupported provider: {provider}")

        config = PROVIDERS[provider]
        state = secrets.token_urlsafe(32)

        # Track state → user mapping for callback
        self._pending_states[state] = {
            "user_id": user_id,
            "provider": provider,
        }

        scopes = config["scopes"] + (extra_scopes or [])

        params = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "response_type": "code",
            "scope": " ".join(scopes),
            "state": state,
            "access_type": "offline",
            "prompt": "consent",
        }

        return f"{config['auth_url']}?{urlencode(params)}"

    async def handle_callback(self, code: str, state: str) -> dict:
        """Exchange authorization code for tokens and store them."""
        import httpx

        pending = self._pending_states.pop(state, None)
        if not pending:
            raise ValueError("Invalid or expired OAuth state")

        user_id = pending["user_id"]
        provider = pending["provider"]
        config = PROVIDERS[provider]

        # Exchange code for tokens
        async with httpx.AsyncClient() as client:
            response = await client.post(
                config["token_url"],
                data={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "code": code,
                    "grant_type": "authorization_code",
                    "redirect_uri": self.redirect_uri,
                },
            )
            response.raise_for_status()
            token_data = response.json()

        # Store tokens
        await self.token_store.save_tokens(
            user_id=user_id,
            provider=provider,
            access_token=token_data["access_token"],
            refresh_token=token_data.get("refresh_token"),
            expires_in=token_data.get("expires_in", 3600),
        )

        logger.info("OAuth tokens saved for user %s (provider=%s)", user_id, provider)
        return {"user_id": user_id, "provider": provider, "status": "connected"}

    async def get_valid_token(self, user_id: str, provider: str) -> str | None:
        """Get a valid access token, refreshing if expired."""
        import httpx

        tokens = await self.token_store.get_tokens(user_id, provider)
        if not tokens:
            return None

        # Check if token is still valid
        if not tokens.get("is_expired", True):
            return tokens["access_token"]

        # Refresh the token
        refresh_token = tokens.get("refresh_token")
        if not refresh_token:
            logger.warning("No refresh token for user %s (%s)", user_id, provider)
            return None

        config = PROVIDERS.get(provider)
        if not config:
            return None

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    config["token_url"],
                    data={
                        "client_id": self.client_id,
                        "client_secret": self.client_secret,
                        "refresh_token": refresh_token,
                        "grant_type": "refresh_token",
                    },
                )
                response.raise_for_status()
                new_tokens = response.json()

            await self.token_store.save_tokens(
                user_id=user_id,
                provider=provider,
                access_token=new_tokens["access_token"],
                refresh_token=refresh_token,  # Refresh tokens usually don't rotate
                expires_in=new_tokens.get("expires_in", 3600),
            )

            return new_tokens["access_token"]

        except Exception:
            logger.exception("Token refresh failed for user %s (%s)", user_id, provider)
            return None
