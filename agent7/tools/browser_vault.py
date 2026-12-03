"""Login vault for the browser agent — AWS Secrets Manager, never the model.

One secret (``agent7/browser/logins``) holds a JSON map keyed by OWNER:
``{"<slack_id>": {site: {"username", "password"}}, "shared": {site: {...}}}``.
A person's tasks can use their own logins plus the ``shared`` (company
account) ones; nobody's personal login is ever typed for someone else.
Logins get in through a Slack modal (slack_adapter -> save_login) and get
out ONLY as Browser Use ``sensitive_data`` placeholders: the model sees
``amazon_in_password``, the framework substitutes the real value when
typing, scoped to the matching domain. No credential string enters a prompt.

Legacy layout (top-level ``{site: creds}``) is migrated on first write —
see ``_normalize_layout``; those entries land under ``legacy_owner``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

SHARED = "shared"


def _slug(site: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", site.lower()).strip("_")


def normalize_site(site: str) -> str:
    """'https://www.amazon.in/login' -> 'amazon.in'."""
    s = (site or "").strip().lower()
    s = re.sub(r"^https?://", "", s).split("/")[0]
    s = s[4:] if s.startswith("www.") else s
    return s


def _looks_like_site(key: str) -> bool:
    return "." in key and not key.startswith(("U", "W")) or key.count(".") >= 1 and " " not in key


def _normalize_layout(data: dict, legacy_owner: str) -> dict[str, dict[str, dict[str, str]]]:
    """Accept both layouts; return the per-owner one."""
    out: dict[str, dict[str, dict[str, str]]] = {}
    for key, value in (data or {}).items():
        if not isinstance(value, dict):
            continue
        if value.get("username") is not None and value.get("password") is not None and "." in key:
            out.setdefault(legacy_owner, {})[normalize_site(key)] = {
                "username": str(value.get("username", "")),
                "password": str(value.get("password", "")),
            }
        else:
            out[key] = {
                normalize_site(site): {
                    "username": str(creds.get("username", "")),
                    "password": str(creds.get("password", "")),
                }
                for site, creds in value.items()
                if isinstance(creds, dict)
            }
    return out


class BrowserVault:
    def __init__(self, secret_id: str, region: str | None = None, legacy_owner: str = SHARED):
        self.secret_id = secret_id
        self.region = (
            region
            or os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION", "ap-south-1")
        )
        # Where pre-per-user entries go when first seen (set to the person
        # who saved them if known; else they become company-shared).
        self.legacy_owner = legacy_owner

    def _client(self):
        import boto3

        return boto3.client("secretsmanager", region_name=self.region)

    async def _read_raw(self) -> tuple[dict, bool]:
        def _fetch() -> tuple[dict, bool]:
            client = self._client()
            try:
                raw = client.get_secret_value(SecretId=self.secret_id)["SecretString"]
                data = json.loads(raw or "{}")
                return (data if isinstance(data, dict) else {}), True
            except client.exceptions.ResourceNotFoundException:
                return {}, False
            except Exception as e:  # noqa: BLE001
                logger.warning("vault read failed: %s", e)
                return {}, True

        return await asyncio.to_thread(_fetch)

    async def get_all(self) -> dict[str, dict[str, dict[str, str]]]:
        """Full per-owner map (owner -> site -> creds). Internal / admin use."""
        data, _ = await self._read_raw()
        return _normalize_layout(data, self.legacy_owner)

    async def logins_for(self, user_id: str) -> dict[str, dict[str, str]]:
        """Sites this person may use: their own logins over company-shared ones."""
        allv = await self.get_all()
        merged = dict(allv.get(SHARED, {}))
        merged.update(allv.get(user_id, {}))
        return merged

    async def has(self, user_id: str, site: str) -> bool:
        return normalize_site(site) in await self.logins_for(user_id)

    async def owner_of(self, user_id: str, site: str) -> str | None:
        site = normalize_site(site)
        allv = await self.get_all()
        if site in allv.get(user_id, {}):
            return user_id
        if site in allv.get(SHARED, {}):
            return SHARED
        return None

    async def save_login(
        self, user_id: str, site: str, username: str, password: str, *, shared: bool = False
    ) -> None:
        site = normalize_site(site)
        owner = SHARED if shared else user_id

        def _save() -> None:
            client = self._client()
            try:
                raw = client.get_secret_value(SecretId=self.secret_id)["SecretString"]
                data = json.loads(raw or "{}")
                exists = True
            except client.exceptions.ResourceNotFoundException:
                data, exists = {}, False
            data = _normalize_layout(data if isinstance(data, dict) else {}, self.legacy_owner)
            data.setdefault(owner, {})[site] = {"username": username, "password": password}
            body = json.dumps(data)
            if exists:
                client.put_secret_value(SecretId=self.secret_id, SecretString=body)
            else:
                client.create_secret(Name=self.secret_id, SecretString=body)

        await asyncio.to_thread(_save)
        logger.info("vault: saved login for %s (owner=%s)", site, "shared" if shared else "user")

    async def delete_login(self, user_id: str, site: str, *, shared: bool = False) -> bool:
        site = normalize_site(site)
        owner = SHARED if shared else user_id

        def _delete() -> bool:
            client = self._client()
            try:
                raw = client.get_secret_value(SecretId=self.secret_id)["SecretString"]
            except client.exceptions.ResourceNotFoundException:
                return False
            data = _normalize_layout(json.loads(raw or "{}"), self.legacy_owner)
            removed = data.get(owner, {}).pop(site, None) is not None
            if removed:
                client.put_secret_value(SecretId=self.secret_id, SecretString=json.dumps(data))
            return removed

        ok = await asyncio.to_thread(_delete)
        if ok:
            logger.info("vault: removed login for %s (owner=%s)", site, owner)
        return ok

    async def as_sensitive_data(self, user_id: str) -> dict[str, dict[str, str]]:
        """Browser Use domain-scoped sensitive_data for THIS requester: values
        are only ever substituted on pages of the matching site."""
        out: dict[str, dict[str, str]] = {}
        for site, creds in (await self.logins_for(user_id)).items():
            slug = _slug(site)
            entry = {
                f"{slug}_username": creds.get("username", ""),
                f"{slug}_password": creds.get("password", ""),
            }
            for pattern in (f"https://*.{site}", f"https://{site}"):
                out[pattern] = entry
        return out

    @staticmethod
    def placeholder_hint(sites: list[str]) -> str:
        """Tell the model which placeholders exist (names only, never values)."""
        if not sites:
            return "No saved logins yet."
        lines = []
        for site in sites:
            slug = _slug(site)
            lines.append(f"- {site}: type {slug}_username / {slug}_password into the login fields")
        return (
            "Saved logins (use these exact placeholder names as the text to type):\n"
            + "\n".join(lines)
        )


_SENSITIVE_TOKEN = re.compile(r"[A-Za-z0-9._-]+_(?:username|password)")


def strip_placeholders_for_display(text: str) -> str:
    """Belt and braces: never echo placeholder names into Slack either."""
    return _SENSITIVE_TOKEN.sub("[login]", text or "")


def key_summary(data: dict[str, Any]) -> list[str]:
    return sorted(data.keys())
