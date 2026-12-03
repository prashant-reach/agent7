"""tl;dv API client — meetings + transcripts for the MoM pipeline.

tl;dv joins meetings as a recorder and exposes what it captured via a REST
API (https://pasta.tldv.io/v1alpha1, auth header ``x-api-key``). We POLL this
API instead of using tl;dv's webhooks because agent7 runs on ECS in Socket
Mode with NO public endpoint — a webhook would require new ingress infra
(ALB/API Gateway) just to receive a POST we can fetch ourselves minutes
later.

Endpoints used:
- GET /meetings                       list (paginated: page/limit/from/to)
- GET /meetings/{id}/transcript       [{speaker, text, startTime, ...}]

Parsing is deliberately defensive (``results`` vs ``data`` envelopes, field
fallbacks) — the API is versioned "v1alpha1" and shapes may drift.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

import httpx

logger = logging.getLogger(__name__)

BASE_URL = "https://pasta.tldv.io/v1alpha1"


def _normalize_happened_at(value: str) -> str:
    """tl;dv returns JS Date strings ("Tue Jul 21 2026 12:03:22 GMT+0000
    (Coordinated Universal Time)") — normalize to ISO so downstream
    parse_datetime_like understands them. ISO inputs pass through."""
    text = (value or "").strip()
    if not text:
        return ""
    text = re.sub(r"\s*\(.*\)$", "", text)  # drop "(Coordinated Universal Time)"
    for fmt in ("%a %b %d %Y %H:%M:%S GMT%z", "%a %b %d %Y %H:%M:%S %Z%z"):
        try:
            return datetime.strptime(text, fmt).isoformat()
        except ValueError:
            continue
    return text  # already ISO (or unknown — let the caller's parser decide)


class TldvClient:
    """Thin async client. All methods return {} / [] with an "error" logged
    rather than raising — callers are scheduled jobs that must not die."""

    def __init__(self, api_key: str, base_url: str = BASE_URL, timeout: float = 30.0):
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    async def _raw_get(self, path: str, params: dict | None = None):
        """One HTTP GET; None on transport failure. Kept separate so callers
        can react to specific status codes (403 = Free-plan block)."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                return await client.get(
                    f"{self.base_url}{path}",
                    params=params or {},
                    headers={"x-api-key": self.api_key},
                )
        except Exception as e:  # noqa: BLE001
            logger.warning("tl;dv API %s failed: %s", path, e)
            return None

    async def _get(self, path: str, params: dict | None = None) -> dict | None:
        resp = await self._raw_get(path, params)
        if resp is None:
            return None
        # 204 = resource not ready yet (e.g. transcript still processing)
        if resp.status_code in (204, 404) or not resp.content:
            return None
        if resp.status_code >= 400:
            logger.warning(
                "tl;dv API %s -> %d: %s", path, resp.status_code, resp.text[:200]
            )
            return None
        try:
            return resp.json()
        except Exception:  # noqa: BLE001
            return None

    async def list_meetings(
        self, *, from_iso: str = "", to_iso: str = "", limit: int = 50,
    ) -> list[dict]:
        """Recent meetings, newest first. Normalized to
        {id, name, happened_at, organizer_email, invitees:[{name,email}], url}."""
        params: dict[str, Any] = {"limit": min(limit, 100)}
        if from_iso:
            params["from"] = from_iso
        if to_iso:
            params["to"] = to_iso
        payload = await self._get("/meetings", params)
        if not payload:
            return []
        rows = payload.get("results") or payload.get("data") or []
        meetings = []
        for r in rows:
            if not isinstance(r, dict) or not r.get("id"):
                continue
            organizer = r.get("organizer") or {}
            meetings.append({
                "id": str(r["id"]),
                "name": r.get("name") or r.get("title") or "Untitled meeting",
                "happened_at": _normalize_happened_at(
                    r.get("happenedAt") or r.get("happened_at") or ""
                ),
                "organizer_email": (organizer.get("email") or "")
                if isinstance(organizer, dict) else "",
                "organizer_name": (organizer.get("name") or "")
                if isinstance(organizer, dict) else "",
                "invitees": [
                    {"name": i.get("name", ""), "email": i.get("email", "")}
                    for i in (r.get("invitees") or [])
                    if isinstance(i, dict)
                ],
                "url": r.get("url", ""),
            })
        return meetings

    async def get_transcript_text(self, meeting_id: str) -> str:
        """The transcript as readable "Speaker: text" lines, or "" when it
        isn't ready yet (tl;dv processes for a few minutes after a call).
        Returns "__forbidden__" when the API refuses the meeting outright —
        tl;dv blocks transcripts of meetings ORGANIZED BY FREE-PLAN USERS
        (live 403 on 'Acme <> Northwind Check-In', 2026-07-22); callers
        must not treat that as 'still processing' and retry forever."""
        resp = await self._raw_get(f"/meetings/{meeting_id}/transcript")
        if resp is None:
            return ""
        if resp.status_code == 403:
            logger.warning("tl;dv transcript forbidden for %s: %s",
                           meeting_id, resp.text[:150])
            return "__forbidden__"
        if resp.status_code in (204, 404) or not resp.content:
            return ""
        if resp.status_code >= 400:
            logger.warning("tl;dv transcript %s -> %d", meeting_id, resp.status_code)
            return ""
        try:
            payload = resp.json()
        except Exception:  # noqa: BLE001
            return ""
        if not payload:
            return ""
        segments = payload.get("data") or payload.get("transcript") or []
        if not isinstance(segments, list):
            return ""
        lines = []
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            text = str(seg.get("text") or "").strip()
            if not text:
                continue
            speaker = str(seg.get("speaker") or "").strip()
            lines.append(f"{speaker}: {text}" if speaker else text)
        return "\n".join(lines)
