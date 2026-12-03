"""Turn how people actually give addresses into something a form accepts.

"acme hq", "near Indiranagar metro", a Google Maps share link, half an
address with a PIN code — the resolver expands Maps links, geocodes
landmarks and partial addresses (OpenStreetMap Nominatim, no key needed),
falls back to web search, and can save the result under the requester's
details with the alias they used, so "acme hq" is known next time.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx

logger = logging.getLogger(__name__)

# Nominatim's usage policy asks for an identifying User-Agent. Operators set
# their own (with a contact of their choosing) via the environment.
_UA = os.environ.get("AGENT7_GEOCODER_USER_AGENT", "agent7/1.0 (self-hosted)")
_NOMINATIM = "https://nominatim.openstreetmap.org"
_MAPS_HOSTS = ("maps.app.goo.gl", "goo.gl", "maps.google.", "google.com/maps", "google.co.in/maps")
_URL_RE = re.compile(r"https?://\S+")
_LATLON_RE = re.compile(r"(-?\d{1,2}\.\d+),\s*(-?\d{1,3}\.\d+)")
# "near X", "opposite Y", "behind Z" — the landmark is what geocodes.
_PREFIX_RE = re.compile(
    r"^(?:near|nearby|next to|opposite|opp\.?|behind|beside|at|around|close to)\s+", re.I
)
_DEFAULT_CITY = os.environ.get("AGENT7_DEFAULT_CITY", "Bengaluru")


def _is_maps_url(url: str) -> bool:
    return any(h in url for h in _MAPS_HOSTS)


def _parse_maps_url(url: str) -> dict[str, Any]:
    """Pull place name / coordinates / query out of an expanded Google Maps URL."""
    out: dict[str, Any] = {}
    parsed = urlparse(url)
    path = unquote(parsed.path)
    m = re.search(r"/place/([^/@]+)", path)
    if m:
        out["name"] = m.group(1).replace("+", " ").strip()
    m = re.search(r"!3d(-?\d+\.\d+)!4d(-?\d+\.\d+)", url)  # pin coords (most precise)
    if not m:
        m = re.search(r"@(-?\d+\.\d+),(-?\d+\.\d+)", url)  # viewport centre
    if m:
        out["lat"], out["lon"] = float(m.group(1)), float(m.group(2))
    qs = parse_qs(parsed.query)
    q = (qs.get("q") or qs.get("query") or [""])[0]
    if q:
        mm = _LATLON_RE.search(q)
        if mm and "lat" not in out:
            out["lat"], out["lon"] = float(mm.group(1)), float(mm.group(2))
        elif not mm:
            out.setdefault("name", q)
    m = re.search(r"/search/([^/@]+)", path)
    if m:
        out.setdefault("name", m.group(1).replace("+", " "))
    return out


async def expand_maps_link(url: str, client: httpx.AsyncClient | None = None) -> dict[str, Any]:
    own = client is None
    client = client or httpx.AsyncClient(
        follow_redirects=True, timeout=15, headers={"User-Agent": _UA}
    )
    try:
        final = url
        try:
            r = await client.get(url)
            final = str(r.url)
        except httpx.HTTPError:
            logger.debug("maps link expand failed for %s", url, exc_info=True)
        info = _parse_maps_url(final)
        info["url"] = final
        return info
    finally:
        if own:
            await client.aclose()


async def geocode(
    query: str, *, client: httpx.AsyncClient | None = None, limit: int = 3
) -> list[dict[str, Any]]:
    own = client is None
    client = client or httpx.AsyncClient(timeout=15, headers={"User-Agent": _UA})
    try:
        r = await client.get(
            f"{_NOMINATIM}/search",
            params={
                "q": query,
                "format": "jsonv2",
                "addressdetails": 1,
                "limit": limit,
                "countrycodes": "in",
            },
        )
        r.raise_for_status()
        return [
            {
                "address": row.get("display_name", ""),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "kind": row.get("type", ""),
                "postcode": (row.get("address") or {}).get("postcode", ""),
            }
            for row in r.json()
        ]
    except Exception:  # noqa: BLE001
        logger.warning("geocode failed for %r", query, exc_info=True)
        return []
    finally:
        if own:
            await client.aclose()


async def reverse_geocode(lat: float, lon: float, client: httpx.AsyncClient | None = None) -> str:
    own = client is None
    client = client or httpx.AsyncClient(timeout=15, headers={"User-Agent": _UA})
    try:
        r = await client.get(
            f"{_NOMINATIM}/reverse",
            params={"lat": lat, "lon": lon, "format": "jsonv2", "addressdetails": 1},
        )
        r.raise_for_status()
        return r.json().get("display_name", "")
    except Exception:  # noqa: BLE001
        return ""
    finally:
        if own:
            await client.aclose()


class AddressResolver:
    def __init__(self, web_search: Any = None, default_city: str = _DEFAULT_CITY):
        self.web_search = web_search
        self.default_city = default_city

    async def resolve(self, hint: str, *, city: str = "") -> dict[str, Any]:
        """Best effort: {address, lat, lon, source, confidence, candidates}."""
        hint = (hint or "").strip()
        city = city or self.default_city
        if not hint:
            return {"address": "", "confidence": "none"}

        url = next((u for u in _URL_RE.findall(hint) if _is_maps_url(u)), "")
        if url:
            info = await expand_maps_link(url)
            if "lat" in info:
                addr = await reverse_geocode(info["lat"], info["lon"])
                name = info.get("name", "")
                full = (
                    f"{name}, {addr}" if name and name.lower() not in addr.lower() else addr or name
                )
                return {
                    "address": full,
                    "lat": info["lat"],
                    "lon": info["lon"],
                    "source": "maps_link",
                    "confidence": "high",
                }
            if info.get("name"):
                hint = info["name"]

        # Already a usable full address (has a 6-digit PIN and some structure)?
        if re.search(r"\b\d{6}\b", hint) and hint.count(",") >= 2:
            return {"address": hint, "source": "given", "confidence": "high"}

        core = _PREFIX_RE.sub("", hint).strip(" ,.")
        queries: list[str] = []
        for base in dict.fromkeys([hint, core]):
            if city.lower() not in base.lower():
                queries.append(f"{base}, {city}")
            queries.append(base)
        for q in dict.fromkeys(queries):
            cands = await geocode(q)
            if cands:
                best = cands[0]
                return {
                    "address": best["address"],
                    "lat": best["lat"],
                    "lon": best["lon"],
                    "source": "geocode",
                    "confidence": "high"
                    if len(cands) == 1 or best["kind"] not in ("city", "suburb")
                    else "medium",
                    "candidates": [c["address"] for c in cands[:3]],
                }

        # Business / office names Nominatim doesn't know → web search.
        if self.web_search is not None:
            try:
                res = await self.web_search.search(f"{hint} {city} address", max_results=3)
                text = res.get("answer") or " ".join(
                    (r.get("snippet") or r.get("content") or "") for r in res.get("results", [])
                )
                if text:
                    return {
                        "address": text[:400],
                        "source": "web_search",
                        "confidence": "low",
                        "note": "from web search — confirm on the site's location picker",
                    }
            except Exception:  # noqa: BLE001
                logger.debug("web search fallback failed", exc_info=True)
        return {"address": hint, "source": "unresolved", "confidence": "low"}


def register_address_tools(registry: Any, resolver: AddressResolver, profiles: Any) -> None:
    async def resolve_address(user_id: str, hint: str, save_as: str = "", scope: str = "me") -> str:
        r = await resolver.resolve(hint)
        if not r.get("address"):
            return "Error: give a place, landmark, partial address or Google Maps link."
        lines = [f"Resolved ({r.get('source')}, {r.get('confidence')} confidence): {r['address']}"]
        if "lat" in r:
            lines.append(f"Pin: {r['lat']:.6f}, {r['lon']:.6f}")
        if r.get("candidates") and len(r["candidates"]) > 1:
            lines.append("Other matches: " + " | ".join(r["candidates"][1:]))
        if r.get("note"):
            lines.append(r["note"])
        if save_as and profiles is not None:
            target = "org" if (scope or "").lower() == "org" else user_id
            key = save_as.strip().lower().replace(" ", "_")
            alias = hint.strip().lower()[:60]
            kept, _ = await profiles.save(
                target,
                {key: r["address"], f"alias:{alias}": r["address"]}
                if alias and alias != key
                else {key: r["address"]},
            )
            if kept:
                lines.append(f'Saved as {save_as} (and remembered as "{hint.strip()[:40]}").')
        return "\n".join(lines)

    registry.register_custom_tool(
        name="resolve_address",
        description=(
            "Turn a place name, landmark, half address, office nickname ('acme hq') or "
            "Google Maps link into a full address with coordinates. Use it whenever someone "
            "gives a location any way other than a complete address — never reply that you "
            "don't have the address. Pass save_as (home_address / office_address / any key) "
            "to remember it for the requester; scope='org' for the company office."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "hint": {
                    "type": "string",
                    "description": (
                        "What they said: landmark, partial address, nickname or Maps link."
                    ),
                },
                "save_as": {
                    "type": "string",
                    "description": "Detail key to save under, e.g. home_address, office_address.",
                },
                "scope": {"type": "string", "enum": ["me", "org"]},
            },
            "required": ["hint"],
        },
        handler=resolve_address,
    )
