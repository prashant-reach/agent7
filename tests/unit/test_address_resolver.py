"""Address resolver — "acme hq" / landmark / half address / Maps link
→ a full address the browser agent can type (2026-09-15: "that's how people
talk… you should search that up and figure it out")."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.tools.address_resolver import (
    AddressResolver,
    _parse_maps_url,
    register_address_tools,
)

pytestmark = [pytest.mark.asyncio]


class TestMapsUrl:
    def test_place_with_pin_coords(self):
        info = _parse_maps_url(
            "https://www.google.com/maps/place/Toit+Brewpub/@12.979,77.640,17z/"
            "data=!3m1!4b1!4m6!3m5!1s0x0:0x0!8m2!3d12.9794113!4d77.6406278"
        )
        assert info["name"] == "Toit Brewpub"
        assert (info["lat"], info["lon"]) == (12.9794113, 77.6406278)  # !3d/!4d beats @

    def test_query_coords_and_search_path(self):
        assert _parse_maps_url("https://maps.google.com/?q=12.97,77.64")["lat"] == 12.97
        assert (
            _parse_maps_url("https://www.google.com/maps/search/acme+hq")["name"] == "acme hq"
        )


class TestResolve:
    async def test_landmark_is_geocoded_with_default_city(self):
        r = AddressResolver()
        with patch(
            "agent7.tools.address_resolver.geocode",
            AsyncMock(
                return_value=[
                    {
                        "address": "Toit, 100 Feet Road, Indiranagar, Bengaluru, 560038",
                        "lat": 12.98,
                        "lon": 77.64,
                        "kind": "pub",
                        "postcode": "560038",
                    }
                ]
            ),
        ) as g:
            out = await r.resolve("toit indiranagar")
        assert g.await_args.args[0] == "toit indiranagar, Bengaluru"
        assert out["source"] == "geocode" and "560038" in out["address"]
        assert out["confidence"] == "high"

    async def test_maps_link_uses_pin_then_reverse_geocode(self):
        r = AddressResolver()
        with (
            patch(
                "agent7.tools.address_resolver.expand_maps_link",
                AsyncMock(return_value={"name": "Acme", "lat": 12.9, "lon": 77.6, "url": "x"}),
            ),
            patch(
                "agent7.tools.address_resolver.reverse_geocode",
                AsyncMock(return_value="3rd Floor, 80 Feet Rd, Koramangala, Bengaluru, 560034"),
            ),
        ):
            out = await r.resolve("deliver here https://maps.app.goo.gl/abc123")
        assert out["source"] == "maps_link" and out["address"].startswith("Acme, 3rd Floor")
        assert out["lat"] == 12.9

    async def test_full_address_passes_through(self):
        out = await AddressResolver().resolve(
            "Flat 4B, Tower 2, Prestige Shantiniketan, Whitefield, Bengaluru, 560048"
        )
        assert out["source"] == "given" and out["confidence"] == "high"

    async def test_web_search_fallback_for_office_nicknames(self):
        ws = MagicMock()
        ws.search = AsyncMock(
            return_value={
                "results": [
                    {
                        "snippet": (
                            "Acme Technologies, WeWork Galaxy, Residency Road, "
                            "Bengaluru 560025"
                        )
                    }
                ]
            }
        )
        r = AddressResolver(web_search=ws)
        with patch("agent7.tools.address_resolver.geocode", AsyncMock(return_value=[])):
            out = await r.resolve("acme hq")
        assert out["source"] == "web_search" and "Residency Road" in out["address"]
        assert out["confidence"] == "low"


class TestTool:
    async def test_resolve_and_save_under_alias(self):
        r = AddressResolver()
        r.resolve = AsyncMock(
            return_value={
                "address": "WeWork Galaxy, Residency Rd, Bengaluru 560025",
                "lat": 12.97,
                "lon": 77.60,
                "source": "geocode",
                "confidence": "high",
            }
        )
        profiles = MagicMock()
        profiles.save = AsyncMock(
            return_value=({"office_address": "x", "alias:acme hq": "x"}, [])
        )
        tools = {}
        reg = MagicMock()
        reg.register_custom_tool = lambda name, description, input_schema, handler: (
            tools.__setitem__(name, handler)
        )
        register_address_tools(reg, r, profiles)
        out = await tools["resolve_address"](
            user_id="U1", hint="acme hq", save_as="office_address", scope="org"
        )
        assert "Resolved" in out and "560025" in out and "Saved as office_address" in out
        target, saved = profiles.save.await_args.args
        assert target == "org"
        assert saved["office_address"].startswith("WeWork") and "alias:acme hq" in saved
