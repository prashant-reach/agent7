"""User profile store — personal details Agent 7 uses on a person's behalf.

2026-09-15 request: "store user details (name, phone, address, etc.) and use
that for things". Guards: details merge (org < identity < own), card/secret
shaped entries are refused, the block injected into browser tasks lists the
requester's details, and the Slack form round-trips.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.tools.user_profile import (
    UserProfileStore,
    build_details_modal,
    clean_details,
    format_profile,
    normalize_key,
    register_user_profile_tools,
)

pytestmark = [pytest.mark.asyncio]


class _PG:
    def __init__(self, identities=None):
        self.profiles: dict[str, dict] = {}
        self.identities = identities or {}

    async def get_user_details(self, sid):
        return dict(self.profiles.get(sid, {})) or None

    async def upsert_user_details(self, sid, fields):
        cur = self.profiles.setdefault(sid, {})
        for k, v in fields.items():
            if v:
                cur[k] = v
            else:
                cur.pop(k, None)

    async def delete_user_details_fields(self, sid, keys):
        await self.upsert_user_details(sid, {k: "" for k in keys})

    async def get_user_identity(self, sid):
        return self.identities.get(sid)


class TestCleaning:
    def test_aliases_normalize(self):
        assert normalize_key("Mobile Number") == "phone"
        assert normalize_key("Delivery address") == "home_address"
        assert normalize_key("DOB") == "date_of_birth"
        assert normalize_key("Shirt size") == "shirt_size"

    def test_secrets_and_cards_refused(self):
        kept, refused = clean_details(
            {
                "phone": "+91 98765 43210",
                "card_number": "4111 1111 1111 1111",
                "aadhaar_number": "1234 5678 9012",
                "password": "hunter2",
                "notes": "4111111111111111",  # card-shaped value under an innocent key
            }
        )
        assert kept == {"phone": "+91 98765 43210"}
        assert set(refused) == {"card_number", "aadhaar_number", "password", "notes"}

    def test_address_with_long_digits_is_fine(self):
        kept, refused = clean_details({"home_address": "Flat 12, Tower 4, PIN 560001"})
        assert kept and not refused


class TestStore:
    async def test_merge_order_org_identity_own(self):
        pg = _PG(identities={"U1": {"real_name": "Riley Chen", "email": "riley@example.com"}})
        store = UserProfileStore(pg)
        await store.save("org", {"company": "Acme", "gstin": "29ABCDE1234F1Z5", "phone": "080-1"})
        await store.save("U1", {"phone": "+91 99999 00000", "home_address": "HSR Layout, 560102"})
        prof = await store.get("U1")
        assert prof["full_name"] == "Riley Chen"  # from Slack identity
        assert prof["company"] == "Acme" and prof["gstin"] == "29ABCDE1234F1Z5"  # org inherit
        assert prof["phone"] == "+91 99999 00000"  # own wins; org phone NOT inherited
        assert "HSR Layout" in prof["home_address"]

    async def test_for_task_block_lists_details_and_instruction(self):
        pg = _PG()
        store = UserProfileStore(pg)
        await store.save("U1", {"full_name": "Alex Morgan", "phone": "+91 1"})
        block = await store.for_task("U1")
        assert "do NOT ask the human" in block
        assert "- Full name: Alex Morgan" in block and "- Mobile number: +91 1" in block
        assert await store.for_task("U_nobody") == ""

    async def test_forget_removes_keys(self):
        pg = _PG()
        store = UserProfileStore(pg)
        await store.save("U1", {"phone": "1", "city": "Bengaluru"})
        await store.forget("U1", ["Mobile number"])
        assert await store.get("U1") == {"city": "Bengaluru"}

    def test_format_orders_canonical_first(self):
        text = format_profile({"shirt_size": "L", "phone": "1", "full_name": "A"})
        assert text.index("Full name") < text.index("Mobile number") < text.index("Shirt size")


class TestTools:
    def _tools(self, store):
        tools = {}
        reg = MagicMock()
        reg.register_custom_tool = lambda name, description, input_schema, handler: (
            tools.__setitem__(name, handler)
        )
        register_user_profile_tools(reg, store)
        return tools

    async def test_save_get_forget_scoped_to_requester(self):
        store = UserProfileStore(_PG())
        t = self._tools(store)
        out = await t["save_my_details"](user_id="U1", details={"phone": "+91 5", "cvv": "123"})
        assert "Saved for you: Mobile number" in out and "Not stored" in out and "cvv" in out
        assert "Mobile number: +91 5" in await t["get_my_details"](user_id="U1")
        assert "No details saved" in await t["get_my_details"](user_id="U2")
        await t["forget_my_details"](user_id="U1", keys=["phone"])
        assert "No details saved" in await t["get_my_details"](user_id="U1")

    async def test_org_scope_everyone_inherits(self):
        store = UserProfileStore(_PG())
        t = self._tools(store)
        await t["save_my_details"](user_id="U1", details={"gstin": "29X"}, scope="org")
        assert "GSTIN: 29X" in await t["get_my_details"](user_id="U2")

    async def test_details_form_dm_has_button(self):
        store = UserProfileStore(_PG())
        t = self._tools(store)
        client = MagicMock()
        client.conversations_open = AsyncMock(return_value={"channel": {"id": "D1"}})
        client.chat_postMessage = AsyncMock()
        with patch(
            "agent7.tools.mcp_servers.internal_tools._get_slack_client", return_value=client
        ):
            out = await t["details_form"](user_id="U1")
        assert "Sent them the details form" in out
        blocks = client.chat_postMessage.await_args.kwargs["blocks"]
        assert blocks[1]["elements"][0]["action_id"] == "agent7_edit_profile"


class TestModal:
    def test_modal_prefills_and_is_optional(self):
        view = build_details_modal({"phone": "+91 7", "home_address": "x"})
        inputs = [b for b in view["blocks"] if b["type"] == "input"]
        by_id = {b["block_id"]: b for b in inputs}
        assert by_id["phone"]["element"]["initial_value"] == "+91 7"
        assert by_id["home_address"]["element"]["multiline"] is True
        assert all(b["optional"] for b in inputs)
        assert view["callback_id"] == "agent7_profile_modal"
        assert len(view["blocks"]) < 100


class TestBrowserInjection:
    async def test_task_text_carries_requester_details(self):
        from tests.unit.test_browser_agent import _runner

        runner, pg, _, agent = _runner()
        store = UserProfileStore(_PG())
        await store.save("UALEX", {"phone": "+91 98", "home_address": "Indiranagar 560038"})
        runner.profiles = store
        with (
            patch("browser_use.Agent", return_value=agent) as agent_cls,
            patch("browser_use.BrowserProfile") as bp,
            patch("browser_use.Tools"),
        ):
            await runner.run("Order 2 pens on amazon.in", "UALEX", task_id="bt_p")
        task = agent_cls.call_args.kwargs["task"]
        assert "Indiranagar 560038" in task and "+91 98" in task
        assert "do NOT ask the human" in task
        # UA fix for sites that 502 on "HeadlessChrome" (EaseMyTrip, 2026-09-15)
        ua = bp.call_args.kwargs["user_agent"]
        assert ua and "Headless" not in ua and "Chrome/" in ua

    async def test_wait_details_resolves_on_form_submit(self):
        import asyncio

        from tests.unit.test_browser_agent import _runner

        runner, *_ = _runner()

        async def submit_later():
            await asyncio.sleep(0.05)
            await runner.redis.cache_set("profile_updated:U1", "1")

        asyncio.create_task(submit_later())
        assert await runner._wait_details("bt_1", "U1", timeout=5) == ""
        assert not runner.redis.d.get("browser_task:pending_q:U1")


class TestStaleProfileLock:
    def test_singleton_files_removed_before_launch(self, tmp_path):
        """2026-09-15 bt_c75e532f: Chrome exited before CDP because the EFS
        profile still held the previous container's SingletonLock symlink."""
        from agent7.tools.browser_agent import clear_stale_profile_locks

        (tmp_path / "SingletonLock").symlink_to("otherhost-12345")
        (tmp_path / "SingletonSocket").symlink_to("/tmp/nope")
        (tmp_path / "Default").mkdir()
        (tmp_path / "Preferences").write_text("{}")
        removed = clear_stale_profile_locks(str(tmp_path))
        assert sorted(removed) == ["SingletonLock", "SingletonSocket"]
        assert (tmp_path / "Preferences").exists() and (tmp_path / "Default").exists()
        assert clear_stale_profile_locks(str(tmp_path / "missing")) == []
