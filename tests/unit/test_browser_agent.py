"""Browser goal runner + vault + watches (autonomy plan Phase 1).

Browser Use itself is mocked; these guard OUR contract: task lifecycle is
persisted and reported, human handoff waits on a Slack reply, credentials
only ever reach the framework as placeholders, and watches trigger.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.consolidation.jobs.browser_watch import BrowserWatchJob, register_browser_watch_tools
from agent7.tools.browser_agent import BrowserGoalRunner, register_browser_tools
from agent7.tools.browser_vault import BrowserVault, normalize_site, strip_placeholders_for_display

pytestmark = [pytest.mark.asyncio]


class _Redis:
    def __init__(self):
        self.d = {}

    async def cache_get(self, k):
        return self.d.get(k)

    async def cache_set(self, k, v, ttl=None):
        self.d[k] = v


def _config():
    return SimpleNamespace(
        browser_model="anthropic/claude-sonnet-5",
        browser_profile_dir="/tmp/bp",
        browser_headless=True,
        browser_user_agent="Mozilla/5.0 (Macintosh) Chrome/151.0.0.0 Safari/537.36",
        browser_max_steps=20,
        browser_task_timeout=60,
        openrouter_keys=["k1", "k2"],
    )


def _history(final="Order #123 placed", done=True, successful=True, steps=7, urls=None):
    h = MagicMock()
    h.final_result.return_value = final
    h.is_done.return_value = done
    h.is_successful.return_value = successful
    h.urls.return_value = urls or ["https://amazon.in/cart", "https://amazon.in/thanks"]
    h.screenshots.return_value = []
    h.number_of_steps.return_value = steps
    h.errors.return_value = []
    h.judgement.return_value = "complete"
    return h


def _runner(history=None):
    pg = MagicMock()
    pg.save_browser_task = AsyncMock()
    pg.update_browser_task = AsyncMock()
    pg.get_browser_task = AsyncMock(return_value=None)
    vault = MagicMock()
    vault.as_sensitive_data = AsyncMock(
        return_value={
            "https://*.amazon.in": {"amazon_in_username": "u@x", "amazon_in_password": "p"}
        }
    )
    runner = BrowserGoalRunner(_config(), _Redis(), pg, vault)
    runner._dm = AsyncMock()
    runner._llm = MagicMock(return_value=MagicMock())
    agent = MagicMock()
    agent.run = AsyncMock(return_value=history or _history())
    agent.token_cost_service = None
    return runner, pg, vault, agent


class TestRunLifecycle:
    async def test_success_is_persisted_and_reported(self):
        runner, pg, vault, agent = _runner()
        with (
            patch("browser_use.Agent", return_value=agent) as agent_cls,
            patch("browser_use.BrowserProfile"),
            patch("browser_use.Tools"),
        ):
            out = await runner.run("Order 2 pens on amazon.in", "UALEX", task_id="bt_test")
        assert out["success"] is True and out["result"] == "Order #123 placed"
        # sensitive_data reached the framework as placeholders, never the prompt
        kwargs = agent_cls.call_args.kwargs
        assert "amazon_in_password" in str(kwargs["sensitive_data"])
        assert (
            "p" != kwargs["task"] and "amazon_in_password" in kwargs["task"]
        )  # hint lists NAMES only
        assert "u@x" not in kwargs["task"]
        # captcha solver never enabled
        assert "captcha_solver" not in str(kwargs)
        statuses = [c.args[1].get("status") for c in pg.update_browser_task.await_args_list]
        assert statuses[0] == "running" and statuses[-1] == "done"
        runner._dm.assert_awaited()
        assert "Done" in runner._dm.await_args.args[1]

    async def test_failure_is_honest(self):
        runner, pg, _, agent = _runner(history=_history(final="", done=False, successful=False))
        with (
            patch("browser_use.Agent", return_value=agent),
            patch("browser_use.BrowserProfile"),
            patch("browser_use.Tools"),
        ):
            out = await runner.run("do a thing", "U1", task_id="bt_f")
        assert out["success"] is False
        assert "Couldn't finish" in runner._dm.await_args.args[1]
        assert pg.update_browser_task.await_args_list[-1].args[1]["status"] == "failed"

    async def test_timeout_becomes_failed_not_crash(self):
        runner, pg, _, agent = _runner()

        async def slow(**kw):
            await asyncio.sleep(5)

        agent.run = AsyncMock(side_effect=slow)
        runner.config.browser_task_timeout = 0.05
        with (
            patch("browser_use.Agent", return_value=agent),
            patch("browser_use.BrowserProfile"),
            patch("browser_use.Tools"),
        ):
            out = await runner.run("slow", "U1", task_id="bt_t")
        assert out["success"] is False and "Timed out" in out["error"]


class TestHumanHandoff:
    async def test_wait_human_resolves_on_slack_reply(self):
        runner, *_ = _runner()
        redis = runner.redis

        async def reply_later():
            await asyncio.sleep(0.05)
            await redis.cache_set("browser_task:bt_1:reply", "483920")

        asyncio.create_task(reply_later())
        got = await runner._wait_human("bt_1", "U1", timeout=5)
        assert got == "483920"
        assert not redis.d.get("browser_task:pending_q:U1")  # cleared

    async def test_wait_human_times_out_to_none(self):
        runner, *_ = _runner()
        assert await runner._wait_human("bt_2", "U1", timeout=0.01) is None


class TestVault:
    def test_normalize_site(self):
        assert normalize_site("https://www.amazon.in/ap/signin") == "amazon.in"
        assert normalize_site("IRCTC.co.in") == "irctc.co.in"

    async def test_sensitive_data_is_per_requester_and_domain_scoped(self):
        v = BrowserVault("x")
        v.get_all = AsyncMock(
            return_value={
                "U1": {"amazon.in": {"username": "u", "password": "p"}},
                "shared": {
                    "zoho.com": {"username": "co", "password": "cp"},
                    "amazon.in": {"username": "co-am", "password": "co-p"},
                },
            }
        )
        sd = await v.as_sensitive_data("U1")
        assert sd["https://*.amazon.in"] == {"amazon_in_username": "u", "amazon_in_password": "p"}
        assert sd["https://zoho.com"]["zoho_com_username"] == "co"  # company login inherited
        other = await v.as_sensitive_data("U2")
        assert other["https://amazon.in"]["amazon_in_username"] == "co-am"  # never U1's
        assert await v.has("U2", "zoho.com") and not await v.has("U2", "irctc.co.in")

    def test_legacy_flat_layout_migrates_to_owner(self):
        from agent7.tools.browser_vault import _normalize_layout

        data = {
            "amazon.in": {"username": "u", "password": "p"},
            "U9": {"irctc.co.in": {"username": "a", "password": "b"}},
        }
        out = _normalize_layout(data, "U0ALEX")
        assert out["U0ALEX"]["amazon.in"]["username"] == "u"
        assert out["U9"]["irctc.co.in"]["password"] == "b"

    def test_placeholders_never_echoed_to_slack(self):
        assert strip_placeholders_for_display("typed amazon_in_password ok") == "typed [login] ok"


class TestTools:
    async def test_browser_task_starts_in_background(self):
        runner, pg, _, _ = _runner()
        runner.start = MagicMock(return_value="bt_abc")
        tools = {}
        reg = MagicMock()
        reg.register_custom_tool = lambda name, description, input_schema, handler: (
            tools.__setitem__(name, handler)
        )
        register_browser_tools(reg, runner, pg)
        out = await tools["browser_task"](
            user_id="U1", goal="book a table for 4 at Olive Friday 8pm"
        )
        assert "bt_abc" in out and "background" in out
        runner.start.assert_called_once()


class TestWatch:
    async def test_watch_triggers_and_starts_then_goal(self):
        pg = MagicMock()
        pg.get_due_browser_watches = AsyncMock(
            return_value=[
                {
                    "watch_id": "w_1",
                    "requester": "U1",
                    "check_goal": "price of X at url",
                    "condition": "price below 40000",
                    "then_goal": "order it",
                    "every_minutes": 60,
                }
            ]
        )
        pg.update_browser_watch = AsyncMock()
        runner = MagicMock()
        runner.run = AsyncMock(return_value={"success": True, "result": "Price: ₹38,990"})
        runner.start = MagicMock(return_value="bt_x")
        agent = MagicMock()
        r = MagicMock()
        r.text = '{"met": true, "value": "₹38,990", "reason": "below"}'
        agent.run_agentic_loop = AsyncMock(return_value=r)
        job = BrowserWatchJob(pg, _Redis(), agent, runner)
        with patch(
            "agent7.tools.mcp_servers.internal_tools.send_proactive_dm",
            AsyncMock(return_value={"ok": True}),
        ) as dm:
            out = await job.run()
        assert out == {"checked": 1, "triggered": 1}
        assert "Watch triggered" in dm.await_args.args[1]
        runner.start.assert_called_once_with("order it", "U1")
        assert pg.update_browser_watch.await_args.args[1]["status"] == "triggered"

    async def test_watch_tool_registers_and_saves(self):
        pg = MagicMock()
        pg.save_browser_watch = AsyncMock()
        tools = {}
        reg = MagicMock()
        reg.register_custom_tool = lambda name, description, input_schema, handler: (
            tools.__setitem__(name, handler)
        )
        register_browser_watch_tools(reg, pg)
        out = await tools["browser_watch"](
            user_id="U1",
            check_goal="price of Sony XM5 on amazon.in",
            condition="price below ₹25,000",
            every_minutes=5,
        )
        assert "Watching" in out and "every 15 min" in out  # floor enforced
        assert pg.save_browser_watch.await_args.args[0]["every_minutes"] == 15


class TestReportCompose:
    async def test_report_is_composed_not_raw_log(self):
        """2026-09-15 feedback: the DM was the agent's raw run log — 'not at
        all human readable'. The report is now WRITTEN from the log."""
        runner, *_ = _runner()
        engine = MagicMock()
        r = MagicMock()
        r.text = "Ordered 2 pens; delivery Thu.\n- Order #403-1122\n- ₹240 on the saved card"
        engine.run_agentic_loop = AsyncMock(return_value=r)
        runner.agent = engine
        text = await runner._compose_report(
            "Order 2 pens on amazon.in",
            {
                "success": True,
                "result": "Navigated to amazon.in, clicked search, typed pens... (long log)",
            },
        )
        assert text.startswith("Ordered 2 pens")
        # the raw log went IN as input, not OUT as the message
        sent = engine.run_agentic_loop.await_args.kwargs["messages"][0]["content"]
        assert "Raw run log" in sent and "Navigated to amazon.in" in sent

    async def test_report_fallback_without_engine_is_short(self):
        runner, *_ = _runner()
        runner.agent = None
        text = await runner._compose_report(
            "x",
            {"success": True, "result": "First sentence. Second sentence. Third. Fourth. Fifth."},
        )
        assert text == "First sentence. Second sentence. Third."


class TestRobustJsonParsing:
    """Benchmark 2026-09-15: 'I\'ll navigate back to … {json}' failed validation
    three times in a row and aborted tasks 10 and 14."""

    def test_json_slice_strips_prose_and_fences(self):
        from agent7.tools.browser_agent import json_slice

        assert json_slice('I\'ll navigate back.\n{"action": [{"click": {"index": 86}}]}') == (
            '{"action": [{"click": {"index": 86}}]}'
        )
        assert json_slice('```json\n{"a": 1}\n```') == '{"a": 1}'
        assert json_slice('{"a": {"b": 2}}') == '{"a": {"b": 2}}'
        assert json_slice("no json here") == "no json here"

    async def test_wrapper_slices_only_structured_calls(self):
        from types import SimpleNamespace

        from agent7.tools.browser_agent import make_robust_openrouter

        seen = {}

        class Base:
            def __init__(self):
                self.calls = 0

            async def ainvoke(self, messages, output_format=None, **kw):
                resp = SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content='Sure. {"x": 1}'))]
                )
                choice = self._get_first_choice(resp)
                seen[output_format] = choice.message.content
                return choice.message.content

            def _get_first_choice(self, response):
                return response.choices[0]

        robust_cls = make_robust_openrouter(Base)
        llm = robust_cls()
        await llm.ainvoke([], output_format=dict)
        await llm.ainvoke([], output_format=None)
        assert seen[dict] == '{"x": 1}'  # structured → sliced
        assert seen[None] == 'Sure. {"x": 1}'  # plain text → untouched


class TestActionParamRepair:
    """Benchmark 2026-09-15: find_elements{css_selector} / search_page{query}
    failed schema validation 5x in a row and killed tasks 15 and 23."""

    def test_known_aliases_and_generic_single_missing(self):
        import json

        from agent7.tools.browser_agent import repair_action_params

        fields = {
            "find_elements": ({"selector", "attributes", "max_results"}, {"selector"}),
            "search_page": ({"pattern", "regex", "max_results"}, {"pattern"}),
            "click": ({"index"}, {"index"}),
        }
        raw = json.dumps(
            {
                "thinking": "x",
                "action": [
                    {"find_elements": {"css_selector": "a[href*='mds']"}},
                    {"search_page": {"query": "book a table"}},
                    {"click": {"element": 12}},  # generic: one unknown, one missing
                    {"click": {"index": 3}},  # already right: untouched
                ],
            }
        )
        out = json.loads(repair_action_params(raw, fields))
        assert out["action"][0] == {"find_elements": {"selector": "a[href*='mds']"}}
        assert out["action"][1] == {"search_page": {"pattern": "book a table"}}
        assert out["action"][2] == {"click": {"index": 12}}
        assert out["action"][3] == {"click": {"index": 3}}

    def test_wrong_action_name_with_another_actions_params_is_remapped(self):
        import json

        from agent7.tools.browser_agent import repair_action_params

        fields = {
            "replace_file": (
                {"file_name", "old_str", "new_str"},
                {"file_name", "old_str", "new_str"},
            ),
            "write_file": ({"file_name", "content", "append"}, {"file_name", "content"}),
        }
        raw = json.dumps({"action": [{"replace_file": {"file_name": "a.md", "content": "x"}}]})
        out = json.loads(repair_action_params(raw, fields))
        assert out["action"][0] == {"write_file": {"file_name": "a.md", "content": "x"}}

    def test_non_json_or_unknown_action_untouched(self):
        from agent7.tools.browser_agent import repair_action_params

        assert repair_action_params("not json", {"click": (set(), set())}) == "not json"
        raw = '{"action": [{"made_up": {"x": 1}}]}'
        assert repair_action_params(raw, {"click": ({"index"}, {"index"})}) == raw

    def test_action_fields_reads_real_schemas(self):
        from agent7.tools.browser_agent import action_fields

        try:
            from browser_use import Tools
        except Exception:  # pragma: no cover
            return
        fields = action_fields(Tools())
        assert "selector" in fields["find_elements"][1]
        assert "pattern" in fields["search_page"][1]
