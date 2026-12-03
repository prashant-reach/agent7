"""Browser watches — "tell me when the price of X drops below Y" (Phase 1).

A watch is a recurring browser check with a condition and an optional
follow-up goal. Every tick, due watches run a short browser task that
reports the current value; a cheap model judges the condition against it;
on trigger the requester is DM'd and, if a then-goal exists, it is started
as a normal browser task (which itself confirms purchases with the human).
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You decide whether a monitoring condition is met.
Condition: {condition}
Latest observation (from a browser check): {observation}
Reply with STRICT JSON:
{{"met": true|false, "value": "<the key value observed, short>", "reason": "<one line>"}}"""


class BrowserWatchJob:
    def __init__(self, postgres, redis, agent_engine, runner):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine
        self.runner = runner

    async def run(self) -> dict:
        from agent7.tools.mcp_servers.internal_tools import send_proactive_dm

        if self.runner is None:
            return {"checked": 0, "note": "browser disabled"}
        checked = triggered = 0
        for w in await self.postgres.get_due_browser_watches():
            wid = w["watch_id"]
            try:
                outcome = await self.runner.run(
                    f"{w['check_goal']}\nReport ONLY the current value(s) needed to "
                    f"evaluate: {w['condition']}. Be precise (numbers with currency, "
                    "availability, status text).",
                    w["requester"],
                    task_id=f"bw_{wid}_{uuid.uuid4().hex[:4]}",
                )
                observation = (outcome.get("result") or outcome.get("error") or "")[:1500]
                verdict = await self._judge(w["condition"], observation)
                checked += 1
                fields = {
                    "last_checked": datetime.now(UTC),
                    "last_value": verdict.get("value", "")[:200],
                }
                if verdict.get("met"):
                    triggered += 1
                    fields["status"] = "triggered"
                    fields["triggered_at"] = datetime.now(UTC)
                    await send_proactive_dm(
                        w["requester"],
                        f"*Watch triggered* 🔔 `{wid}`\n{w['condition']}\n"
                        f"Observed: {verdict.get('value', observation[:200])}"
                        + (
                            f"\n\nStarting the follow-up: _{w['then_goal'][:160]}_"
                            if w.get("then_goal")
                            else ""
                        ),
                    )
                    if w.get("then_goal"):
                        self.runner.start(w["then_goal"], w["requester"])
                await self.postgres.update_browser_watch(wid, fields)
            except Exception:
                logger.exception("browser watch %s failed", wid)
                await self.postgres.update_browser_watch(wid, {"last_checked": datetime.now(UTC)})
        logger.info("Browser watches: %d checked, %d triggered", checked, triggered)
        return {"checked": checked, "triggered": triggered}

    async def _judge(self, condition: str, observation: str) -> dict:
        try:
            text = (
                await self.agent.run_agentic_loop(
                    system_prompt=JUDGE_PROMPT.format(condition=condition, observation=observation),
                    messages=[{"role": "user", "content": "Evaluate."}],
                    tool_schemas=[],
                    max_iterations=1,
                    user_id="system",
                )
            ).text
            start, end = text.find("{"), text.rfind("}")
            data = json.loads(text[start : end + 1]) if start != -1 else {}
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {"met": False, "value": observation[:120], "reason": "judge failed"}


def register_browser_watch_tools(registry, postgres) -> None:
    async def browser_watch(
        user_id: str, check_goal: str, condition: str, every_minutes: int = 60, then_goal: str = ""
    ) -> str:
        if len((check_goal or "").strip()) < 8 or len((condition or "").strip()) < 4:
            return ("Error: give what to check (site + item) and the condition "
                    "(e.g. 'price below ₹40,000').")
        wid = f"w_{uuid.uuid4().hex[:6]}"
        await postgres.save_browser_watch(
            {
                "watch_id": wid,
                "requester": user_id,
                "check_goal": check_goal.strip(),
                "condition": condition.strip(),
                "then_goal": (then_goal or "").strip(),
                "every_minutes": max(15, int(every_minutes or 60)),
            }
        )
        return (
            f"Watching `{wid}`: {check_goal.strip()[:100]} — "
            f"every {max(15, int(every_minutes or 60))} min; "
            f"I'll DM you when *{condition.strip()}*"
            + (f", then: {then_goal.strip()[:80]}" if then_goal else "")
            + "."
        )

    async def browser_watch_list(user_id: str) -> str:
        rows = await postgres.list_browser_watches(user_id)
        if not rows:
            return "No active watches."
        return "\n".join(
            f"- [{r['watch_id']}] {r['check_goal'][:80]} — until {r['condition'][:60]} "
            f"(every {r['every_minutes']}m; last: {r.get('last_value') or '—'})"
            for r in rows
        )

    async def browser_watch_stop(watch_id: str) -> str:
        await postgres.update_browser_watch(watch_id, {"status": "stopped"})
        return f"Stopped watch {watch_id}."

    registry.register_custom_tool(
        name="browser_watch",
        description=(
            "Monitor something on a website and notify when a condition is met — "
            "'tell me when the price of X drops below Y', 'when tickets open', 'when "
            "status changes'. Optional then_goal runs a browser task when triggered "
            "(purchases still confirm with the requester)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "check_goal": {
                    "type": "string",
                    "description": "What to open and read, e.g. 'the price of <product> at <url>'.",
                },
                "condition": {
                    "type": "string",
                    "description": "When to notify, e.g. 'price below ₹40,000'.",
                },
                "every_minutes": {
                    "type": "integer",
                    "description": "Check interval (min 15, default 60).",
                },
                "then_goal": {
                    "type": "string",
                    "description": "Optional browser task to run when triggered.",
                },
            },
            "required": ["check_goal", "condition"],
        },
        handler=browser_watch,
    )
    registry.register_custom_tool(
        name="browser_watch_list",
        description="List the requester's active browser watches.",
        input_schema={"type": "object", "properties": {}, "required": []},
        handler=browser_watch_list,
    )
    registry.register_custom_tool(
        name="browser_watch_stop",
        description="Stop a browser watch by id (w_...).",
        input_schema={
            "type": "object",
            "properties": {"watch_id": {"type": "string"}},
            "required": ["watch_id"],
        },
        handler=browser_watch_stop,
    )
