"""Run the browser benchmark locally against real sites.

    .venv/bin/python scripts/run_browser_benchmark.py --ids 10,15 --runs 1

Uses the local .env (real OpenRouter/Slack keys) and a local Chrome profile
under ./.browser-profile. Placeholders like {typeform_url} must be filled in
benchmarks/browser_tasks.local.yaml (gitignored) before a task can run;
tasks with unfilled placeholders are skipped. Results append to
benchmarks/results.jsonl for the acceptance tally.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class _Redis:
    def __init__(self):
        self.d: dict[str, str] = {}

    async def cache_get(self, k):
        return self.d.get(k)

    async def cache_set(self, k, v, ttl=None):
        self.d[k] = v


class _Postgres:
    def __init__(self):
        self.tasks: dict[str, dict] = {}

    async def save_browser_task(self, t):
        self.tasks[t["task_id"]] = dict(t)

    async def update_browser_task(self, tid, f):
        self.tasks.setdefault(tid, {}).update(f)

    async def get_browser_task(self, tid):
        return self.tasks.get(tid)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--requester", default="")
    ap.add_argument(
        "--live-dm", action="store_true", help="really DM the requester (default: print)"
    )
    args = ap.parse_args()

    import yaml
    from dotenv import dotenv_values

    from agent7.config import Agent7Config
    from agent7.tools.browser_agent import BrowserGoalRunner
    from agent7.tools.browser_vault import BrowserVault

    env = dotenv_values(ROOT / ".env")
    import os

    for k, v in env.items():
        os.environ.setdefault(k, v or "")
    cfg = Agent7Config(_env_file=str(ROOT / ".env"))
    cfg.browser_profile_dir = str(ROOT / ".browser-profile")
    Path(cfg.browser_profile_dir).mkdir(parents=True, exist_ok=True)

    tasks = yaml.safe_load((ROOT / "benchmarks" / "browser_tasks.yaml").read_text())["tasks"]
    local = ROOT / "benchmarks" / "browser_tasks.local.yaml"
    fills = yaml.safe_load(local.read_text()) if local.exists() else {}
    wanted = {int(x) for x in args.ids.split(",") if x.strip()} if args.ids else None

    runner = BrowserGoalRunner(cfg, _Redis(), _Postgres(), BrowserVault(cfg.browser_vault_secret))
    requester = args.requester or env.get("AGENT7_BENCHMARK_SLACK_ID", "") or "U_BENCHMARK"

    # Never DM a real person from a benchmark run (2026-09-15: failure reports
    # landed in Alex's DM and the chat model then quoted them as reasons
    # to refuse new tasks). Handoffs auto-decline so purchase tasks stop at
    # the confirm step, which is exactly the point where a human would.
    if not args.live_dm:
        async def _print_dm(user_id, text, screenshot=None):
            print(f"    [DM->{user_id}] {text[:300].replace(chr(10), ' | ')}")

        async def _auto_reply(task_id, user_id, timeout):
            print("    [handoff] auto-replying 'no'")
            return "no"

        async def _print_login(user_id, site, task_id):
            print(f"    [login-request->{user_id}] {site} (not sent)")

        async def _no_vault(user_id, site, timeout):
            print("    [vault] no login provided (benchmark)")
            return False

        runner._dm = _print_dm
        runner._wait_human = _auto_reply
        runner._wait_details = _auto_reply
        runner._dm_login_request = _print_login
        runner._wait_vault = _no_vault
    out = ROOT / "benchmarks" / "results.jsonl"

    for t in tasks:
        if wanted and t["id"] not in wanted:
            continue
        goal = t["goal"]
        missing = re.findall(r"\{(\w+)\}", goal)
        if any(m not in fills for m in missing):
            print(f"[{t['id']}] skipped — fill {missing} in {local.name}")
            continue
        goal = goal.format(**fills)
        for r in range(args.runs):
            t0 = time.time()
            res = await runner.run(goal, requester, task_id=f"bench_{t['id']}_{r}")
            rec = {
                "id": t["id"],
                "run": r,
                "success": res.get("success"),
                "steps": res.get("steps"),
                "cost_usd": res.get("cost_usd"),
                "seconds": round(time.time() - t0, 1),
                "error": res.get("error", ""),
                "at": datetime.now(UTC).isoformat(),
            }
            out.open("a").write(json.dumps(rec) + "\n")
            print(
                f"[{t['id']}#{r}] {'OK ' if rec['success'] else 'FAIL'} {rec['steps']} steps "
                f"${rec['cost_usd'] or 0:.2f} {rec['seconds']}s {rec['error'][:80]}"
            )


if __name__ == "__main__":
    asyncio.run(main())
