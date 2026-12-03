"""Task verifier sweep — closes items completed via ANY medium.

User complaint (2026-07-21): "if someone had to reply to an email and they
did reply, agent7 still shows the task as open — it needs to scan all over
to say if something is done or not." The 10-minute completion detector
only reads episodic Slack memories, so work finished in Gmail/Calendar/
Drive was invisible and items sat open forever, polluting every brief.

This sweep runs three times a day (8:00 / 13:00 / 18:00 IST — the first
pass lands before the 9:00 nudger and the 9:30 brief) over ALL open action
items, grouped by assignee, and runs the shared cross-medium evidence
check (Slack + the assignee's own Gmail incl. Sent mail + Calendar +
Drive) as that assignee. Verified-done items are closed with the evidence
logged; "not yet happened" and unverifiable items stay open untouched.

Cost control: per-item 20h re-check cooldown, at most 8 items per user per
run, read-only tools only.
"""

from __future__ import annotations

import logging

from agent7.utils.completion_verify import verify_items_done

logger = logging.getLogger(__name__)

MAX_ITEMS_PER_USER = 8
_CHECK_COOLDOWN = 20 * 3600


class TaskVerifierSweepJob:
    def __init__(self, postgres, redis, agent_engine, tool_registry, identity_resolver=None):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine
        self.tools = tool_registry
        self.resolver = identity_resolver

    async def run(self) -> dict:
        open_items = await self.postgres.get_all_open_action_items(limit=200)
        if not open_items:
            return {"items_checked": 0, "items_closed": 0}

        by_user: dict[str, list[dict]] = {}
        for item in open_items:
            uid = str(item.get("user_id") or "")
            # Only Slack-id-keyed items can be verified as the assignee
            # (Gmail/Drive evidence lives in THEIR account).
            if uid.startswith("U"):
                by_user.setdefault(uid, []).append(item)

        checked = closed = 0
        for slack_id, items in by_user.items():
            fresh = []
            for it in items:
                if not await self.redis.cache_get(f"taskverify:{it.get('item_id')}"):
                    fresh.append(it)
            fresh = fresh[:MAX_ITEMS_PER_USER]
            if not fresh:
                continue

            display_name = slack_id
            if self.resolver:
                try:
                    info = await self.resolver.get_user_info(slack_id)
                    display_name = (info or {}).get("display_name") or (
                        info or {}).get("real_name") or slack_id
                except Exception:  # noqa: BLE001
                    pass

            verdicts = await verify_items_done(
                self.agent, self.tools, slack_id, display_name, fresh,
            )
            for it in fresh:
                iid = str(it.get("item_id"))
                checked += 1
                await self.redis.cache_set(f"taskverify:{iid}", "checked", ttl=_CHECK_COOLDOWN)
                if iid in verdicts["done"]:
                    try:
                        await self.postgres.mark_action_item_completed(iid)
                        closed += 1
                        logger.info(
                            "Task verifier: closed %s for %s — %s",
                            iid, display_name, verdicts["done"][iid],
                        )
                    except Exception:
                        logger.exception("Task verifier: could not close %s", iid)

        logger.info("Task verifier sweep: %d checked, %d closed", checked, closed)
        return {"items_checked": checked, "items_closed": closed}
