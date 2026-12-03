"""Team trivia / personal nudge job — a private, motivating check-in.

Twice a week Agent 7 DMs each person a short, warm, personal note built from
their own week: what they closed, what they're carrying, how much they leaned
on Agent 7. The goal is motivation and a small smile — never ranking, never
shaming, never a public leaderboard. Everything is a 1:1 DM, so nobody's
numbers are ever put on blast in a channel.

Enabled with AGENT7_TRIVIA_ENABLED=true.
"""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING

from agent7.org import ORG_NAME

if TYPE_CHECKING:
    from agent7.engine.agent import Agent7Engine
    from agent7.stores.postgres_store import PostgresStore
    from agent7.stores.redis_store import RedisStore
    from agent7.tools.github_stats import GitHubStats
    from agent7.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

NUDGE_PROMPT = """You are Agent 7, chief of staff at __ORG_NAME__. Write ONE short, fun, PRIVATE Slack DM to a teammate about their week, using ONLY the real numbers below. This is TRIVIA — it should make them grin, not read like a status report.

The trick: turn a dry number into a SURPRISING, playful comparison or framing. Think of how a good stats-wrapped feels. Examples of the vibe (invent your own, don't copy these):
- "47 PRs this week. That's a merged PR roughly every working hour. Do you sleep?"
- "You closed 9 tasks. If tasks were pull-ups, you'd have a six-pack."
- "You and I talked 22 times this week. At this point you should put me on your org chart."
- "3 tasks closed, 7 still open. The backlog is doing that thing where it stares at you. Want me to knock one out?"

Loose reference points you can riff on (keep comparisons playful, roughly-true, never presented as hard fact): a big novel is ~100k words; Lord of the Rings is ~480k words; a feature film is ~2 hours; a workday is ~8 hours.

Rules:
- Be genuinely warm and encouraging. Celebrate the wins. Never scold, never rank against others, never use "slowest/least/behind". If numbers are low, be light and forward-looking, never guilt-trippy.
- Lead with the most fun/impressive number they have (usually PRs if present, else tasks or how much they leaned on you).
- One or two lines max. Slack mrkdwn (*bold* single asterisk). No emojis. No em dashes (use commas or periods). No "Hey [name]," opener.
- If a metric is 0, just skip it — don't make a joke out of them doing nothing.
- Vary your style and framing every single time. Never sound templated.""".replace("__ORG_NAME__", ORG_NAME)


class TeamTriviaJob:
    def __init__(
        self,
        postgres: PostgresStore,
        agent_engine: Agent7Engine,
        tool_registry: ToolRegistry,
        redis: RedisStore | None = None,
        enabled: bool = False,
        github_stats: GitHubStats | None = None,
    ):
        self.postgres = postgres
        self.agent = agent_engine
        self.tools = tool_registry
        self.redis = redis
        self.enabled = enabled
        self.github = github_stats

    async def run(self) -> dict:
        if not self.enabled:
            return {"sent": 0, "note": "trivia disabled"}

        from agent7.tools.mcp_servers.internal_tools import send_proactive_dm

        # Fetch org GitHub stats once, build a login -> weekly-PR-count map so
        # each person can hear about THEIR OWN PRs (never a ranking).
        gh_by_login: dict[str, int] = {}
        if self.github and self.github.is_available:
            try:
                gh = await self.github.weekly_stats(days=7)
                gh_by_login = {a["login"]: a["count"] for a in gh.get("top_pr_authors", [])}
            except Exception:
                logger.debug("trivia: github fetch failed", exc_info=True)

        identities = await self.postgres.get_all_user_identities()
        sent = 0
        for identity in identities:
            user_id = identity.get("slack_id")
            if not user_id:
                continue
            try:
                # Respect the proactive-message guardrails — one nudge per
                # user per run window, and the global daily cap.
                if self.redis is not None:
                    if await self.redis.check_proactive_cooldown(user_id, "team_trivia", 86400):
                        continue
                    if await self.redis.increment_daily_proactive_count(user_id) > 5:
                        continue

                stats = await self.postgres.get_user_weekly_stats(user_id)
                # Skip totally-empty users who've never interacted — no point
                # DMing a blank nudge to someone not using the system.
                if not any(stats.get(k) for k in ("closed", "open_owned", "assigned_out", "agent7_interactions")):
                    continue

                facts = (
                    f"This week: closed {stats['closed']} tasks, "
                    f"{stats['open_owned']} still on your plate, "
                    f"handed out {stats['assigned_out']} to others, "
                    f"and talked to Agent 7 {stats['agent7_interactions']} times."
                )
                gh_login = str(identity.get("github_login", "") or "")
                if gh_login and gh_login in gh_by_login:
                    facts += f" Merged {gh_by_login[gh_login]} GitHub PRs this week."
                note = (await self.agent.run_agentic_loop(
                    system_prompt=NUDGE_PROMPT,
                    messages=[{"role": "user", "content": facts}],
                    tool_schemas=[],
                    max_iterations=1,
                    user_id=user_id,
                )).text.strip()
                if not note or len(note) < 8:
                    continue

                result = await send_proactive_dm(user_id, note)
                if result.get("ok") or result.get("channel"):
                    sent += 1
                    if self.redis is not None:
                        await self.redis.set_proactive_cooldown(user_id, "team_trivia", 86400)
                    await self.postgres.log_proactive_message(
                        message_id=str(uuid.uuid4()),
                        user_id=user_id,
                        message_type="team_trivia",
                        channel_id=result.get("channel", ""),
                        content_summary=note[:200],
                    )
            except Exception:
                logger.exception("Team trivia DM failed for %s", user_id)

        logger.info("Team trivia: sent %d personal nudges", sent)
        return {"sent": sent}
