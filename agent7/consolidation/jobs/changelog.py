"""Daily engineering changelog — one polished digest to #engineering each morning.

For each tracked repo it pulls the last 24h of merged PRs (falling back to
raw commits for repos that push straight to main), reports the hard numbers
(count + lines +/-) and who contributed how much, then has the model write a
crisp, well-worded summary + grouped highlights. Numbers and contributors are
computed deterministically from GitHub; the model only does the prose.

Disabled unless AGENT7_CHANGELOG_SLACK_CHANNEL is set and GitHub is wired.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta, timezone
from typing import TYPE_CHECKING

from agent7.org import ORG_NAME

if TYPE_CHECKING:
    from agent7.engine.agent import Agent7Engine
    from agent7.tools.github_stats import GitHubStats
    from agent7.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_IST = timezone(timedelta(hours=5, minutes=30))

# One emoji per repo so the digest scans (example names: edit for your
# repos); anything unlisted falls back to a generic mark.
_REPO_EMOJI = {
    "acme-canvas": ":art:",
    "atlas": ":robot_face:",
    "agent7": ":sparkles:",
    "acme-api-server": ":bank:",
    "acme-app": ":iphone:",
}

SYNTH_PROMPT = """You are the engineering editor writing __ORG_NAME__'s daily changelog
for the whole team (including non-engineers). Below is the last 24 hours of
work per repo (merged PRs, or raw commits where noted). For EACH repo, write:

1. "summary": 1-2 polished sentences in plain English on what actually moved
   forward — the story of the day, not a list. Lead with the most important
   thing. Concrete and specific (name the feature/fix), but readable by a
   non-engineer. No fluff, no "various improvements", no hedging.
2. "highlights": 3-6 short bullet lines, each tagged with a type — write real
   English, not the raw commit title. Types: "feature", "fix", "perf",
   "chore". Merge trivial/duplicate items. Under ~80 chars each.

Do NOT invent anything not in the titles/messages. Be accurate.

Return STRICT JSON keyed by repo:
{"acme-canvas": {"summary": "...", "highlights": [{"type":"feature","text":"..."}]}}
Only include repos present in the input.""".replace("__ORG_NAME__", ORG_NAME)


class ChangelogJob:
    def __init__(
        self,
        github: GitHubStats,
        agent_engine: Agent7Engine,
        tool_registry: ToolRegistry,
        channel: str = "",
        repos: list[str] | None = None,
    ):
        self.github = github
        self.agent = agent_engine
        self.tools = tool_registry
        self.channel = channel
        self.repos = repos or []

    async def _fetch_repo(self, repo: str) -> dict:
        """Combine merged PRs AND commits across ALL branches — not either/or.
        The old logic skipped commits whenever a repo had any merged PR, so
        branch work by people whose commits weren't in a merged PR went
        unreported (2026-07-23: Dana's work missing). Contributors and LOC
        come from the all-branch commit scan (complete, deduped by SHA, no
        PR double-count); merged PRs still feed the highlight titles."""
        pr, commits = await asyncio.gather(
            self.github.repo_changelog(repo, hours=24),
            self.github.repo_commits(repo, hours=24, all_branches=True),
        )
        prs = pr.get("prs") or []
        cmts = commits.get("commits") or []
        if not prs and not cmts:
            return {"repo": repo, "available": True, "source": "none",
                    "pr_count": 0, "commit_count": 0}
        # Prefer commit-derived contributors/LOC (all branches); fall back to
        # PR data only if the commit scan came up empty.
        if cmts:
            additions, deletions = commits.get("additions", 0), commits.get("deletions", 0)
            contributors = commits.get("contributors", [])
        else:
            additions, deletions = pr.get("additions", 0), pr.get("deletions", 0)
            contributors = pr.get("contributors", [])
        return {
            "repo": repo, "available": True, "source": "activity",
            "pr_count": pr.get("pr_count", 0),
            "commit_count": commits.get("commit_count", 0),
            "additions": additions, "deletions": deletions,
            "contributors": contributors,
            "prs": prs, "commits": cmts,
        }

    async def run(self) -> dict:
        if not self.channel or not getattr(self.github, "is_available", False):
            return {"posted": 0, "note": "disabled"}

        # "*" (or an empty list) = cover the WHOLE org — every non-archived
        # repo with recent pushes, discovered live. Explicit repo lists are
        # still honored (2026-07-22: Alex widened this from 5 repos to all).
        repos = self.repos
        if not repos or repos == ["*"]:
            repos = await self.github.list_org_repos(active_within_days=3)
        if not repos:
            return {"posted": 0, "note": "no repos"}

        results = await asyncio.gather(*[self._fetch_repo(r) for r in repos])
        active = [r for r in results if (r.get("pr_count", 0) + r.get("commit_count", 0)) > 0]

        header = f":scroll: *Engineering Changelog*  ·  {datetime.now(_IST).strftime('%A, %B %-d')}"
        if not active:
            quiet = [header, "_Last 24 hours_", "",
                     "Quiet day — no commits or merged PRs across any org repo."]
            aws_section = await self._aws_daily_section()
            if aws_section:
                quiet.append("")
                quiet.extend(aws_section)
            await self._post("\n".join(quiet))
            return {"posted": 1, "repos_with_activity": 0}

        names = await self._login_to_name()

        # Model writes the prose; we own every number and every name.
        raw = []
        for r in active:
            lines = [f"## {r['repo']}"]
            merged = r.get("prs") or []
            if merged:
                lines.append("Merged PRs:")
                for it in merged:
                    lines.append(f"- {it.get('title','')} (+{it.get('additions',0)}/-{it.get('deletions',0)})"
                                 + (f" :: {it['body'][:120]}" if it.get("body") else ""))
            branch_commits = r.get("commits") or []
            if branch_commits:
                lines.append("Commits (all branches, incl. unmerged):")
                for it in branch_commits:
                    lines.append(f"- {it.get('message','')} by {it.get('author','?')} "
                                 f"(+{it.get('additions',0)}/-{it.get('deletions',0)})")
            raw.append("\n".join(lines))
        prose = self._parse(
            (await self.agent.run_agentic_loop(
                system_prompt=SYNTH_PROMPT,
                messages=[{"role": "user", "content": "\n\n".join(raw)[:12000]}],
                tool_schemas=[], max_iterations=1, user_id="system",
            )).text
        )

        total_units = sum(r.get("pr_count", 0) + r.get("commit_count", 0) for r in active)
        total_add = sum(r["additions"] for r in active)
        total_del = sum(r["deletions"] for r in active)
        lines = [
            header,
            f"_Last 24 hours — {total_units} changes, "
            f"+{self._k(total_add)} / −{self._k(total_del)} across "
            f"{len(active)} repo{'s' if len(active) != 1 else ''}_",
        ]

        _TYPE_EMOJI = {"feature": ":sparkles:", "fix": ":bug:", "perf": ":zap:", "chore": ":wrench:"}
        for r in active:
            emoji = _REPO_EMOJI.get(r["repo"], ":package:")
            pc, cc = r.get("pr_count", 0), r.get("commit_count", 0)
            parts = []
            if cc:
                parts.append(f"{cc} commit{'s' if cc != 1 else ''}")
            if pc:
                parts.append(f"{pc} PR{'s' if pc != 1 else ''} merged")
            units = " · ".join(parts) or "0 changes"
            lines.append("")
            lines.append(f"{emoji}  *{r['repo']}*  ·  {units}  ·  "
                         f"+{self._k(r['additions'])} / −{self._k(r['deletions'])}")
            # Contributors — who worked, how much
            contribs = r.get("contributors", [])[:4]
            if contribs:
                who = "  ".join(
                    f"{names.get(c['login'], c['login'])} ({c['count']}, +{self._k(c['additions'])})"
                    for c in contribs
                )
                lines.append(f"   :bust_in_silhouette: {who}")
            block = prose.get(r["repo"], {})
            if block.get("summary"):
                lines.append(f"   {block['summary'].strip()}")
            for h in (block.get("highlights") or [])[:6]:
                em = _TYPE_EMOJI.get(str(h.get("type", "")).lower(), "•")
                lines.append(f"      {em} {str(h.get('text', '')).strip()}")
            if not block:  # model gave nothing — raw fallback, still useful
                for it in (r.get("prs") or r.get("commits") or [])[:5]:
                    lines.append(f"      • {it.get('title') or it.get('message')}")

        aws_section = await self._aws_daily_section()
        if aws_section:
            lines.append("")
            lines.extend(aws_section)

        await self._post("\n".join(lines))
        logger.info("Changelog posted: %d changes across %d repos", total_units, len(active))
        return {"posted": 1, "changes": total_units, "repos_with_activity": len(active)}

    async def _aws_daily_section(self) -> list[str]:
        """Compact daily AWS report appended to the changelog: yesterday's
        gross cost (credits excluded) with top services, plus any ECS service
        whose deployment changed in the last 24h. All numbers deterministic
        from AWS APIs; failures degrade to an omitted section, never break
        the changelog."""
        def _fetch() -> list[str]:
            import os
            from datetime import date, datetime, timedelta

            import boto3

            lines: list[str] = []
            region = os.environ.get("AWS_REGION") or os.environ.get(
                "AWS_DEFAULT_REGION", "ap-south-1"
            )
            # Yesterday's cost, by service (gross — this account runs on credits)
            try:
                ce = boto3.client("ce", region_name="us-east-1")
                y = date.today() - timedelta(days=1)
                resp = ce.get_cost_and_usage(
                    TimePeriod={"Start": y.isoformat(), "End": date.today().isoformat()},
                    Granularity="DAILY", Metrics=["UnblendedCost"],
                    GroupBy=[{"Type": "DIMENSION", "Key": "SERVICE"}],
                    Filter={"Not": {"Dimensions": {"Key": "RECORD_TYPE",
                                                    "Values": ["Credit", "Refund"]}}},
                )
                buckets = {}
                for p in resp.get("ResultsByTime", []):
                    for g in p.get("Groups", []):
                        buckets[g["Keys"][0]] = buckets.get(g["Keys"][0], 0.0) + float(
                            g["Metrics"]["UnblendedCost"]["Amount"]
                        )
                total = sum(buckets.values())
                top = sorted(buckets.items(), key=lambda kv: -kv[1])[:3]
                short = {"Amazon Elastic Container Service": "ECS",
                         "Amazon Relational Database Service": "RDS",
                         "Amazon Virtual Private Cloud": "VPC",
                         "Amazon Elastic Load Balancing": "ELB",
                         "Amazon Elastic Compute Cloud - Compute": "EC2"}
                top_str = ", ".join(f"{short.get(k, k[:18])} ${v:.2f}" for k, v in top if v >= 0.01)
                lines.append(
                    f"   :moneybag: Yesterday's spend: *${total:.2f}* gross "
                    f"(credits cover it) — {top_str}"
                )
            except Exception:
                logger.debug("changelog: cost section failed", exc_info=True)
            # Deploys in the last 24h across all clusters
            try:
                ecs = boto3.client("ecs", region_name=region)
                cutoff = datetime.now(UTC) - timedelta(hours=24)
                deployed, unhealthy = [], []
                for cluster in ecs.list_clusters()["clusterArns"]:
                    arns = ecs.list_services(cluster=cluster, maxResults=10)["serviceArns"]
                    if not arns:
                        continue
                    for svc in ecs.describe_services(cluster=cluster, services=arns)["services"]:
                        primary = next((d for d in svc.get("deployments", [])
                                        if d.get("status") == "PRIMARY"), {})
                        rev = svc.get("taskDefinition", "").rsplit("/", 1)[-1]
                        if primary.get("updatedAt") and primary["updatedAt"] >= cutoff:
                            deployed.append(f"{svc['serviceName']} → {rev}")
                        if svc.get("runningCount") != svc.get("desiredCount") or \
                           primary.get("rolloutState") not in ("COMPLETED", None, ""):
                            unhealthy.append(svc["serviceName"])
                if deployed:
                    lines.append(f"   :rocket: Deployed (24h): {', '.join(deployed[:6])}")
                else:
                    lines.append("   :rocket: No deploys in the last 24h")
                if unhealthy:
                    lines.append(f"   :warning: Needs a look: {', '.join(unhealthy)}")
            except Exception:
                logger.debug("changelog: ecs section failed", exc_info=True)
            return lines

        try:
            body = await asyncio.to_thread(_fetch)
        except Exception:
            return []
        return [":cloud:  *AWS daily*"] + body if body else []

    async def _login_to_name(self) -> dict:
        """Map github_login -> first name, so contributors read as people."""
        out: dict[str, str] = {}
        try:
            for row in await self.tools.postgres.get_all_user_identities():
                login = (row.get("github_login") or "").strip()
                name = (row.get("real_name") or row.get("display_name") or "").split()[:1]
                if login and name:
                    out[login] = name[0]
        except Exception:
            logger.debug("changelog: login->name map unavailable", exc_info=True)
        return out

    @staticmethod
    def _k(n: int) -> str:
        return f"{n/1000:.1f}k" if n >= 1000 else str(n)

    async def _post(self, text: str) -> None:
        try:
            await self.tools.execute_tool("slack_send_message", {"channel": self.channel, "text": text})
        except Exception:
            logger.exception("Changelog post failed")

    @staticmethod
    def _parse(text: str) -> dict:
        try:
            return json.loads(text[text.index("{"):text.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            return {}
