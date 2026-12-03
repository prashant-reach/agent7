"""Daily engineering changelog job."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.consolidation.jobs.changelog import ChangelogJob

pytestmark = [pytest.mark.asyncio]


def _loop(text):
    r = MagicMock()
    r.text = text
    return r


def _job(channel="C0ENG"):
    github = MagicMock()
    github.is_available = True
    agent7_pr = {
        "repo": "agent7", "available": True, "source": "prs", "pr_count": 2,
        "additions": 1200, "deletions": 30,
        "contributors": [{"login": "alex-dev", "count": 2, "additions": 1200, "deletions": 30}],
        "prs": [{"title": "add changelog job", "author": "alex-dev",
                 "additions": 1100, "deletions": 10, "body": ""},
                {"title": "fix greeting regex", "author": "alex-dev",
                 "additions": 100, "deletions": 20, "body": ""}],
    }
    # atlas has no PRs but has commits (fallback)
    atlas_commits = {
        "repo": "atlas", "available": True, "source": "commits", "pr_count": 0,
        "commit_count": 3, "additions": 300, "deletions": 40,
        "contributors": [{"login": "Dana Park", "count": 3, "additions": 300, "deletions": 40}],
        "commits": [{"message": "tune latency", "author": "Dana Park", "additions": 300, "deletions": 40}],
    }
    empty = {"repo": "x", "available": True, "source": "prs", "pr_count": 0}
    github.repo_changelog = AsyncMock(side_effect=lambda r, **k: agent7_pr if r == "agent7" else empty)
    github.repo_commits = AsyncMock(side_effect=lambda r, **k: atlas_commits if r == "atlas" else {"commit_count": 0})
    agent = MagicMock()
    agent.run_agentic_loop = AsyncMock(return_value=_loop(
        '{"agent7": {"summary": "Shipped the daily changelog job and tightened greetings.",'
        ' "highlights": [{"type":"feature","text":"Daily engineering changelog"},'
        ' {"type":"fix","text":"Greeting recognizer variants"}]},'
        ' "atlas": {"summary": "Latency tuning on the hot path.",'
        ' "highlights": [{"type":"perf","text":"Faster classifier"}]}}'
    ))
    tools = MagicMock()
    tools.execute_tool = AsyncMock(return_value={"ok": True})
    tools.postgres.get_all_user_identities = AsyncMock(return_value=[
        {"github_login": "alex-dev", "real_name": "Alex Jordan Morgan"},
    ])
    return ChangelogJob(github, agent, tools, channel=channel, repos=["agent7", "atlas"]), tools


class TestChangelogJob:
    async def test_high_quality_digest_with_contributors_and_prose(self):
        job, tools = _job()
        result = await job.run()
        assert result["posted"] == 1 and result["repos_with_activity"] == 2
        text = tools.execute_tool.call_args.args[1]["text"]
        # deterministic numbers
        assert "2 PRs" in text and "+1.2k" in text
        # contributor resolved login -> first name
        assert "Alex (2," in text
        # model prose summary + typed highlights
        assert "Shipped the daily changelog job" in text
        assert ":sparkles: Daily engineering changelog" in text

    async def test_commit_fallback_when_no_prs(self):
        job, tools = _job()
        await job.run()
        text = tools.execute_tool.call_args.args[1]["text"]
        # atlas had 0 PRs -> shown via commits
        assert "atlas" in text and "3 commits" in text
        assert ":zap: Faster classifier" in text  # perf highlight

    async def test_quiet_day(self):
        job, tools = _job()
        job.github.repo_changelog = AsyncMock(return_value={"pr_count": 0})
        job.github.repo_commits = AsyncMock(return_value={"commit_count": 0})
        result = await job.run()
        assert result["repos_with_activity"] == 0
        assert "Quiet day" in tools.execute_tool.call_args.args[1]["text"]

    async def test_disabled_without_channel(self):
        job, tools = _job(channel="")
        assert (await job.run())["posted"] == 0
        tools.execute_tool.assert_not_called()


class TestAllReposMode:
    async def test_star_discovers_org_repos_live(self):
        """repos='*' (the new default) covers every active org repo via
        live discovery instead of a hardcoded 5-repo list (2026-07-22)."""
        job, tools = _job()
        job.repos = ["*"]
        job.github.list_org_repos = AsyncMock(
            return_value=["agent7", "atlas", "bse-adapter"])
        out = await job.run()
        job.github.list_org_repos.assert_awaited_once()
        # All discovered repos were fetched (bse-adapter has no activity -> skipped in digest)
        fetched = {c.args[0] for c in job.github.repo_changelog.await_args_list}
        assert fetched == {"agent7", "atlas", "bse-adapter"}
        assert out["posted"] == 1

    async def test_explicit_repo_list_still_honored(self):
        job, _ = _job()
        job.github.list_org_repos = AsyncMock()
        await job.run()
        job.github.list_org_repos.assert_not_awaited()

    async def test_discovery_failure_is_a_clean_skip(self):
        job, tools = _job()
        job.repos = []
        job.github.list_org_repos = AsyncMock(return_value=[])
        out = await job.run()
        assert out == {"posted": 0, "note": "no repos"}
        tools.execute_tool.assert_not_awaited()


class TestAllBranchWork:
    async def test_branch_commits_show_even_when_repo_has_prs(self):
        """A contributor's branch work must appear even if the repo also has
        merged PRs — the old either/or logic dropped it (2026-07-23, Dana)."""
        job, _ = _job()
        # agent7: has PRs (from _job). Give it branch commits by a DIFFERENT
        # person that were NOT in any merged PR.
        job.github.repo_commits = AsyncMock(side_effect=lambda r, **k: {
            "repo": "agent7", "source": "commits", "pr_count": 0,
            "commit_count": 4, "additions": 800, "deletions": 50,
            "contributors": [{"login": "dana-dev", "count": 4,
                              "additions": 800, "deletions": 50}],
            "commits": [{"message": "wip: livekit transcript pipeline",
                         "author": "dana-dev", "additions": 800, "deletions": 50}],
        } if r == "agent7" else {"commit_count": 0, "commits": []})
        merged = await job._fetch_repo("agent7")
        # all_branches scan requested
        assert job.github.repo_commits.await_args.kwargs.get("all_branches") is True
        # Contributors come from the branch commits (Dana), not just PR authors
        assert merged["contributors"][0]["login"] == "dana-dev"
        assert merged["commit_count"] == 4 and merged["pr_count"] == 2
        # Both PRs and branch commits are carried for the digest
        assert merged["prs"] and merged["commits"]
