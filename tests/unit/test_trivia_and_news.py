"""Tests for the team-trivia and news-monitor jobs + GitHub stats helper."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.consolidation.jobs.news_monitor import NewsMonitorJob
from agent7.consolidation.jobs.team_trivia import TeamTriviaJob
from agent7.tools.github_stats import GitHubStats


def _loop_result(text):
    r = MagicMock()
    r.text = text
    return r


class TestTeamTrivia:
    def _job(self, enabled=True):
        postgres = AsyncMock()
        postgres.get_all_user_identities = AsyncMock(return_value=[
            {"slack_id": "U1"}, {"slack_id": "U2"},
        ])
        postgres.get_user_weekly_stats = AsyncMock(return_value={
            "days": 7, "closed": 5, "open_owned": 3, "assigned_out": 2, "agent7_interactions": 14,
        })
        postgres.log_proactive_message = AsyncMock()
        agent = MagicMock()
        agent.run_agentic_loop = AsyncMock(return_value=_loop_result("Strong week — 5 closed. Nice momentum."))
        redis = MagicMock()
        redis.check_proactive_cooldown = AsyncMock(return_value=False)
        redis.increment_daily_proactive_count = AsyncMock(return_value=1)
        redis.set_proactive_cooldown = AsyncMock()
        return TeamTriviaJob(postgres, agent, MagicMock(), redis=redis, enabled=enabled), postgres

    @pytest.mark.asyncio
    async def test_sends_private_dm_per_user_not_channel(self):
        job, _ = self._job()
        with patch(
            "agent7.tools.mcp_servers.internal_tools.send_proactive_dm",
            new=AsyncMock(return_value={"ok": True, "channel": "D1"}),
        ) as dm:
            result = await job.run()
        assert result["sent"] == 2
        # DM'd both users individually; recipients are user IDs, not a channel
        assert {c.args[0] for c in dm.call_args_list} == {"U1", "U2"}

    @pytest.mark.asyncio
    async def test_noop_when_disabled(self):
        job, _ = self._job(enabled=False)
        result = await job.run()
        assert result["sent"] == 0

    @pytest.mark.asyncio
    async def test_skips_users_with_no_activity(self):
        job, postgres = self._job()
        postgres.get_user_weekly_stats = AsyncMock(return_value={
            "closed": 0, "open_owned": 0, "assigned_out": 0, "agent7_interactions": 0,
        })
        with patch(
            "agent7.tools.mcp_servers.internal_tools.send_proactive_dm",
            new=AsyncMock(return_value={"ok": True}),
        ) as dm:
            result = await job.run()
        assert result["sent"] == 0
        dm.assert_not_called()


class TestNewsMonitor:
    def _job(self, channel="#news", seen=False):
        web = MagicMock()
        web.is_available = True
        agent = MagicMock()
        agent.run_agentic_loop = AsyncMock(return_value=_loop_result(
            '{"items": [{"category": "AI", "headline": "OpenAI ships GPT-6", '
            '"what": "Biggest model jump in years.", '
            '"why": "resets the frontier for agentic products", '
            '"source": "x.com", "url": "https://x.com/gpt6"}]}'
        ))
        tools = MagicMock()
        tools.execute_tool = AsyncMock(return_value={"ok": True})
        redis = MagicMock()
        redis.redis = MagicMock()
        # Fuzzy dedup: seen list holds the GPT-6 story already when seen=True.
        seen_list = (
            '[{"tokens": ["openai", "ships", "gpt6"], "url": "x.com/gpt6", "ts": 9999999999}]'
            if seen else None
        )
        redis.redis.get = AsyncMock(return_value=seen_list)
        redis.redis.set = AsyncMock()
        job = NewsMonitorJob(web, agent, tools, redis, channel=channel)
        # RSS fetch mocked with a real-timestamped fresh item
        job._google_news = AsyncMock(return_value=[{
            "title": "OpenAI ships GPT-6 - TechCrunch",
            "url": "https://x.com/gpt6",
            "source": "TechCrunch",
            "published": "2026-07-10 04:00 UTC",
        }])
        return job, tools, redis

    @pytest.mark.asyncio
    async def test_posts_major_news(self):
        job, tools, redis = self._job()
        result = await job.run()
        assert result["posted"] == 1
        # One digest message: emoji anchor, bold headline, plain facts,
        # italic labeled implication, hyperlinked "- Source" line
        text = tools.execute_tool.call_args.args[1]["text"]
        assert ":robot_face: *OpenAI ships GPT-6*" in text
        assert "Biggest model jump in years." in text
        assert "_For Acme: resets the frontier for agentic products._" in text
        assert "- <https://x.com/gpt6|Source>" in text
        redis.redis.set.assert_awaited()  # dedup list persisted for next time

    def test_reworded_same_story_is_deduped(self):
        """Real repeat 2026-07-09: 'CREST raises $3.1M pre-seed for AI wealth
        platform' reposted as '...AI wealth management' — the old exact-hash
        dedup missed it. Token-overlap must catch the reword."""
        seen = [NewsMonitorJob._seen_entry(
            {"headline": "CREST raises $3.1M pre-seed for AI wealth platform", "url": ""}
        )]
        reworded = {"headline": "CREST raises $3.1M pre-seed for AI wealth management", "url": ""}
        assert NewsMonitorJob._is_duplicate(reworded, seen) is True

    def test_same_url_is_deduped_regardless_of_headline(self):
        seen = [NewsMonitorJob._seen_entry(
            {"headline": "Totally different words here", "url": "https://et.com/a?utm=x"}
        )]
        same_url = {"headline": "Nothing alike at all zebra", "url": "http://www.et.com/a"}
        assert NewsMonitorJob._is_duplicate(same_url, seen) is True

    def test_aggressive_reword_caught_by_numeric_fingerprint(self):
        """Real repeats (2026-07-10): 'MF AUC ₹76.41L cr overtakes FII' posted
        5x as 'surpass FIIs'/'beats FIIs'/'tops FPIs' — verbs and even the
        entity abbreviation changed, but ₹76.41 survived every reword."""
        seen = [NewsMonitorJob._seen_entry(
            {"headline": "MF AUC beats FIIs at ₹76.41 lakh cr first time", "url": ""}
        )]
        reworded = {"headline": "MF AUC hits ₹76.41 lk cr, tops FPIs for first time", "url": ""}
        assert NewsMonitorJob._is_duplicate(reworded, seen) is True

    def test_already_posted_headlines_reach_the_filter_prompt(self):
        """The primary dedup is the model seeing what was already posted."""
        entry = NewsMonitorJob._seen_entry(
            {"headline": "Choice International gets ₹9bn from NHIS", "url": "https://x.com/a"}
        )
        assert entry["headline"].startswith("Choice International")

    def test_genuinely_different_story_is_not_deduped(self):
        seen = [NewsMonitorJob._seen_entry(
            {"headline": "CREST raises $3.1M pre-seed for AI wealth", "url": "https://a.com/1"}
        )]
        other = {"headline": "Groww acquires Fisdom for $150M all-cash", "url": "https://b.com/2"}
        assert NewsMonitorJob._is_duplicate(other, seen) is False

    def test_format_item_structures_the_bit(self):
        out = NewsMonitorJob._format_item({
            "category": "Fintech", "headline": "Groww raises $200M at $8B",
            "what": "Raised at $8B valuation ahead of IPO.",
            "why": "signals wealthtech maturity",
            "source": "economictimes.com",
            "url": "https://economictimes.com/x",
        })
        lines = out.split("\n")
        assert lines[0] == ":credit_card: *Groww raises $200M at $8B*"
        assert lines[1] == "Raised at $8B valuation ahead of IPO."
        assert lines[2] == "_For Acme: signals wealthtech maturity._"
        assert lines[3] == "- <https://economictimes.com/x|Source>"

    def test_format_item_without_url_falls_back_to_plain_source(self):
        out = NewsMonitorJob._format_item({
            "category": "Compliance", "headline": "SEBI tightens KYC norms",
            "what": "New circular effective Aug 1.",
            "why": "distributor onboarding flows need an update",
            "source": "sebi.gov.in",
        })
        assert out.startswith(":scales: *SEBI tightens KYC norms*")
        assert "_For Acme: distributor onboarding flows need an update._" in out
        assert out.endswith("- sebi.gov.in")

    def test_format_item_tolerates_old_insight_schema(self):
        # A cached/partial model reply using the old schema must still render
        out = NewsMonitorJob._format_item({
            "category": "AI", "headline": "X launches Y",
            "insight": "Something notable happened.",
            "source": "x.com",
        })
        assert ":robot_face: *X launches Y*" in out
        assert "Something notable happened." in out

    @pytest.mark.asyncio
    async def test_skips_already_posted(self):
        job, tools, _ = self._job(seen=True)
        result = await job.run()
        assert result["posted"] == 0
        tools.execute_tool.assert_not_called()

    @pytest.mark.asyncio
    async def test_noop_without_channel(self):
        job, tools, _ = self._job(channel="")
        assert (await job.run())["posted"] == 0
        tools.execute_tool.assert_not_called()

    def test_parse_items_tolerates_prose_around_json(self):
        items = NewsMonitorJob._parse_items('Here you go: {"items": [{"headline": "x"}]} done')
        assert items == [{"headline": "x"}]

    @pytest.mark.asyncio
    async def test_recency_date_is_injected_everywhere(self):
        """Regression: week-old stories were published because the filter
        model had no idea what day it was and queries weren't date-anchored.
        Today's date (IST) must reach both the search queries and the
        filter prompt."""
        from datetime import datetime, timedelta, timezone

        job, tools, _ = self._job()
        await job.run()

        now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
        # Every search query got the date anchor appended
        for call in job.web_search.search.call_args_list:
            assert now_ist.strftime("%B %d %Y") in call.args[0]
        # The filter prompt names today and the marker was substituted
        prompt = job.agent.run_agentic_loop.call_args.kwargs["system_prompt"]
        assert "<<TODAY>>" not in prompt
        assert now_ist.strftime("%A, %B %d, %Y") in prompt
        assert "last 24 hours" in prompt


class TestGitHubStats:
    def test_unavailable_without_token_or_org(self):
        assert GitHubStats("", "internal").is_available is False
        assert GitHubStats("tok", "").is_available is False
        assert GitHubStats("tok", "internal").is_available is True

    @pytest.mark.asyncio
    async def test_weekly_stats_parses_merged_prs(self):
        payload = {"total_count": 7, "items": [
            {"user": {"login": "alice"}}, {"user": {"login": "alice"}}, {"user": {"login": "bob"}},
        ]}
        resp = MagicMock()
        resp.json.return_value = payload
        resp.raise_for_status = MagicMock()
        ctx = AsyncMock()
        ctx.__aenter__.return_value.get = AsyncMock(return_value=resp)
        with patch("agent7.tools.github_stats.httpx.AsyncClient", return_value=ctx):
            stats = await GitHubStats("tok", "internal").weekly_stats(days=7)
        assert stats["merged_prs"] == 7
        assert stats["top_pr_authors"][0] == {"login": "alice", "count": 2}
