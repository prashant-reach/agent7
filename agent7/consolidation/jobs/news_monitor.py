"""News monitor — surfaces genuinely major events as they happen.

A few times a day it web-searches for big developments in AI, the broader
economy, and startup funding, has the model judge which (if any) are actually
notable enough to interrupt people over, dedupes against what it already
posted, and drops a tight one-liner-per-item into a channel.

The bar is deliberately high: a normal run posts nothing. This is for "OpenAI
just shipped X" / "Fed cut rates" / "$2B round" moments, not a news digest.

Disabled unless AGENT7_NEWS_SLACK_CHANNEL is set.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from datetime import UTC, datetime, timedelta, timezone
from typing import TYPE_CHECKING

from agent7.org import ORG_DESCRIPTION, ORG_NAME

if TYPE_CHECKING:
    from agent7.engine.agent import Agent7Engine
    from agent7.stores.redis_store import RedisStore
    from agent7.tools.registry import ToolRegistry
    from agent7.tools.web_search import WebSearchClient

logger = logging.getLogger(__name__)

# Dedup memory: a rolling list of the stories we've posted in the last week,
# each as {tokens, url, ts}. We match a candidate against it by URL OR by
# headline token-overlap — because the model rewords the SAME story slightly
# each day ("AI wealth platform" vs "AI wealth management"), which defeated
# the old exact-hash dedup (real repeat 2026-07-09: CREST $3.1M reposted).
_SEEN_LIST_KEY = "agent7:news_seen"
_SEEN_TTL = 60 * 60 * 24 * 7  # a week — don't repeat the same story
_SIM_THRESHOLD = 0.5  # Jaccard over significant headline tokens
_SEEN_CAP = 120
_STOPWORDS = frozenset(
    "the a an of for to in on at and or as its is are new first this that with "
    "raises raise raised after over amid via draws plans launches launch".split()
)

# EXAMPLE TOPIC SET: these queries are tuned for a wealth / mutual-fund
# fintech in India (where Agent 7 was first deployed). Replace them with your
# own industry's; the bucket structure carries over, the search terms don't.
# In that world: the team's own industry (wealthtech, fintech, MF, AI-in-finance,
# especially India) gets a LOWER bar than generic global news.
# Each query gets today's date appended at run time (see run()) — search
# engines rank fresh coverage much higher when the query is date-anchored,
# and "today" alone is meaningless to them.
_QUERIES = [
    # the company's own world — lower bar, competitive intel
    "wealthtech OR fintech funding India",
    "mutual fund industry SEBI AMC SIP India",
    "fintech acquisition OR partnership India",
    # Compliance — must never miss
    "SEBI OR RBI circular regulation mutual fund distributor",
    "fintech compliance KYC DPDP India",
    # AI x finance — squarely our lane
    "AI wealth management OR fintech launch funding",
    # Frontier AI — what's latest in AI is a priority
    "OpenAI OR Anthropic OR Google OR Meta AI model release",
    "AI agents OR LLM breakthrough launch",
    # Global macro — high bar
    "Fed OR RBI rate decision markets",
]

# Feed tag per query — shown to the filter model so the frontier-AI rule
# can be structural ("if any [FRONTIER-AI] result is significant, it leads")
# instead of a soft preference it keeps ignoring.
_QUERY_TAGS = {
    _QUERIES[0]: "DOMAIN", _QUERIES[1]: "DOMAIN", _QUERIES[2]: "DOMAIN",
    _QUERIES[3]: "COMPLIANCE", _QUERIES[4]: "COMPLIANCE",
    _QUERIES[5]: "AI-FINANCE",
    _QUERIES[6]: "FRONTIER-AI", _QUERIES[7]: "FRONTIER-AI",
    _QUERIES[8]: "MACRO",
}

# <<TODAY>> is substituted at run time (plain .replace — the JSON braces in
# this template make str.format unusable).
FILTER_PROMPT = """You are the market-intelligence editor for __ORG_NAME__,
__ORG_DESCRIPTION__. Today is <<TODAY>>. Below are raw web
search results. Select only items genuinely worth the team's attention, and write
each one up crisply.

ALREADY POSTED — the team has ALREADY been sent these stories (each line is a
previous headline; the wording may differ from today's coverage). EXCLUDE any
candidate that is the same underlying story in ANY wording, from ANY source —
same company + same event = same story, even syndicated days later:
<<ALREADY_POSTED>>

RECENCY — the hardest rule of all:
- Every result below carries its REAL publish timestamp and is already
  pre-filtered to the last 24 hours. But a fresh ARTICLE about an OLD EVENT is
  still not news: retrospectives, explainers, anniversary pieces, "remember
  when X acquired Y" recaps — EXCLUDE them. The EVENT itself must be new
  (happened in the last day or two). Real failure to avoid: an acquisition
  from two years ago got posted because a fresh article mentioned it.
- Monthly-stats roundups and evergreen content: always exclude.

TWO bars:
- HIGH bar for generic global news (macro, markets): only landmark,
  everyone-is-talking-about-it events. BUT a new frontier AI model (GPT / Claude /
  Gemini / Llama tier), a major capability jump (agents, reasoning), or a big-lab
  launch ALWAYS clears this bar — the team wants those the day they land.
- LOWER bar for __ORG_NAME__'s own world — wealthtech, fintech, wealth management, mutual
  funds / AMCs / SIPs / SEBI, and AI-in-finance (AI copilots, robo-advice, agentic
  finance), especially in India: include notable funding rounds, launches,
  regulations, M&A, and competitor moves even if mid-sized — this is competitive
  intelligence for us.
- LOWEST bar for COMPLIANCE: any SEBI/RBI circular, KYC/AML change, DPDP/data
  rule, or tax change that touches mutual fund distribution, wealth platforms, or
  fintech operations in India — the team must never miss these, even small ones.

Return STRICT JSON:
{"items": [{
  "category": "one of: Fintech, WealthTech, MutualFunds, Compliance, AI, Markets,
    Funding, Macro",
  "headline": "specific, with the key name and number (e.g. 'Groww raises $200M'),
    under 90 chars",
  "what": "1-2 plain sentences: what actually happened, with the concrete numbers.
    Facts only, no interpretation.",
  "why": "ONE sentence: why it matters to __ORG_NAME__ (__ORG_DESCRIPTION__).
    Sharp and non-obvious — a takeaway, not a summary. No hedging, no 'this could
    potentially'. Don't start with 'This'.",
  "source": "the publication domain, e.g. economictimes.com",
  "url": "the full article URL from the search results"
}]}

Rules:
- Max 5 items. Often 0-2. Never pad to hit a number.
- AI FIRST (non-negotiable): results are tagged by feed. If ANY
  [FRONTIER-AI] result is a real model release, major capability jump, or
  big-lab launch, it MUST be included — and as the FIRST item. Only skip
  [FRONTIER-AI] items when they are routine chatter (opinion, minor tooling,
  funding gossip). India MF/fintech items must NEVER crowd out a genuine
  frontier-AI story. [AI-FINANCE] stories also rank high.
- headline must carry the specifics (who, how much, what) — never vague like
  'Fintech sees growth'.
- what = the facts; why = the value. Keep them separate and tight.
- url must be a real link that appeared in the search results, matching source.
- No opinion pieces, listicles, sponsored posts, or rumors. Dedupe near-identical.
- Pick the single best source per story.""".replace("__ORG_NAME__", ORG_NAME).replace(
    "__ORG_DESCRIPTION__", ORG_DESCRIPTION
)

AI_FILTER_PROMPT = """You pick frontier-AI news for a fintech team that wants
to know what's latest in AI the day it lands. Today is <<TODAY>>. Below are
fresh (<24h) results from AI news feeds.

ALREADY POSTED (exclude the same story in any wording):
<<ALREADY_POSTED>>

Select up to 2 items that are REAL events: a model release (GPT/Claude/
Gemini/Llama tier or notable open-source), a major capability jump (agents,
reasoning, coding), or a big-lab product launch. EXCLUDE: opinion, tutorials,
minor tooling, funding gossip, retrospectives about old events. If nothing
qualifies, return {"items": []} — do not pad.

Return STRICT JSON with the same schema:
{"items": [{"category": "AI", "headline": "...", "what": "...", "why": "one
sentence on what it means for an AI-forward fintech team", "source": "...",
"url": "..."}]}"""

# Category → Slack emoji for the digest. Visual anchor per item — reads
# faster than a bold [Tag] prefix.
_CATEGORY_EMOJI = {
    "fintech": ":credit_card:",
    "wealthtech": ":chart_with_upwards_trend:",
    "mutualfunds": ":bar_chart:",
    "compliance": ":scales:",
    "ai": ":robot_face:",
    "markets": ":currency_exchange:",
    "funding": ":moneybag:",
    "macro": ":earth_asia:",
}


class NewsMonitorJob:
    def __init__(
        self,
        web_search: WebSearchClient,
        agent_engine: Agent7Engine,
        tool_registry: ToolRegistry,
        redis: RedisStore,
        channel: str = "",
    ):
        self.web_search = web_search
        self.agent = agent_engine
        self.tools = tool_registry
        self.redis = redis
        self.channel = channel

    async def _google_news(self, query: str, max_items: int = 6) -> list[dict]:
        """Google News RSS for one query, hard-filtered to the last 24h using
        the feed's REAL pubDate. This replaced :online web search, which kept
        resurfacing stale articles the model couldn't reliably date (real
        failure: a two-year-old acquisition posted as news)."""
        import xml.etree.ElementTree as ET
        from email.utils import parsedate_to_datetime

        import httpx

        try:
            async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
                resp = await client.get(
                    "https://news.google.com/rss/search",
                    params={"q": f"{query} when:1d", "hl": "en-IN",
                            "gl": "IN", "ceid": "IN:en"},
                )
                resp.raise_for_status()
            root = ET.fromstring(resp.text)
        except Exception:
            logger.warning("news RSS failed for %r", query, exc_info=True)
            return []

        cutoff = datetime.now(UTC) - timedelta(hours=24)
        out: list[dict] = []
        for item in root.iter("item"):
            try:
                pub = parsedate_to_datetime(item.findtext("pubDate") or "")
            except (TypeError, ValueError):
                continue
            if pub < cutoff:
                continue
            src = item.find("source")
            out.append({
                "title": (item.findtext("title") or "").strip(),
                "url": (item.findtext("link") or "").strip(),
                "source": (src.text if src is not None else "") or "",
                "published": pub.strftime("%Y-%m-%d %H:%M UTC"),
            })
        return out[:max_items]

    async def run(self) -> dict:
        if not self.channel:
            return {"posted": 0, "note": "disabled"}

        now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
        today = now_ist.strftime("%A, %B %d, %Y")

        # All queries concurrently; every result carries a real <24h pubDate.
        batches = await asyncio.gather(*[self._google_news(q) for q in _QUERIES])
        seen_titles: set[str] = set()
        raw_blocks: list[str] = []
        ai_blocks: list[str] = []
        for q, batch in zip(_QUERIES, batches):
            tag = _QUERY_TAGS.get(q, "DOMAIN")
            for r in batch:
                key = r["title"].lower()[:80]
                if not r["title"] or key in seen_titles:
                    continue
                seen_titles.add(key)
                line = (f"- [{tag}] [published {r['published']}] {r['title']} "
                        f"(source: {r['source']}) {r['url']}")
                # Frontier-AI gets its OWN filter call — when mixed into one
                # selection, India MF items crowded it out every run despite
                # explicit priority rules (GPT-5.6 launch was skipped twice).
                if tag == "FRONTIER-AI":
                    ai_blocks.append(line)
                else:
                    raw_blocks.append(line)

        if not raw_blocks and not ai_blocks:
            return {"posted": 0, "note": "no fresh results"}

        # The model sees what was already posted — it recognizes "same story,
        # different wording" far better than token math (real failure: the
        # MF-AUC-overtakes-FIIs story posted 5x across 2 days as "overtakes
        # FII"/"surpass FIIs"/"beats FIIs"/"tops FPIs").
        seen = await self._load_seen()
        posted_block = "\n".join(
            f"- {s['headline']}" for s in seen[-20:] if s.get("headline")
        ) or "- (nothing posted recently)"

        async def _filter(prompt: str, blocks: list[str]) -> list[dict]:
            if not blocks:
                return []
            text = (await self.agent.run_agentic_loop(
                system_prompt=prompt.replace("<<TODAY>>", today)
                                    .replace("<<ALREADY_POSTED>>", posted_block),
                messages=[{"role": "user", "content": "\n\n".join(blocks)[:12000]}],
                tool_schemas=[],
                max_iterations=1,
                user_id="system",
            )).text
            return self._parse_items(text)

        ai_items, other_items = await asyncio.gather(
            _filter(AI_FILTER_PROMPT, ai_blocks),
            _filter(FILTER_PROMPT, raw_blocks),
        )
        # Frontier AI leads the digest; domain items follow.
        items = (ai_items or [])[:2] + (other_items or [])
        if not items:
            return {"posted": 0, "note": "nothing major"}

        # Fuzzy dedup backstop: a story counts as already-seen if it shares a
        # URL, enough headline tokens, or a numeric fingerprint with anything
        # posted in the last week — and with anything already accepted in
        # THIS batch (the searches overlap, so the same story often shows up
        # twice in one run). Primary dedup is the ALREADY_POSTED prompt block.
        fresh = []
        for item in items[:5]:
            headline = str(item.get("headline", "")).strip()
            if not headline:
                continue
            if self._is_duplicate(item, seen):
                logger.info("News dedup: skipping already-seen %r", headline[:60])
                continue
            fresh.append(item)
            seen.append(self._seen_entry(item))  # block within-batch repeats
        if not fresh:
            return {"posted": 0, "note": "all seen"}

        # Post one clean digest message rather than N separate pings — reads
        # as a briefing, not a spammy stream.
        lines = [":newspaper: *Worth knowing*"]
        for item in fresh:
            lines.append("")
            lines.append(self._format_item(item))
        try:
            await self.tools.execute_tool(
                "slack_send_message", {"channel": self.channel, "text": "\n".join(lines)},
            )
            await self._save_seen(seen)
            posted = len(fresh)
        except Exception:
            logger.debug("news post failed", exc_info=True)
            posted = 0

        if posted:
            logger.info("News monitor posted %d item(s) to %s", posted, self.channel)
        return {"posted": posted}

    @staticmethod
    def _format_item(item: dict) -> str:
        """One digest item, built for scanning:

            :bar_chart: *SIP assets hit 40.4% of equity AUM*
            SIP AUM now ₹14.6T, active accounts 104M+.
            _For the company: deepening retail habit — matters for SIP distribution._
            - <url|Source>

        Emoji anchors the category, facts stay plain, the implication is
        italicized and labeled, and the source is its own hyperlinked
        "- Source" line (the word itself is the link)."""
        cat = str(item.get("category", "")).strip()
        headline = str(item.get("headline", "")).strip()
        what = str(item.get("what", item.get("insight", ""))).strip()
        why = str(item.get("why", "")).strip()
        source = str(item.get("source", "")).strip()
        source = source.replace("https://", "").replace("http://", "").strip("/ ")
        url = str(item.get("url", "")).strip()

        emoji = _CATEGORY_EMOJI.get(cat.lower(), ":newspaper:")
        parts = [f"{emoji} *{headline}*"]
        if what:
            parts.append(what)
        if why:
            parts.append(f"_For {ORG_NAME}: {why.rstrip('.')}._")
        if url.startswith("http"):
            parts.append(f"- <{url}|Source>")
        elif source:
            parts.append(f"- {source}")
        return "\n".join(parts)

    @staticmethod
    def _parse_items(text: str) -> list[dict]:
        try:
            start = text.index("{")
            end = text.rindex("}") + 1
            return json.loads(text[start:end]).get("items", [])
        except (ValueError, json.JSONDecodeError):
            return []

    @staticmethod
    def _tokens(headline: str) -> set[str]:
        words = re.findall(r"[a-z0-9$₹.%]+", headline.lower())
        return {w for w in words if len(w) > 1 and w not in _STOPWORDS}

    @staticmethod
    def _norm_url(url: str) -> str:
        u = (url or "").split("?")[0].split("#")[0]
        return u.replace("https://", "").replace("http://", "").replace("www.", "").strip("/ ").lower()

    @staticmethod
    def _numbers(tokens: set[str]) -> set[str]:
        """Distinctive numeric tokens (amounts, percentages) — the most
        stable part of a headline across rewordings. '₹76.41' survives
        'overtakes FII' -> 'tops FPIs'; the verbs don't."""
        return {t for t in tokens if any(ch.isdigit() for ch in t) and len(t) >= 3}

    @classmethod
    def _seen_entry(cls, item: dict) -> dict:
        return {
            "headline": str(item.get("headline", "")).strip()[:120],
            "tokens": sorted(cls._tokens(str(item.get("headline", "")))),
            "url": cls._norm_url(str(item.get("url", ""))),
            "ts": time.time(),
        }

    @classmethod
    def _is_duplicate(cls, item: dict, seen: list[dict]) -> bool:
        toks = cls._tokens(str(item.get("headline", "")))
        nums = cls._numbers(toks)
        url = cls._norm_url(str(item.get("url", "")))
        for s in seen:
            if url and url == s.get("url"):
                return True
            st = set(s.get("tokens", []))
            if not (toks and st):
                continue
            jaccard = len(toks & st) / len(toks | st)
            if jaccard >= _SIM_THRESHOLD:
                return True
            # Numeric fingerprint: same distinctive number + meaningful word
            # overlap = same story, however hard the verbs got reworded.
            if nums and (nums & cls._numbers(st)) and jaccard >= 0.25:
                return True
        return False

    async def _load_seen(self) -> list[dict]:
        try:
            raw = await self.redis.redis.get(_SEEN_LIST_KEY)
            if raw:
                cutoff = time.time() - _SEEN_TTL
                return [s for s in json.loads(raw) if s.get("ts", 0) >= cutoff]
        except Exception:
            logger.debug("news dedup: could not load seen list", exc_info=True)
        return []

    async def _save_seen(self, seen: list[dict]) -> None:
        try:
            await self.redis.redis.set(
                _SEEN_LIST_KEY, json.dumps(seen[-_SEEN_CAP:]), ex=_SEEN_TTL
            )
        except Exception:
            logger.debug("news dedup: could not save seen list", exc_info=True)
