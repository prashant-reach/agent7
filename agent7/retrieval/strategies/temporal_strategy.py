"""Temporal retrieval strategy — recent episodes that are actually about
what's being asked.

Previously this ignored the query and returned the user's top-10 episodes
by importance for the last 7 days — so the same "important" episode (a
browser failure, say) rode along in every prompt for a week. Now: fetch a
wider recent window, score each episode by recency × importance × overlap
with the current message/topics, and drop anything that doesn't overlap.
"""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime

from agent7.models.retrieval import RetrievedMemory
from agent7.models.working import WorkingMemoryState
from agent7.retrieval.strategies.base import RetrievalStrategy
from agent7.stores.postgres_store import PostgresStore

_WORD = re.compile(r"[a-z0-9][a-z0-9'\-]{2,}")
_STOP = {
    "the", "and", "for", "you", "your", "with", "that", "this", "from", "have",
    "can", "about", "what", "when", "how", "are", "was", "were", "will", "just",
    "please", "let", "get", "got", "any", "all", "now", "today", "tomorrow",
    "agent", "also", "some", "one", "our", "out", "not", "but", "its", "they",
}
_HALF_LIFE_DAYS = 3.0
_MIN_OVERLAP = 0.12


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if w not in _STOP}


class TemporalStrategy(RetrievalStrategy):
    """Recent episodes for the user, kept only when they overlap the query."""

    name = "temporal"

    def __init__(self, postgres: PostgresStore):
        self.postgres = postgres

    async def retrieve(
        self,
        query_embedding: list[float],
        context: WorkingMemoryState,
    ) -> list[RetrievedMemory]:
        query_terms = _terms(context.current_message or "")
        for topic in context.active_topics or []:
            query_terms |= _terms(str(topic))
        if not query_terms:
            return []

        episodes = await self.postgres.get_episodes_by_user(
            context.user_id, since_days=14, limit=40
        )
        now = datetime.now(UTC)
        scored: list[tuple[float, dict]] = []
        for ep in episodes:
            ep_terms = _terms(ep.get("summary", "")) | {
                t for topic in (ep.get("topics") or []) for t in _terms(str(topic))
            }
            if not ep_terms:
                continue
            overlap = len(query_terms & ep_terms) / max(1, min(len(query_terms), len(ep_terms)))
            if overlap < _MIN_OVERLAP:
                continue
            ts = ep.get("timestamp")
            age_days = 0.0
            if isinstance(ts, datetime):
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=UTC)
                age_days = max(0.0, (now - ts).total_seconds() / 86400)
            recency = math.exp(-age_days * math.log(2) / _HALF_LIFE_DAYS)
            importance = float(ep.get("importance_score") or 0.5)
            scored.append((0.5 * overlap + 0.3 * recency + 0.2 * importance, ep))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            RetrievedMemory(
                memory_id=ep["episode_id"],
                memory_type="episodic",
                content=ep["summary"],
                score=round(score, 4),
                strategy=self.name,
                metadata=ep,
            )
            for score, ep in scored[:6]
        ]
