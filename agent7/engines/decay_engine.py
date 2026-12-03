"""Memory decay engine — Ebbinghaus-inspired forgetting curve with reinforcement."""

from __future__ import annotations

import math
from datetime import UTC, datetime


def _as_utc(dt: datetime) -> datetime:
    """Normalize to timezone-aware UTC. Memory timestamps arrive in both
    flavors — Qdrant payloads carry aware ISO strings
    (datetime.now(timezone.utc).isoformat()), older Postgres rows are naive
    UTC — and mixing them in subtraction raises TypeError (this crashed the
    nightly decay_sweep on every run). Naive input is assumed to be UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)

DECAY_RATES = {
    "episodic": 0.05,
    "semantic": 0.005,
    "procedural": 0.01,
    "predictive": 0.03,
}

ACCESS_BOOST_FACTOR = 0.15
GC_THRESHOLD = 0.1  # Below this, memory is a candidate for garbage collection
DORMANT_THRESHOLD = 0.7
FADING_THRESHOLD = 0.3


class MemoryDecayEngine:
    """Applies Ebbinghaus-inspired decay to memories.

    retention = importance * e^(-lambda_eff * days) * access_boost * recency_boost

    Memory states: ACTIVE (>0.7) -> DORMANT (0.3-0.7) -> FADING (0.1-0.3) -> GC (<0.1)
    """

    @staticmethod
    def compute_retention(
        memory_type: str,
        importance_score: float,
        created_at: datetime,
        last_accessed: datetime | None,
        access_count: int,
        confirmation_count: int = 0,
        custom_decay_rate: float | None = None,
    ) -> float:
        """Compute current retention score for a memory."""
        now = datetime.now(UTC)
        days_since_creation = (now - _as_utc(created_at)).total_seconds() / 86400.0

        base_decay = custom_decay_rate or DECAY_RATES.get(memory_type, 0.05)

        # Reinforcement from confirmations slows decay
        reinforcement = math.log(1 + confirmation_count)
        lambda_eff = base_decay / (1 + reinforcement)

        # Access boost (logarithmic to avoid runaway values)
        access_boost = 1 + ACCESS_BOOST_FACTOR * math.log(1 + access_count)

        # Recency boost: recently accessed memories retain better
        recency_boost = 1.0
        if last_accessed:
            days_since_access = (now - _as_utc(last_accessed)).total_seconds() / 86400.0
            recency_boost = 1 + 0.3 * math.exp(-0.1 * days_since_access)

        retention = (
            importance_score
            * math.exp(-lambda_eff * days_since_creation)
            * access_boost
            * recency_boost
        )

        return max(0.0, min(1.0, retention))

    @staticmethod
    def get_memory_state(retention: float) -> str:
        """Classify memory into a lifecycle state."""
        if retention >= DORMANT_THRESHOLD:
            return "active"
        elif retention >= FADING_THRESHOLD:
            return "dormant"
        elif retention >= GC_THRESHOLD:
            return "fading"
        else:
            return "gc_candidate"
