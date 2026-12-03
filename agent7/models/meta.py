"""Layer 5: Meta-Memory — self-awareness of knowledge state."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class MetaMemoryType(str, Enum):
    KNOWN_UNKNOWN = "known_unknown"  # We know we don't know this
    UNCERTAINTY_ZONE = "uncertainty_zone"  # We know something but aren't sure
    FAILURE_PATTERN = "failure_pattern"  # We keep getting this wrong
    KNOWLEDGE_GAP = "knowledge_gap"  # Detected gap in a domain
    STALE_KNOWLEDGE = "stale_knowledge"  # Knowledge hasn't been confirmed recently


class MetaMemoryEntry(BaseModel):
    """Memory about memory — self-awareness of the agent's knowledge state.

    Tracks what Agent 7 knows it doesn't know, where it's uncertain,
    and what kinds of queries it tends to fail on.
    """

    entry_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    meta_type: MetaMemoryType
    domain: str  # "infrastructure", "finance", "hr", etc.
    description: str
    related_fact_ids: list[str] = Field(default_factory=list)
    related_episode_ids: list[str] = Field(default_factory=list)
    severity: float = 0.5  # 0-1, how much this gap matters
    occurrence_count: int = 1
    last_occurrence: datetime = Field(default_factory=datetime.utcnow)
    resolution_strategy: str | None = None  # "ask_user", "check_confluence", "query_api"
    is_resolved: bool = False
    resolved_at: datetime | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
