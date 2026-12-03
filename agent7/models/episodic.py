"""Layer 2: Episodic Memory — specific interaction memories (autobiographical)."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class EmotionalValence(str, Enum):
    VERY_NEGATIVE = "very_negative"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"
    VERY_POSITIVE = "very_positive"


class EpisodicMemory(BaseModel):
    """A single remembered episode from a specific interaction.

    Stored in Qdrant (embedding) + PostgreSQL (structured metadata).
    Subject to importance scoring, decay, and eventual GC.
    """

    episode_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    user_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    summary: str
    participants: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    entities: list[dict] = Field(default_factory=list)
    outcome: str | None = None
    emotional_valence: EmotionalValence = EmotionalValence.NEUTRAL
    user_satisfaction: float | None = None  # 0-1 if measurable
    importance_score: float = 0.5  # 0.0 to 1.0
    confidence: float = 0.8
    access_count: int = 0
    last_accessed: datetime | None = None
    decay_rate: float = 0.05  # Per-memory decay rate
    embedding_id: str | None = None  # Qdrant point ID
    consolidated_into: str | None = None  # If merged into semantic memory
    created_at: datetime = Field(default_factory=datetime.utcnow)
