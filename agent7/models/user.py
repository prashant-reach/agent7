"""User profile model — learned continuously from interactions."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class CommunicationStyle(str, Enum):
    NEUTRAL = "neutral"  # Default — DB schema defaults to 'neutral'
    CONCISE = "concise"
    DETAILED = "detailed"
    TECHNICAL = "technical"
    NON_TECHNICAL = "non_technical"
    FORMAL = "formal"
    CASUAL = "casual"


class UserProfile(BaseModel):
    """Learned profile of a user. Stored in Neo4j and cached in Redis.

    Updated after every session by the UserLearningEngine.
    """

    user_id: str
    name: str
    email: str | None = None
    role: str | None = None
    department: str | None = None
    timezone: str | None = None

    # Learned preferences
    communication_style: CommunicationStyle = CommunicationStyle.NEUTRAL
    preferred_output_format: str = "markdown"
    preferred_detail_level: float = 0.5  # 0 = minimal, 1 = exhaustive

    # Behavioral patterns
    avg_session_duration_minutes: float = 0
    avg_turns_per_session: float = 0
    peak_activity_hours: list[int] = Field(default_factory=list)
    peak_activity_days: list[int] = Field(default_factory=list)  # 0=Mon
    common_request_types: list[dict] = Field(default_factory=list)

    # Satisfaction tracking
    overall_satisfaction_score: float = 0.5
    satisfaction_trend: str = "stable"  # "improving", "declining", "stable"

    # Interaction history summary
    total_sessions: int = 0
    first_interaction: datetime | None = None
    last_interaction: datetime | None = None

    # Topic expertise (what this user knows about)
    expertise_areas: list[dict] = Field(default_factory=list)

    # Frequently mentioned entities
    frequent_entities: list[dict] = Field(default_factory=list)
