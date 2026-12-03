"""Layer 6: Predictive Memory — forward-looking patterns and anticipation."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class TemporalPattern(str, Enum):
    DAILY = "daily"
    WEEKLY = "weekly"
    BIWEEKLY = "biweekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    EVENT_TRIGGERED = "event_triggered"


class PredictivePattern(BaseModel):
    """A learned anticipatory pattern that enables proactive suggestions.

    Example: "On Monday mornings, user asks for weekend incident summaries."
    Stored in PostgreSQL (durable) + Redis hot cache (for fast lookup).
    """

    pattern_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str | None = None  # None = org-wide pattern
    description: str
    trigger_type: TemporalPattern
    trigger_details: dict = Field(default_factory=dict)
    predicted_action: str  # What the user will likely ask for
    confidence: float = 0.5
    observation_count: int = 1
    correct_prediction_count: int = 0
    last_triggered: datetime | None = None
    next_expected: datetime | None = None
    proactive_message_template: str | None = None
    is_active: bool = True
    created_at: datetime = Field(default_factory=datetime.utcnow)
