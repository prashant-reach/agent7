"""Feedback and contradiction models for the self-learning system."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class FeedbackType(str, Enum):
    EXPLICIT_POSITIVE = "explicit_positive"  # "Thanks, that's perfect"
    EXPLICIT_NEGATIVE = "explicit_negative"  # "No, that's wrong"
    EXPLICIT_CORRECTION = "explicit_correction"  # "Actually, it's X not Y"
    IMPLICIT_ACCEPTANCE = "implicit_acceptance"  # User used output without complaint
    IMPLICIT_REJECTION = "implicit_rejection"  # User re-asked or rephrased
    IMPLICIT_REFINEMENT = "implicit_refinement"  # User asked for adjustments
    APPROVAL_GRANTED = "approval_granted"  # User approved a tool action
    APPROVAL_DENIED = "approval_denied"  # User denied a tool action


class FeedbackRecord(BaseModel):
    """Every piece of user feedback — explicit or implicit.

    Processed by the feedback engine to update memory confidence,
    user profiles, and trigger contradiction resolution.
    """

    feedback_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    user_id: str
    turn_index: int
    feedback_type: FeedbackType
    raw_signal: str  # The actual text/action that constituted feedback
    interpreted_sentiment: float = 0.0  # -1.0 to 1.0
    affected_memory_ids: list[str] = Field(default_factory=list)
    correction_content: str | None = None  # If correction, what's the right answer
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    processed: bool = False


class ContradictionRecord(BaseModel):
    """When new information conflicts with existing knowledge."""

    contradiction_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    existing_fact_id: str
    new_assertion: str
    new_source_session_id: str
    new_source_user_id: str
    detected_at: datetime = Field(default_factory=datetime.utcnow)
    resolution: str | None = None  # "superseded", "rejected", "merged", "flagged"
    resolution_reasoning: str | None = None
    resolved_at: datetime | None = None
    resolver: str = "auto"  # "auto" or user_id
