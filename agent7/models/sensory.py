"""Layer 0: Sensory Buffer — raw unprocessed input from the current API call."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class ChannelType(str, Enum):
    SLACK = "slack"
    WHATSAPP = "whatsapp"
    API = "api"
    EMAIL = "email"


class SensoryFrame(BaseModel):
    """A single sensory snapshot from one API call.

    Stored in Redis with TTL of 5 minutes. At request end, salient items
    are promoted to working memory; the rest auto-expire.
    """

    frame_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    request_id: str
    session_id: str
    user_id: str
    channel: ChannelType
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    raw_message: str
    detected_language: str = "en"
    sentiment_score: float = 0.0  # -1.0 (negative) to 1.0 (positive)
    extracted_entities: list[dict] = Field(default_factory=list)
    tool_calls: list[dict] = Field(default_factory=list)
    tool_results: list[dict] = Field(default_factory=list)
    response_text: str = ""
    latency_ms: int = 0
