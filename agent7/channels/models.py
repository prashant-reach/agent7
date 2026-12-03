"""Unified message models that normalize across all channels."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from agent7.models.sensory import ChannelType


class UnifiedMessage(BaseModel):
    """A normalized message from any channel (Slack, WhatsApp, API)."""

    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    channel: ChannelType
    channel_id: str  # Slack channel ID or WhatsApp phone number
    user_id: str  # Normalized user identifier
    thread_id: str | None = None  # Slack thread_ts or WhatsApp conversation ID
    text: str
    # Surrounding channel/thread history, for the model's eyes only. Kept
    # OUT of `text` so retrieval queries, entity extraction and stored
    # memories see what the person actually said — not 30 messages of
    # history (including the bot's own earlier replies) glued in front.
    context_text: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    attachments: list[dict] = Field(default_factory=list)
    raw_event: dict = Field(default_factory=dict)
    metadata: dict = Field(default_factory=dict)


class AgentResponse(BaseModel):
    """The agent's response, ready to be sent back to any channel."""

    text: str
    blocks: list[dict] | None = None  # Slack Block Kit blocks
    attachments: list[dict] = Field(default_factory=list)
    thread_id: str | None = None
    proactive_suggestions: list[dict] = Field(default_factory=list)
    memories_used: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
