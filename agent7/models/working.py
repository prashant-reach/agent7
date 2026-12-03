"""Layer 1: Working Memory — active scratchpad for the current conversation session."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class AttentionSlot(BaseModel):
    """One item in working memory's fixed-capacity attention buffer (max 7, Miller's Law)."""

    slot_index: int  # 0-6
    source_layer: str  # "episodic", "semantic", "procedural", etc.
    source_id: str
    content_summary: str
    relevance_score: float  # 0.0 to 1.0
    when: str = ""  # YYYY-MM-DD the memory was made, if known
    loaded_at: datetime = Field(default_factory=datetime.utcnow)


class WorkingMemoryState(BaseModel):
    """The complete working memory state for a conversation session.

    Stored in Redis with a 2-hour sliding TTL. Extended on every interaction.
    """

    session_id: str
    user_id: str
    started_at: datetime = Field(default_factory=datetime.utcnow)
    last_activity: datetime = Field(default_factory=datetime.utcnow)
    turn_count: int = 0
    current_goal: str | None = None
    active_topics: list[str] = Field(default_factory=list)
    active_entities: list[dict] = Field(default_factory=list)
    attention_slots: list[AttentionSlot] = Field(default_factory=list)
    current_message: str = ""  # Current user message being processed
    conversation_summary: str = ""  # Rolling summary of older turns
    recent_turns: list[dict] = Field(default_factory=list)  # Last 10 turns, full text
    scratchpad: dict = Field(default_factory=dict)
