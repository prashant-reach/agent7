"""Action item tracking — commitments extracted from conversations, emails, meetings."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class ActionItemStatus(str, Enum):
    OPEN = "open"
    COMPLETED = "completed"
    OVERDUE = "overdue"
    CANCELLED = "cancelled"


class ActionItem(BaseModel):
    """A tracked commitment or task extracted from any source."""

    item_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str  # Who is responsible for this
    assigned_by: str | None = None  # Who asked/assigned (nullable)
    description: str
    source_type: str  # 'slack', 'email', 'calendar', 'granola', 'manual'
    source_id: str | None = None  # thread_ts, email_id, event_id, note_id
    source_channel: str | None = None  # Slack channel ID where mentioned
    due_date: datetime | None = None
    status: ActionItemStatus = ActionItemStatus.OPEN
    reminder_count: int = 0
    last_reminded: datetime | None = None
    completed_at: datetime | None = None
    confidence: float = 0.7  # How confident extraction was
    extracted_text: str | None = None  # Original sentence
    created_at: datetime = Field(default_factory=datetime.utcnow)

    def to_db_dict(self) -> dict:
        """Convert to dict for PostgresStore.save_action_item()."""
        return {
            "item_id": self.item_id,
            "user_id": self.user_id,
            "assigned_by": self.assigned_by,
            "description": self.description,
            "source_type": self.source_type,
            "source_id": self.source_id,
            "source_channel": self.source_channel,
            "due_date": self.due_date,
            "status": self.status.value,
            "confidence": self.confidence,
            "extracted_text": self.extracted_text,
        }
