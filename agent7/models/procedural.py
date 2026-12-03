"""Layer 4: Procedural Memory — learned workflows and multi-step procedures."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class ProcedureStep(BaseModel):
    """A single step in a learned procedure."""

    step_number: int
    action: str  # "query_api", "check_slack", "summarize"
    description: str
    parameters: dict = Field(default_factory=dict)
    condition: str | None = None  # "if deploy_env == 'production'"
    fallback: str | None = None  # What to do if this step fails


class ProceduralMemory(BaseModel):
    """A learned workflow or procedure.

    Stored in Qdrant (embedding for trigger matching) + PostgreSQL (structured data).
    Tracks success rate to learn which procedures work well.
    """

    procedure_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str  # "check_deploy_status"
    description: str
    trigger_pattern: str  # What kind of request triggers this
    steps: list[ProcedureStep]
    applicable_users: list[str] = Field(default_factory=list)  # Empty = org-wide
    applicable_contexts: list[str] = Field(default_factory=list)
    success_count: int = 0
    failure_count: int = 0
    success_rate: float = 0.0
    avg_execution_time_ms: int = 0
    last_used: datetime | None = None
    last_modified: datetime = Field(default_factory=datetime.utcnow)
    confidence: float = 0.5
    version: int = 1
    source_episode_ids: list[str] = Field(default_factory=list)
    embedding_id: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
