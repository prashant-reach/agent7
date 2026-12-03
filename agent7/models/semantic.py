"""Layer 3: Semantic Memory — distilled factual knowledge as graph triples."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class SemanticFact(BaseModel):
    """A single piece of learned knowledge stored as a graph triple.

    Lives in Neo4j (for relationship queries) AND Qdrant (for vector retrieval).
    Subject to confidence scoring, contradiction resolution, and versioning.
    """

    fact_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    subject: str  # "Alice", "staging-env", "deploy-process"
    predicate: str  # "prefers", "runs_on", "requires"
    object: str  # "CSV exports", "Kubernetes 1.28", "VP approval"
    category: str = "general"  # person_preference, org_fact, technical_fact, process_rule
    confidence: float = 0.5  # 0.0 to 1.0
    source_episode_ids: list[str] = Field(default_factory=list)
    first_learned: datetime = Field(default_factory=datetime.utcnow)
    last_confirmed: datetime = Field(default_factory=datetime.utcnow)
    confirmation_count: int = 1
    contradiction_count: int = 0
    is_superseded: bool = False
    superseded_by: str | None = None
    version: int = 1
    tags: list[str] = Field(default_factory=list)
    embedding_id: str | None = None
