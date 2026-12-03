"""Retrieval models used by the multi-strategy memory retriever."""

from pydantic import BaseModel, Field


class RetrievedMemory(BaseModel):
    """A single memory retrieved by the multi-strategy retrieval system."""

    memory_id: str
    memory_type: str  # "episodic", "semantic", "procedural", "meta"
    content: str  # Human-readable summary
    score: float  # Relevance score (higher = more relevant)
    strategy: str  # Which retrieval strategy found this
    metadata: dict = Field(default_factory=dict)
