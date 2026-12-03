"""Base class for all retrieval strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

from agent7.models.retrieval import RetrievedMemory
from agent7.models.working import WorkingMemoryState


class RetrievalStrategy(ABC):
    """Abstract base for memory retrieval strategies.

    Each strategy receives the query context and returns
    a ranked list of RetrievedMemory candidates.
    """

    name: str = "base"

    @abstractmethod
    async def retrieve(
        self,
        query_embedding: list[float],
        context: WorkingMemoryState,
    ) -> list[RetrievedMemory]:
        """Execute the retrieval strategy and return scored candidates."""
        ...
