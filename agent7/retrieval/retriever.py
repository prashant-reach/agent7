"""Multi-strategy memory retriever with Reciprocal Rank Fusion (RRF).

Uses Qdrant for semantic vector retrieval and PostgreSQL for temporal
recency. Results from both strategies are fused via RRF.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict

from agent7.models.retrieval import RetrievedMemory
from agent7.models.working import WorkingMemoryState
from agent7.observability.context import bind_component, get_trace_context
from agent7.observability.metrics import retrieval_hits_total, retrieval_latency
from agent7.retrieval.strategies.base import RetrievalStrategy
from agent7.retrieval.strategies.qdrant_strategy import QdrantStrategy
from agent7.retrieval.strategies.temporal_strategy import TemporalStrategy
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.qdrant_store import QdrantStore
from agent7.utils.embeddings import EmbeddingService

logger = logging.getLogger(__name__)

# RRF strategy weights — higher = more influence on final ranking
STRATEGY_WEIGHTS = {
    "temporal": 0.7,
    "qdrant": 1.0,
}

RRF_K = 60  # Standard RRF constant


class MemoryRetriever:
    """Runs retrieval strategies in parallel, then fuses results via RRF.

    Uses 2 strategies: Qdrant (vector similarity search) and
    Temporal (PostgreSQL recency queries).
    """

    def __init__(
        self,
        postgres: PostgresStore,
        embeddings: EmbeddingService,
        strategies: list[RetrievalStrategy],
        trace_recorder=None,
    ):
        self.postgres = postgres
        self.embeddings = embeddings
        self.strategies = strategies
        self.trace = trace_recorder

    @classmethod
    def create(
        cls,
        qdrant_store: QdrantStore,
        postgres: PostgresStore,
        embeddings: EmbeddingService,
        trace_recorder=None,
    ) -> MemoryRetriever:
        """Create a retriever with Qdrant + temporal strategies."""
        strategies = [
            QdrantStrategy(qdrant_store, embeddings),
            TemporalStrategy(postgres),
        ]
        return cls(
            postgres=postgres,
            embeddings=embeddings,
            strategies=strategies,
            trace_recorder=trace_recorder,
        )

    async def retrieve(
        self,
        query: str,
        session_context: WorkingMemoryState,
        max_results: int = 15,
    ) -> list[RetrievedMemory]:
        """Main entry point — run all strategies and fuse results."""
        trace_context = get_trace_context()
        bind_component("retriever")

        # Temporal handles search via SQL and doesn't need an embedding, but
        # QdrantStrategy needs a real vector — compute it once here so it's
        # shared rather than each strategy embedding independently.
        try:
            query_embedding = (
                await self.embeddings.embed(query, task_type="RETRIEVAL_QUERY") if query else []
            )
        except Exception:
            logger.debug("Query embedding failed, Qdrant strategy will degrade to no results")
            query_embedding = []

        async def _run_strategy(strategy: RetrievalStrategy):
            started = time.perf_counter()
            try:
                result = await strategy.retrieve(query_embedding, session_context)
                duration_ms = int((time.perf_counter() - started) * 1000)
                return strategy, result, duration_ms, None
            except Exception as exc:
                duration_ms = int((time.perf_counter() - started) * 1000)
                return strategy, exc, duration_ms, exc

        # Run all strategies in parallel
        results = await asyncio.gather(
            *(_run_strategy(strategy) for strategy in self.strategies),
        )

        # Flatten, handling any failed strategies gracefully
        all_candidates: list[RetrievedMemory] = []
        for strategy, result, duration_ms, error in results:
            status = "failed" if error else "success"
            retrieval_latency.labels(strategy=strategy.name).observe(duration_ms / 1000)
            if isinstance(result, Exception):
                logger.warning(
                    "Retrieval strategy '%s' failed: %s", strategy.name, result
                )
                if trace_context and self.trace:
                    await self.trace.record_event(
                        run_id=trace_context.run_id,
                        phase="RETRIEVE",
                        event_type="strategy.completed",
                        status=status,
                        payload={
                            "strategy": strategy.name,
                            "duration_ms": duration_ms,
                            "error": str(result),
                        },
                        duration_ms=duration_ms,
                        sampled_detail=True,
                    )
                continue
            retrieval_hits_total.labels(strategy=strategy.name).inc(len(result))
            if trace_context and self.trace:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="RETRIEVE",
                    event_type="strategy.completed",
                    status=status,
                    payload={
                        "strategy": strategy.name,
                        "duration_ms": duration_ms,
                        "hits": len(result),
                        "memory_ids": [candidate.memory_id for candidate in result[:10]],
                    },
                    duration_ms=duration_ms,
                    sampled_detail=trace_context.sampled_detail,
                )
            all_candidates.extend(result)

        if not all_candidates:
            if trace_context and self.trace:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="RETRIEVE",
                    event_type="retrieval.completed",
                    payload={"hits": 0},
                    sampled_detail=trace_context.sampled_detail,
                )
            return []

        # Deduplicate by memory_id (keep highest score)
        deduplicated = self._deduplicate(all_candidates)

        # Fuse via RRF
        ranked = self._rrf_fusion(deduplicated)
        if trace_context and self.trace:
            await self.trace.record_event(
                run_id=trace_context.run_id,
                phase="RETRIEVE",
                event_type="retrieval.completed",
                payload={
                    "hits": len(ranked[:max_results]),
                    "memory_ids": [candidate.memory_id for candidate in ranked[:max_results]],
                },
                sampled_detail=trace_context.sampled_detail,
            )

        return ranked[:max_results]

    @staticmethod
    def _deduplicate(candidates: list[RetrievedMemory]) -> list[RetrievedMemory]:
        """Keep only the highest-scored version of each memory_id."""
        best: dict[str, RetrievedMemory] = {}
        for c in candidates:
            if c.memory_id not in best or c.score > best[c.memory_id].score:
                best[c.memory_id] = c
        return list(best.values())

    @staticmethod
    def _rrf_fusion(candidates: list[RetrievedMemory]) -> list[RetrievedMemory]:
        """Apply Reciprocal Rank Fusion across all retrieval strategies."""
        # Group by strategy and sort within each group
        by_strategy: dict[str, list[RetrievedMemory]] = defaultdict(list)
        for c in candidates:
            by_strategy[c.strategy].append(c)

        for strategy in by_strategy:
            by_strategy[strategy].sort(key=lambda x: x.score, reverse=True)

        # Compute RRF scores
        rrf_scores: dict[str, float] = defaultdict(float)
        for strategy, items in by_strategy.items():
            weight = STRATEGY_WEIGHTS.get(strategy, 0.5)
            for rank, item in enumerate(items):
                rrf_scores[item.memory_id] += weight / (rank + RRF_K)

        # Apply RRF scores
        id_to_candidate = {c.memory_id: c for c in candidates}
        for memory_id, rrf_score in rrf_scores.items():
            if memory_id in id_to_candidate:
                id_to_candidate[memory_id].score = rrf_score

        return sorted(id_to_candidate.values(), key=lambda x: x.score, reverse=True)
