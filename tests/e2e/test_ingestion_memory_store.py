"""E2E tests for the IngestionPipeline with the Qdrant memory-store backend.

Tests document chunking → memory-store storage flow. Requires Qdrant,
PostgreSQL, and a Gemini API key (the store embeds content itself).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agent7.ingestion.pipeline import DocumentChunk, IngestionPipeline
from agent7.utils.embeddings import EmbeddingService

from .conftest import requires_infra

pytestmark = [pytest.mark.asyncio]


class TestIngestionPipelineMemoryStore:
    """Test document ingestion through the memory-store path."""

    @requires_infra
    async def test_ingest_document_stores_chunks(self, memory_store, postgres_store):
        """A document should be chunked and stored via the memory store."""
        embeddings = MagicMock(spec=EmbeddingService)

        pipeline = IngestionPipeline(
            qdrant=None,
            postgres=postgres_store,
            embeddings=embeddings,
            memory_store=memory_store,
        )

        text = (
            "Agent 7 Architecture Overview\n\n"
            "Agent 7 uses a 7-phase request lifecycle: INGEST, RETRIEVE, ASSEMBLE, "
            "EXECUTE, FEEDBACK, UPDATE, and CONSOLIDATE. Each phase handles a specific "
            "aspect of processing user requests.\n\n"
            "The memory system has 6 layers: L0 Sensory Buffer (transient), L1 Working "
            "Memory (Redis, 2h TTL), L2 Episodic Memory (recent events), L3 Semantic "
            "Memory (facts and knowledge), L4 Procedural Memory (how-to knowledge), "
            "and L5 Meta Memory (self-awareness).\n\n"
            "The retrieval system uses Reciprocal Rank Fusion to combine results from "
            "multiple strategies. Currently it uses Qdrant for semantic vector retrieval "
            "and PostgreSQL for temporal recency queries."
        )

        result = await pipeline.ingest_document(
            text=text,
            source="confluence",
            source_id="arch-doc-001",
            title="Agent 7 Architecture",
            metadata={"team": "platform"},
        )

        assert result["chunks"] > 0, f"Expected at least 1 chunk, got: {result}"
        assert result["source"] == "confluence"
        assert result["title"] == "Agent 7 Architecture"

    @requires_infra
    async def test_ingest_empty_document_returns_zero(self, memory_store, postgres_store):
        """Empty text should be skipped without error."""
        embeddings = MagicMock(spec=EmbeddingService)

        pipeline = IngestionPipeline(
            qdrant=None,
            postgres=postgres_store,
            embeddings=embeddings,
            memory_store=memory_store,
        )

        result = await pipeline.ingest_document(
            text="   ",
            source="notion",
            source_id="empty-001",
        )

        assert result["chunks"] == 0
        assert result["status"] == "empty"

    @requires_infra
    async def test_ingest_batch_multiple_documents(self, memory_store, postgres_store):
        """Batch ingestion should process multiple documents."""
        embeddings = MagicMock(spec=EmbeddingService)

        pipeline = IngestionPipeline(
            qdrant=None,
            postgres=postgres_store,
            embeddings=embeddings,
            memory_store=memory_store,
        )

        documents = [
            {
                "text": "Onboarding guide: new employees should set up Slack, GitHub, and Jira on day one.",
                "source": "notion",
                "source_id": "onboarding-001",
                "title": "Onboarding Guide",
            },
            {
                "text": "Incident response: page the on-call engineer, create a war room channel, start a timeline.",
                "source": "confluence",
                "source_id": "incident-001",
                "title": "Incident Response",
            },
        ]

        result = await pipeline.ingest_batch(documents)

        assert result["documents"] == 2
        assert result["total_chunks"] >= 2
        assert result["errors"] == 0


class TestIngestionPipelineChunking:
    """Test the chunking logic (no external deps needed)."""

    def test_chunk_document_splits_text(self):
        """Long text should be split into multiple chunks."""
        embeddings = MagicMock(spec=EmbeddingService)
        pipeline = IngestionPipeline(
            qdrant=None,
            postgres=MagicMock(),
            embeddings=embeddings,
        )

        # Create text longer than CHUNK_SIZE (1000 chars)
        text = "This is a sentence about testing. " * 100  # ~3400 chars

        chunks = pipeline._chunk_document(
            text=text,
            source="test",
            source_id="test-001",
            title="Test Doc",
            metadata={"key": "value"},
        )

        assert len(chunks) > 1, "Expected multiple chunks for long text"
        assert all(isinstance(c, DocumentChunk) for c in chunks)
        assert all(c.source == "test" for c in chunks)
        assert all(c.source_id == "test-001" for c in chunks)
        assert chunks[0].chunk_index == 0
        assert chunks[1].chunk_index == 1

    def test_chunk_document_preserves_metadata(self):
        """Chunk metadata should include the original metadata."""
        embeddings = MagicMock(spec=EmbeddingService)
        pipeline = IngestionPipeline(
            qdrant=None,
            postgres=MagicMock(),
            embeddings=embeddings,
        )

        chunks = pipeline._chunk_document(
            text="Short document text for testing purposes.",
            source="drive",
            source_id="doc-002",
            title="Short Doc",
            metadata={"author": "alice", "department": "engineering"},
        )

        assert len(chunks) == 1
        assert chunks[0].metadata["author"] == "alice"
        assert chunks[0].metadata["department"] == "engineering"

    def test_chunk_document_generates_content_hash(self):
        """Each chunk should have a unique content hash."""
        embeddings = MagicMock(spec=EmbeddingService)
        pipeline = IngestionPipeline(
            qdrant=None,
            postgres=MagicMock(),
            embeddings=embeddings,
        )

        text = "Chunk one content. " * 60 + "\n\n" + "Chunk two content. " * 60

        chunks = pipeline._chunk_document(
            text=text,
            source="test",
            source_id="hash-test",
            title="Hash Test",
            metadata=None,
        )

        hashes = [c.content_hash for c in chunks]
        assert len(hashes) == len(set(hashes)), "Content hashes should be unique"

    def test_use_memory_store_property(self):
        """_use_memory_store should be True when memory_store is available."""
        mock_memory = MagicMock()
        mock_memory.is_available = True

        pipeline = IngestionPipeline(
            qdrant=None,
            postgres=MagicMock(),
            embeddings=MagicMock(),
            memory_store=mock_memory,
        )

        assert pipeline._use_memory_store is True

    def test_use_memory_store_false_when_no_store(self):
        """_use_memory_store should be False when memory_store is None."""
        pipeline = IngestionPipeline(
            qdrant=None,
            postgres=MagicMock(),
            embeddings=MagicMock(),
        )

        assert pipeline._use_memory_store is False
