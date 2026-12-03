"""Ingestion pipeline — chunk → embed → store documents into Agent 7's memory.

Supports two backends:
- Legacy: chunk → embed → store in Qdrant (semantic collection)
- Memory store: chunk → store via the Qdrant memory store (embeds internally)
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from datetime import UTC, datetime

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent7.stores.postgres_store import PostgresStore
from agent7.utils.embeddings import EmbeddingService

logger = logging.getLogger(__name__)

# Semantic chunking config
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 50  # Embeddings per API call


class DocumentChunk:
    """Represents a single chunk from a source document."""

    def __init__(
        self,
        text: str,
        source: str,
        source_id: str,
        title: str = "",
        chunk_index: int = 0,
        metadata: dict | None = None,
    ):
        self.chunk_id = str(uuid.uuid4())
        self.text = text
        self.source = source
        self.source_id = source_id
        self.title = title
        self.chunk_index = chunk_index
        self.metadata = metadata or {}
        self.content_hash = hashlib.sha256(text.encode()).hexdigest()


class IngestionPipeline:
    """Chunks documents, generates embeddings, and stores them.

    The pipeline is source-agnostic — each source adapter (Drive, Notion, etc.)
    fetches raw text, and the pipeline handles chunking + embedding + storage.

    Two backends:
    - Legacy (qdrant is set): chunk → embed → Qdrant semantic collection
    - Memory store (memory_store is set): chunk → org_knowledge memories (the store embeds internally)
    """

    def __init__(
        self,
        qdrant,
        postgres: PostgresStore,
        embeddings: EmbeddingService,
        memory_store=None,
    ):
        self.qdrant = qdrant
        self.postgres = postgres
        self.embeddings = embeddings
        self.memory_store = memory_store
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    @property
    def _use_memory_store(self) -> bool:
        return self.memory_store is not None and self.memory_store.is_available

    async def ingest_document(
        self,
        text: str,
        source: str,
        source_id: str,
        title: str = "",
        metadata: dict | None = None,
    ) -> dict:
        """Ingest a single document into memory storage.

        Returns a summary of what was ingested.
        """
        if not text.strip():
            return {"chunks": 0, "status": "empty"}

        # 1. Chunk the document
        chunks = self._chunk_document(text, source, source_id, title, metadata)
        if not chunks:
            return {"chunks": 0, "status": "no_chunks"}

        # 2. Store via backend
        if self._use_memory_store:
            stored = await self._store_memory(chunks, source, title)
        elif self.qdrant is not None:
            stored = await self._store_qdrant(chunks)
        else:
            logger.error(
                "No storage backend available — the memory store is unavailable and Qdrant is not configured. "
                "Dropping %d chunks for '%s'.", len(chunks), title,
            )
            return {"chunks": 0, "status": "no_backend"}

        # 3. Audit log
        await self.postgres.log_memory_audit(
            memory_type="ingestion",
            memory_id=source_id,
            action="ingested",
            reason=f"Source: {source}, Title: {title}, Chunks: {stored}",
        )

        logger.info(
            "Ingested '%s' from %s: %d chunks stored", title, source, stored
        )
        return {"chunks": stored, "source": source, "title": title}

    async def _store_memory(self, chunks: list[DocumentChunk], source: str, title: str) -> int:
        """Store chunks via the memory store as org_knowledge memories."""
        stored = 0
        for chunk in chunks:
            content = chunk.text
            if title:
                content = f"[{title}] {content}"

            memory_type = self._memory_type_for_document(title, chunk.metadata)
            meta = {
                "source": source,
                "source_id": chunk.source_id,
                "title": title,
                "chunk_index": chunk.chunk_index,
                "content_hash": chunk.content_hash,
                **{k: v for k, v in chunk.metadata.items() if isinstance(v, (str, int, float, bool))},
            }

            try:
                await self.memory_store.upsert_source_memory(
                    external_key=f"{source}:{chunk.source_id}:chunk:{chunk.chunk_index}",
                    scope="org",
                    content=content,
                    memory_type=memory_type,
                    metadata=meta,
                    infer=memory_type != "procedural_memory",
                    immutable=memory_type == "procedural_memory",
                    write_policy="best_effort",
                )
                stored += 1
            except Exception:
                logger.exception("Failed to store chunk %s in memory store", chunk.chunk_id)

        return stored

    @staticmethod
    def _memory_type_for_document(title: str, metadata: dict | None) -> str:
        normalized = f"{title} {(metadata or {}).get('doc_type', '')} {(metadata or {}).get('category', '')}".lower()
        procedural_markers = ("runbook", "playbook", "sop", "procedure", "how to", "how-to")
        if any(marker in normalized for marker in procedural_markers):
            return "procedural_memory"
        return "org_knowledge"

    async def _store_qdrant(self, chunks: list[DocumentChunk]) -> int:
        """Store chunks via Qdrant (legacy path)."""
        # Deduplicate against existing content
        chunks = await self._deduplicate(chunks)

        # Embed in batches
        embedded_chunks = await self._embed_chunks(chunks)

        # Store in Qdrant (semantic collection for org knowledge)
        stored = 0
        for chunk, embedding in embedded_chunks:
            await self.qdrant.upsert(
                collection="semantic",
                point_id=chunk.chunk_id,
                vector=embedding,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "source": chunk.source,
                    "source_id": chunk.source_id,
                    "title": chunk.title,
                    "chunk_index": chunk.chunk_index,
                    "content_hash": chunk.content_hash,
                    "ingested_at": datetime.now(UTC).isoformat(),
                    **chunk.metadata,
                },
            )
            stored += 1

        return stored

    async def ingest_batch(
        self, documents: list[dict]
    ) -> dict:
        """Ingest multiple documents.

        Each dict should have: text, source, source_id, title, metadata.
        """
        total_chunks = 0
        errors = 0

        for doc in documents:
            try:
                result = await self.ingest_document(
                    text=doc["text"],
                    source=doc["source"],
                    source_id=doc["source_id"],
                    title=doc.get("title", ""),
                    metadata=doc.get("metadata"),
                )
                total_chunks += result.get("chunks", 0)
            except Exception:
                logger.exception("Failed to ingest document: %s", doc.get("title"))
                errors += 1

        return {
            "documents": len(documents),
            "total_chunks": total_chunks,
            "errors": errors,
        }

    def _chunk_document(
        self,
        text: str,
        source: str,
        source_id: str,
        title: str,
        metadata: dict | None,
    ) -> list[DocumentChunk]:
        """Split a document into semantic chunks."""
        raw_chunks = self.splitter.split_text(text)

        return [
            DocumentChunk(
                text=chunk_text,
                source=source,
                source_id=source_id,
                title=title,
                chunk_index=i,
                metadata=metadata or {},
            )
            for i, chunk_text in enumerate(raw_chunks)
        ]

    async def _deduplicate(
        self, chunks: list[DocumentChunk]
    ) -> list[DocumentChunk]:
        """Remove chunks that already exist (by content hash). Qdrant-only."""
        unique = []
        for chunk in chunks:
            existing = await self.qdrant.scroll_all(
                collection="semantic",
                limit=1,
                filters={"content_hash": chunk.content_hash},
            )
            if not existing:
                unique.append(chunk)

        skipped = len(chunks) - len(unique)
        if skipped:
            logger.debug("Deduplication skipped %d existing chunks", skipped)

        return unique

    async def _embed_chunks(
        self, chunks: list[DocumentChunk]
    ) -> list[tuple[DocumentChunk, list[float]]]:
        """Generate embeddings for chunks in batches. Qdrant-only."""
        results = []

        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            texts = [c.text for c in batch]
            embeddings = await self.embeddings.embed_batch(texts)

            for chunk, embedding in zip(batch, embeddings):
                results.append((chunk, embedding))

        return results
