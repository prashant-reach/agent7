"""Embedding model abstraction — generates vector embeddings for memory
storage and retrieval (Qdrant) and rephrase detection (feedback_processor).

Uses the Gemini API via the google-genai SDK (works with both AI Studio
AIzaSy… keys and Vertex Express AQ.… keys). Replaces OpenAI's
text-embedding-3-small after that key's embeddings quota ran out (2026-07-06
incident) — DeepSeek (routed through OpenRouter) remains the LLM for
everything else, this class is the only thing that ever called OpenAI's API.

embed_batch() sends all texts in one embed_content call — confirmed directly
against the real API (not assumed) that gemini-embedding-001 accepts a list
of strings in `contents` and returns one embedding per input, in order.

Caching: identical text + task_type always produces the same vector, so
results are cached in Redis (sha256 key, 24h TTL) when a cache is wired in.
Every user message is embedded at least once for retrieval, and repeated
queries/phrases recur constantly — this saves both latency (~200-400ms per
call) and quota. Cache failures degrade silently to a live API call.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from google import genai
from google.genai.types import EmbedContentConfig

logger = logging.getLogger(__name__)

# Matches QdrantStore.VECTOR_SIZE (sized for OpenAI's text-embedding-3-small)
# so switching providers doesn't require recreating Qdrant's collections.
_OUTPUT_DIMENSIONALITY = 1536

_CACHE_TTL = 60 * 60 * 24  # 24h — embeddings for identical input never change


class EmbeddingService:
    """Generates embeddings using Google's gemini-embedding-001 model."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001", cache: Any = None):
        self._enabled = bool(api_key)
        self.client = genai.Client(api_key=api_key) if self._enabled else None
        self.model = model
        # Optional RedisStore for caching (duck-typed: cache_get/cache_set).
        self._cache = cache

    def _cache_key(self, text: str, task_type: str) -> str:
        digest = hashlib.sha256(f"{self.model}|{task_type}|{text}".encode()).hexdigest()
        return f"emb:{digest}"

    async def _cache_lookup(self, text: str, task_type: str) -> list[float] | None:
        if self._cache is None:
            return None
        try:
            raw = await self._cache.cache_get(self._cache_key(text, task_type))
            if raw:
                return json.loads(raw)
        except Exception:
            logger.debug("Embedding cache read failed", exc_info=True)
        return None

    async def _cache_store(self, text: str, task_type: str, vector: list[float]) -> None:
        if self._cache is None:
            return
        try:
            await self._cache.cache_set(
                self._cache_key(text, task_type), json.dumps(vector), ttl=_CACHE_TTL
            )
        except Exception:
            logger.debug("Embedding cache write failed", exc_info=True)

    async def embed(self, text: str, *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        """Generate an embedding for a single text string.

        task_type distinguishes content being stored (RETRIEVAL_DOCUMENT,
        the default) from a search query (RETRIEVAL_QUERY) — Gemini's
        embeddings are asymmetric, matching the two correctly improves
        retrieval quality over embedding both the same way.
        """
        if not self._enabled or not self.client:
            raise RuntimeError("Embedding service disabled (no Gemini API key)")

        cached = await self._cache_lookup(text, task_type)
        if cached is not None:
            return cached

        response = await self.client.aio.models.embed_content(
            model=self.model,
            contents=text,
            config=EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=_OUTPUT_DIMENSIONALITY,
            ),
        )
        vector = response.embeddings[0].values
        await self._cache_store(text, task_type, vector)
        return vector

    async def embed_batch(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts in a single API call.

        Cached entries are served from Redis; only the misses go to the API
        (in one call), preserving input order in the result.
        """
        if not texts:
            return []
        if not self._enabled or not self.client:
            raise RuntimeError("Embedding service disabled (no Gemini API key)")

        vectors: list[list[float] | None] = []
        misses: list[int] = []
        for i, text in enumerate(texts):
            cached = await self._cache_lookup(text, task_type)
            vectors.append(cached)
            if cached is None:
                misses.append(i)

        if misses:
            response = await self.client.aio.models.embed_content(
                model=self.model,
                contents=[texts[i] for i in misses],
                config=EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=_OUTPUT_DIMENSIONALITY,
                ),
            )
            for idx, emb in zip(misses, response.embeddings):
                vectors[idx] = emb.values
                await self._cache_store(texts[idx], task_type, emb.values)

        return vectors  # type: ignore[return-value]
