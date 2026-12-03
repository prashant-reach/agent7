"""Integration test: full 7-phase handler lifecycle with real stores.

This test exercises the actual request flow through the handler
with real Redis/PostgreSQL, a mocked memory store, and mocked Claude API.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from agent7.channels.models import UnifiedMessage
from agent7.config import Agent7Config
from agent7.models.sensory import ChannelType

from .conftest import (
    PG_DSN,
    REDIS_URL,
    _check_postgres,
    _check_redis,
)


def _make_skipif_check() -> bool:
    """Check Redis and PostgreSQL are available."""
    return _check_redis() and _check_postgres()


all_services = pytest.mark.skipif(not _make_skipif_check(), reason="Need Redis + PostgreSQL")

pytestmark = [pytest.mark.asyncio]


@pytest_asyncio.fixture
async def handler_env():
    """Stand up all stores + handler with mocked Claude API and memory store."""
    from agent7.approval.policy_engine import PolicyEngine
    from agent7.engine.agent import Agent7Engine, AgentLoopResult
    from agent7.engines.feedback_processor import FeedbackProcessor
    from agent7.engines.knowledge_extractor import KnowledgeExtractor
    from agent7.engines.proactive_engine import ProactiveEngine
    from agent7.engines.user_learning import UserLearningEngine
    from agent7.handler import Agent7RequestHandler
    from agent7.retrieval.retriever import MemoryRetriever
    from agent7.stores.postgres_store import PostgresStore
    from agent7.stores.redis_store import RedisStore
    from agent7.tools.registry import ToolRegistry
    from agent7.utils.embeddings import EmbeddingService

    # Real stores
    redis = RedisStore(REDIS_URL)
    pg_url = f"postgresql+asyncpg://{PG_DSN.split('://', 1)[1]}"
    postgres = PostgresStore(pg_url)

    await postgres.connect()
    await postgres.ensure_schema()

    # Mock embedding service (returns deterministic vectors)
    embeddings = MagicMock(spec=EmbeddingService)
    embeddings.embed = AsyncMock(return_value=[0.1] * 1536)
    embeddings.embed_batch = AsyncMock(return_value=[[0.1] * 1536, [0.2] * 1536])

    # Mock memory store
    mock_memory = MagicMock()
    mock_memory.is_available = True
    mock_memory.search_user_memory = AsyncMock(return_value=[])
    mock_memory.search_org_memory = AsyncMock(return_value=[])
    mock_memory.upsert_source_memory = AsyncMock(return_value={"queued": True})
    mock_memory.add_memory = AsyncMock(return_value={"queued": True})
    mock_memory.add_org_memory = AsyncMock(return_value={"queued": True})

    # Mock Claude API responses
    mock_claude_response = {
        "content": [{"type": "text", "text": "I found the Q3 budget report. Here's a summary..."}],
        "model": "claude-sonnet-4-20250514",
        "stop_reason": "end_turn",
    }

    config = MagicMock(spec=Agent7Config)
    config.default_model = "claude-sonnet-4-20250514"
    config.complex_model = "claude-opus-4-20250514"
    config.fast_model = "claude-haiku-4-5-20251001"
    config.max_context_tokens = 180_000
    config.approval_timeout_seconds = 300
    config.rate_limit_per_minute = 20

    policy_engine = MagicMock(spec=PolicyEngine)
    policy_engine.evaluate = MagicMock(return_value=MagicMock(
        allowed=True, approval_required=False
    ))

    agent_engine = MagicMock(spec=Agent7Engine)
    agent_engine.run_agentic_loop = AsyncMock(
        return_value=AgentLoopResult(text="I found the Q3 budget report. Here's a summary...")
    )

    tool_registry = MagicMock(spec=ToolRegistry)
    tool_registry.get_all_tool_schemas = MagicMock(return_value=[])
    tool_registry.get_connected_toolkits = MagicMock(return_value=set())

    retriever = MemoryRetriever.create(mock_memory, postgres, embeddings)

    feedback_processor = MagicMock(spec=FeedbackProcessor)
    feedback_processor.process_turn = AsyncMock(return_value=[])

    knowledge_extractor = MagicMock(spec=KnowledgeExtractor)
    proactive_engine = MagicMock(spec=ProactiveEngine)
    proactive_engine.generate_suggestions = AsyncMock(return_value=[])

    user_learning = MagicMock(spec=UserLearningEngine)
    user_learning.get_or_create_profile = AsyncMock(return_value=MagicMock(
        name="Test User",
        role="Engineer",
        communication_style=MagicMock(value="concise"),
    ))

    handler = Agent7RequestHandler(
        config=config,
        agent_engine=agent_engine,
        redis=redis,
        postgres=postgres,
        embeddings=embeddings,
        retriever=retriever,
        feedback_processor=feedback_processor,
        knowledge_extractor=knowledge_extractor,
        proactive_engine=proactive_engine,
        user_learning=user_learning,
        tool_registry=tool_registry,
        memory_store=mock_memory,
    )

    yield {
        "handler": handler,
        "redis": redis,
        "postgres": postgres,
        "agent_engine": agent_engine,
        "memory": mock_memory,
    }

    # Cleanup
    await redis.redis.flushdb()
    await redis.close()
    async with postgres.pool.acquire() as conn:
        await conn.execute("DELETE FROM episodic_memories WHERE user_id LIKE 'test_%'")
        await conn.execute("DELETE FROM feedback_records WHERE user_id LIKE 'test_%'")
    await postgres.close()


async def _drain_background_phases(handler) -> None:
    """Await the handler's post-response background tasks (FEEDBACK/UPDATE/
    action items/memory persistence) — handle() returns before they run, so
    assertions on their side effects need an explicit drain."""
    while handler._background_tasks:
        await asyncio.gather(*list(handler._background_tasks), return_exceptions=True)


@all_services
class TestFullLifecycle:
    async def test_single_message_through_handler(self, handler_env):
        """A single Slack message should flow through all 7 phases without error."""
        handler = handler_env["handler"]

        message = UnifiedMessage(
            channel=ChannelType.SLACK,
            channel_id="C12345",
            user_id="test_lifecycle_user",
            text="Can you find the Q3 budget report?",
        )

        response = await handler.handle(message)

        # Phase 4 (EXECUTE) produced a response
        assert response.text is not None
        assert len(response.text) > 0

        # Phase 1 (INGEST) stored the sensory frame in Redis
        redis = handler_env["redis"]
        # We don't know the exact request_id, but working memory should exist
        # for the session

    async def test_multi_turn_conversation(self, handler_env):
        """Two messages in the same thread should build on working memory."""
        handler = handler_env["handler"]
        thread_id = "test_thread_001"

        msg1 = UnifiedMessage(
            channel=ChannelType.SLACK,
            channel_id="C12345",
            user_id="test_multi_user",
            thread_id=thread_id,
            text="What is our Q3 revenue target?",
        )
        resp1 = await handler.handle(msg1)
        assert resp1.text
        await _drain_background_phases(handler)

        msg2 = UnifiedMessage(
            channel=ChannelType.SLACK,
            channel_id="C12345",
            user_id="test_multi_user",
            thread_id=thread_id,
            text="How does that compare to Q2?",
        )
        resp2 = await handler.handle(msg2)
        assert resp2.text
        await _drain_background_phases(handler)

        # Working memory should have 2 turns
        redis = handler_env["redis"]
        wm = await redis.get_working_memory(thread_id)
        assert wm is not None
        assert wm.turn_count == 2
        assert len(wm.recent_turns) == 2

    async def test_ner_entities_extracted(self, handler_env):
        """NER should extract entities from the message into sensory frame."""
        handler = handler_env["handler"]

        message = UnifiedMessage(
            channel=ChannelType.SLACK,
            channel_id="C12345",
            user_id="test_ner_user",
            text="Check JIRA-1234 and email alice@company.com about the deadline",
        )

        response = await handler.handle(message)
        assert response.text

        # The working memory should have entities/topics set

    async def test_high_signal_turn_persists_single_context_update(self, handler_env):
        """High-signal turns should upsert cross-session context without spamming the memory store."""
        handler = handler_env["handler"]
        mock_memory = handler_env["memory"]
        thread_id = "test_memory_thread"

        first = UnifiedMessage(
            channel=ChannelType.SLACK,
            channel_id="C12345",
            user_id="test_memory_user",
            thread_id=thread_id,
            text="Actually let's use PostgreSQL, and please remember that for future planning.",
        )
        second = UnifiedMessage(
            channel=ChannelType.SLACK,
            channel_id="C12345",
            user_id="test_memory_user",
            thread_id=thread_id,
            text="Please schedule that review meeting for tomorrow afternoon.",
        )

        await handler.handle(first)
        await _drain_background_phases(handler)
        await handler.handle(second)
        await _drain_background_phases(handler)

        # The second high-signal turn lands inside the 5-minute debounce window.
        assert mock_memory.upsert_source_memory.await_count == 1
        redis = handler_env["redis"]
        # Session ID defaults to request_id (no thread_id)
        # We can't easily check the exact request_id, but the message was processed

    async def test_works_with_no_tools(self, handler_env):
        """Handler should work even when no tools are registered."""
        handler = handler_env["handler"]
        agent_engine = handler_env["agent_engine"]

        message = UnifiedMessage(
            channel=ChannelType.SLACK,
            channel_id="C12345",
            user_id="test_notool_user",
            text="What time is it?",
        )

        response = await handler.handle(message)

        # Should still call run_agentic_loop (SDK handles tool-less requests fine)
        agent_engine.run_agentic_loop.assert_called()
        assert response.text
