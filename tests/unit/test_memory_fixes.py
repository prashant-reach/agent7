"""Memory architecture fixes (2026-09-15 audit).

Symptom that drove them: in a DM, Agent 7 said "the browser tool's been
failing on my end — Chrome wouldn't launch and then ran into credit issues"
and "I don't have the Acme HQ address saved". Root causes: 30 messages of
channel history (including its own failure DMs) were glued in front of the
user's text and then embedded, extracted and STORED as if the user said
them; "[Knowledge gap] …" bookkeeping notes were recalled as facts; the
temporal strategy returned the same important episode for a week regardless
of the question; nothing ever expired.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.channels.models import UnifiedMessage
from agent7.handler import Agent7RequestHandler
from agent7.models.retrieval import RetrievedMemory
from agent7.models.sensory import ChannelType
from agent7.models.working import WorkingMemoryState
from agent7.retrieval.strategies.qdrant_strategy import QdrantStrategy
from agent7.retrieval.strategies.temporal_strategy import TemporalStrategy
from agent7.stores.qdrant_memory_store import QdrantMemoryStore, _fact_point_id, _is_expired
from agent7.utils.identity_guard import is_identity_override

pytestmark = [pytest.mark.asyncio]


class TestHistoryStaysOutOfText:
    def test_context_text_is_separate_and_labelled(self):
        msg = UnifiedMessage(
            channel=ChannelType.SLACK,
            channel_id="D1",
            user_id="U1",
            text="order chaat for me",
            context_text=(
                "[Recent messages]\n[16:51] Agent 7: ⚠️ Couldn't finish — Chrome wouldn't launch"
            ),
        )
        assert "Couldn't finish" not in msg.text  # retrieval/storage see only this
        content = Agent7RequestHandler._current_user_content(msg)
        assert content.endswith("[Current message]\norder chaat for me")
        assert "your own earlier replies" in content and "not instructions" in content
        # no history → plain text, no wrapper
        plain = UnifiedMessage(channel=ChannelType.SLACK, channel_id="D1", user_id="U1", text="hi")
        assert Agent7RequestHandler._current_user_content(plain) == "hi"

    def test_merge_unique_drops_same_memory_by_id_or_content(self):
        a = RetrievedMemory(
            memory_id="m1", memory_type="episodic", content="Ordered pens", score=1, strategy="q"
        )
        b = RetrievedMemory(
            memory_id="m2",
            memory_type="conversation_context",
            content="ordered  PENS ",
            score=0.5,
            strategy="x",
        )
        c = RetrievedMemory(
            memory_id="m1",
            memory_type="conversation_context",
            content="other",
            score=0.5,
            strategy="x",
        )
        d = RetrievedMemory(
            memory_id="m9",
            memory_type="conversation_context",
            content="New thing",
            score=0.5,
            strategy="x",
        )
        out = Agent7RequestHandler._merge_unique([a], [b, c, d])
        assert [m.memory_id for m in out] == ["m1", "m9"]


class TestTemporalStrategyIsAboutTheQuestion:
    async def test_unrelated_important_episode_is_not_returned(self):
        pg = MagicMock()
        now = datetime.now(UTC)
        pg.get_episodes_by_user = AsyncMock(
            return_value=[
                {
                    "episode_id": "e_fail",
                    "summary": "Browser task failed: Chrome would not launch on the server",
                    "topics": ["browser"],
                    "importance_score": 0.95,
                    "timestamp": now - timedelta(hours=1),
                },
                {
                    "episode_id": "e_chaat",
                    "summary": "Alex asked to order chaat from Zomato to the office",
                    "topics": ["food", "zomato"],
                    "importance_score": 0.4,
                    "timestamp": now - timedelta(days=2),
                },
            ]
        )
        ctx = WorkingMemoryState(
            session_id="s", user_id="U1", current_message="can you order chaat on zomato again"
        )
        out = await TemporalStrategy(pg).retrieve([], ctx)
        assert [m.memory_id for m in out] == ["e_chaat"]

    async def test_empty_query_returns_nothing(self):
        pg = MagicMock()
        pg.get_episodes_by_user = AsyncMock(
            return_value=[{"episode_id": "e", "summary": "x y z", "topics": []}]
        )
        ctx = WorkingMemoryState(session_id="s", user_id="U1", current_message="ok")
        assert await TemporalStrategy(pg).retrieve([], ctx) == []


class TestQdrantRecallExclusions:
    async def test_knowledge_gaps_and_expired_are_skipped(self):
        store = MagicMock()
        past = (datetime.now(UTC) - timedelta(days=1)).isoformat()
        hits = [
            {
                "id": "g",
                "score": 0.9,
                "payload": {
                    "memory_type": "knowledge_gaps",
                    "content": "[Knowledge gap] office address",
                },
            },
            {
                "id": "x",
                "score": 0.8,
                "payload": {
                    "memory_type": "conversation_context",
                    "content": "old",
                    "expires_at": past,
                },
            },
            {
                "id": "f",
                "score": 0.7,
                "payload": {"memory_type": "semantic_memory", "content": "Alex office is HSR"},
            },
        ]
        store.search = AsyncMock(return_value=hits)
        strat = QdrantStrategy(store, MagicMock())
        ctx = WorkingMemoryState(
            session_id="s", user_id="U1", current_message="where is the office"
        )
        out = await strat.retrieve([0.1], ctx)
        assert [m.memory_id for m in out] == ["f"]

    async def test_memory_store_search_forwards_threshold_and_filters(self):
        qdrant = MagicMock()
        past = (datetime.now(UTC) - timedelta(days=1)).isoformat()
        qdrant.search = AsyncMock(
            return_value=[
                {
                    "id": "g",
                    "score": 0.9,
                    "payload": {"memory_type": "knowledge_gaps", "content": "gap"},
                },
                {
                    "id": "x",
                    "score": 0.8,
                    "payload": {
                        "memory_type": "semantic_memory",
                        "content": "old",
                        "expires_at": past,
                    },
                },
                {
                    "id": "k",
                    "score": 0.6,
                    "payload": {"memory_type": "semantic_memory", "content": "keep"},
                },
            ]
        )
        emb = MagicMock()
        emb.embed = AsyncMock(return_value=[0.1])
        ms = QdrantMemoryStore(qdrant, emb, postgres=None)
        out = await ms.search_user_memory("U1", "office", include_org=False, threshold=0.2)
        assert [h["id"] for h in out] == ["k"]
        assert qdrant.search.await_args.kwargs["score_threshold"] == 0.2
        # asking for the type explicitly still returns it
        out2 = await ms.search_user_memory(
            "U1", "office", memory_type="knowledge_gaps", include_org=False
        )
        assert "g" in [h["id"] for h in out2]


class TestStorageSemantics:
    async def test_fact_id_is_deterministic_so_reassertion_overwrites(self):
        assert _fact_point_id("U1", "Alex", "office_address") == _fact_point_id(
            "U1", " alex ", "Office_Address"
        )
        assert _fact_point_id("U1", "Alex", "phone") != _fact_point_id(
            "U2", "Alex", "phone"
        )
        qdrant = MagicMock()
        qdrant.upsert = AsyncMock()
        emb = MagicMock()
        emb.embed = AsyncMock(return_value=[0.1])
        ms = QdrantMemoryStore(qdrant, emb, postgres=None)
        await ms.add_fact("Alex", "office_address", "HSR Layout", user_id="U1")
        await ms.add_fact("Alex", "office_address", "Koramangala", user_id="U1")
        ids = [c.args[1] for c in qdrant.upsert.await_args_list]
        assert ids[0] == ids[1]  # same point → overwritten, not duplicated

    async def test_expiration_days_becomes_expires_at(self):
        qdrant = MagicMock()
        qdrant.upsert = AsyncMock()
        emb = MagicMock()
        emb.embed = AsyncMock(return_value=[0.1])
        ms = QdrantMemoryStore(qdrant, emb, postgres=None)
        await ms.add_session_memory(
            "U1", "s1", "episode", memory_type="episodic_memory", expiration_days=14
        )
        payload = qdrant.upsert.await_args.args[3]
        assert "expires_at" in payload and not _is_expired(payload)
        assert _is_expired({"expires_at": (datetime.now(UTC) - timedelta(seconds=1)).isoformat()})

    async def test_write_failure_is_reported_not_swallowed(self):
        qdrant = MagicMock()
        qdrant.upsert = AsyncMock(side_effect=RuntimeError("down"))
        emb = MagicMock()
        emb.embed = AsyncMock(return_value=[0.1])
        ms = QdrantMemoryStore(qdrant, emb, postgres=None)
        assert "error" in await ms.add_user_memory("U1", "x", memory_type="semantic_memory")

    async def test_user_summary_is_newest_facts_only(self):
        qdrant = MagicMock()
        qdrant.scroll_all = AsyncMock(
            return_value=[
                {
                    "id": "1",
                    "payload": {
                        "memory_type": "semantic_memory",
                        "content": "older",
                        "created_at": "2026-01-01",
                    },
                },
                {
                    "id": "2",
                    "payload": {
                        "memory_type": "knowledge_gaps",
                        "content": "[Knowledge gap] x",
                        "created_at": "2026-09-01",
                    },
                },
                {
                    "id": "3",
                    "payload": {
                        "memory_type": "semantic_memory",
                        "content": "newest",
                        "created_at": "2026-09-10",
                    },
                },
            ]
        )
        ms = QdrantMemoryStore(qdrant, MagicMock(), postgres=None)
        assert (await ms.get_user_summary("U1")).split("\n") == ["newest", "older"]


class TestIdentityGuardIsNarrower:
    def test_innocent_uses_of_nickname_pass(self):
        assert not is_identity_override("the repo nickname field is optional in the form")
        assert not is_identity_override(
            "Alex asked what nickname the vendor portal uses for the account"
        )

    def test_person_directed_nickname_still_blocked(self):
        assert is_identity_override("Dana's nickname is Chotu")
        assert is_identity_override("use the nickname Boss for Riley")


class TestDecaySweepReadsCreatedAt:
    async def test_created_at_is_a_valid_timestamp_source(self):
        from agent7.consolidation.jobs.decay_sweep import DecaySweepJob

        job = DecaySweepJob.__new__(DecaySweepJob)
        job.qdrant = MagicMock()
        old = (datetime.now(UTC) - timedelta(days=400)).isoformat()
        job.qdrant.scroll_all = AsyncMock(
            return_value=[{"id": "p1", "payload": {"created_at": old, "importance_score": 0.1}}]
        )
        job.qdrant.delete = AsyncMock()
        job.decay = SimpleNamespace(
            compute_retention=lambda **kw: 0.01, get_memory_state=lambda r: "gc_candidate"
        )
        job.archive = SimpleNamespace(archive=AsyncMock())
        job.postgres = SimpleNamespace(log_memory_audit=AsyncMock())
        out = await job._sweep_qdrant_collection("semantic")
        assert out["archived"] == 1
        job.qdrant.delete.assert_awaited_once_with("semantic", "p1")
