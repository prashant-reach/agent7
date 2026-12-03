"""Integration tests for PostgresStore — real PostgreSQL connection."""

from __future__ import annotations

import uuid
from datetime import datetime

import pytest

from agent7.models.episodic import EmotionalValence, EpisodicMemory
from agent7.models.feedback import FeedbackRecord, FeedbackType

from .conftest import postgres_available

pytestmark = [pytest.mark.asyncio, postgres_available]


class TestSchema:
    async def test_ensure_schema_idempotent(self, postgres_store):
        await postgres_store.ensure_schema()  # Should not raise


class TestEpisodicMemory:
    async def test_save_and_query_episode(self, postgres_store):
        episode = EpisodicMemory(
            episode_id=f"test_ep_{uuid.uuid4().hex[:8]}",
            session_id="test_sess_001",
            user_id="test_user_pg",
            summary="Discussed Q3 budget allocations with the finance team",
            participants=["test_user_pg", "finance_lead"],
            topics=["budget", "Q3"],
            outcome="Decided to increase engineering budget by 10%",
            emotional_valence=EmotionalValence.POSITIVE,
            importance_score=0.8,
        )
        await postgres_store.save_episode(episode)

        episodes = await postgres_store.get_episodes_by_user("test_user_pg")
        assert len(episodes) >= 1
        found = [e for e in episodes if e["episode_id"] == episode.episode_id]
        assert len(found) == 1
        assert found[0]["summary"] == episode.summary

    async def test_get_recent_episodes_cross_user(self, postgres_store):
        for i, uid in enumerate(["test_user_a", "test_user_b"]):
            ep = EpisodicMemory(
                episode_id=f"test_recent_{i}_{uuid.uuid4().hex[:8]}",
                session_id=f"test_sess_{i}",
                user_id=uid,
                summary=f"Episode from user {uid}",
                participants=[uid],
                topics=["testing"],
            )
            await postgres_store.save_episode(ep)

        all_recent = await postgres_store.get_recent_episodes(days=1, limit=100)
        user_ids = {e["user_id"] for e in all_recent}
        assert "test_user_a" in user_ids
        assert "test_user_b" in user_ids

    async def test_mark_episode_accessed(self, postgres_store):
        ep_id = f"test_access_{uuid.uuid4().hex[:8]}"
        ep = EpisodicMemory(
            episode_id=ep_id,
            session_id="test_sess",
            user_id="test_user_access",
            summary="Access tracking test",
        )
        await postgres_store.save_episode(ep)
        await postgres_store.mark_episode_accessed(ep_id)

        episodes = await postgres_store.get_episodes_by_user("test_user_access")
        found = [e for e in episodes if e["episode_id"] == ep_id]
        assert found[0]["access_count"] >= 1

    async def test_mark_episode_consolidated(self, postgres_store):
        ep_id = f"test_consol_{uuid.uuid4().hex[:8]}"
        ep = EpisodicMemory(
            episode_id=ep_id,
            session_id="test_sess",
            user_id="test_user_consol",
            summary="Consolidation test",
        )
        await postgres_store.save_episode(ep)
        await postgres_store.mark_episode_consolidated(ep_id, "fact_123")

        episodes = await postgres_store.get_episodes_by_user("test_user_consol")
        found = [e for e in episodes if e["episode_id"] == ep_id]
        assert found[0]["consolidated_into"] == "fact_123"


class TestFeedback:
    async def test_save_and_query_feedback(self, postgres_store):
        feedback = FeedbackRecord(
            feedback_id=f"test_fb_{uuid.uuid4().hex[:8]}",
            session_id="test_sess_fb",
            user_id="test_user_fb",
            turn_index=2,
            feedback_type=FeedbackType.EXPLICIT_POSITIVE,
            raw_signal="Thanks, that was perfect!",
            interpreted_sentiment=0.8,
        )
        await postgres_store.save_feedback(feedback)

        unprocessed = await postgres_store.get_unprocessed_feedback()
        found = [f for f in unprocessed if f["feedback_id"] == feedback.feedback_id]
        assert len(found) == 1
        assert found[0]["interpreted_sentiment"] == 0.8

    async def test_mark_feedback_processed(self, postgres_store):
        fb_id = f"test_fb_proc_{uuid.uuid4().hex[:8]}"
        feedback = FeedbackRecord(
            feedback_id=fb_id,
            session_id="test_sess",
            user_id="test_user_fb_proc",
            turn_index=1,
            feedback_type=FeedbackType.EXPLICIT_NEGATIVE,
            raw_signal="That's not right",
            interpreted_sentiment=-0.7,
        )
        await postgres_store.save_feedback(feedback)
        await postgres_store.mark_feedback_processed(fb_id)

        unprocessed = await postgres_store.get_unprocessed_feedback()
        assert all(f["feedback_id"] != fb_id for f in unprocessed)


class TestJobLedger:
    async def test_job_lifecycle(self, postgres_store):
        job_id = f"test_job_{uuid.uuid4().hex[:8]}"
        await postgres_store.record_job_start(job_id, "test_episode_extraction")
        await postgres_store.record_job_complete(job_id, {"episodes_created": 5})

    async def test_job_failure(self, postgres_store):
        job_id = f"test_job_fail_{uuid.uuid4().hex[:8]}"
        await postgres_store.record_job_start(job_id, "test_failing_job")
        await postgres_store.record_job_failure(job_id, "Connection timeout")


class TestAuditLog:
    async def test_log_memory_audit(self, postgres_store):
        await postgres_store.log_memory_audit(
            memory_type="episodic",
            memory_id="test_mem_001",
            action="created",
            reason="New episode from session",
            actor="test_system",
            new_value={"summary": "test episode"},
        )
        # Verify no exception — audit log is append-only


class TestMem0Support:
    async def test_memory_source_index_roundtrip(self, postgres_store):
        external_key = f"test_source_{uuid.uuid4().hex[:8]}"
        await postgres_store.upsert_memory_source_index(
            external_key=external_key,
            memory_id="mem_123",
            scope="user",
            user_id="test_user_pg",
            run_id=None,
            memory_type="semantic_memory",
            content_hash="hash_123",
            metadata={"source": "test"},
        )

        row = await postgres_store.get_memory_source_index(external_key)
        assert row is not None
        assert row["memory_id"] == "mem_123"
        assert row["scope"] == "user"

    async def test_memory_semantic_state_roundtrip(self, postgres_store):
        memory_id = f"sem_{uuid.uuid4().hex[:8]}"
        await postgres_store.upsert_memory_semantic_state(
            memory_id=memory_id,
            user_id="test_user_pg",
            confidence=0.82,
            confirmation_count=3,
            contradiction_count=1,
            stale=False,
            confidence_recalculated_at=datetime.utcnow(),
        )

        state = await postgres_store.get_memory_semantic_state(memory_id)
        assert state is not None
        assert state["confidence"] == pytest.approx(0.82)
        assert state["confirmation_count"] == 3

    async def test_memory_write_queue_lifecycle(self, postgres_store):
        queue_id = await postgres_store.enqueue_memory_write(
            op="add_user_memory",
            payload={"user_id": "test_user_pg", "content": "hello", "memory_type": "semantic_memory"},
            priority="critical",
        )

        # Use a large limit to tolerate accumulated test rows from prior runs
        due = await postgres_store.get_due_memory_writes(limit=1000)
        ids = {item["id"] for item in due}
        assert queue_id in ids

        claimed = await postgres_store.claim_memory_write(queue_id)
        assert claimed is True

        await postgres_store.mark_memory_write_failed(queue_id, "temporary", retry_delay_seconds=1)
        due_after_retry = await postgres_store.get_due_memory_writes(limit=1000)
        assert any(item["id"] == queue_id for item in due_after_retry) is False


class TestGoalThreads:
    async def test_goal_thread_roundtrip(self, postgres_store):
        session_id = f"goal_sess_{uuid.uuid4().hex[:8]}"
        await postgres_store.upsert_goal_thread(
            session_id=session_id,
            user_id="test_goal_user",
            channel_id="C123",
            thread_id="thread-123",
            title="Close the onboarding rollout this week",
            status="active",
            summary="Initial goal capture",
            next_step="Draft the rollout note",
            source_message="Help me close the onboarding rollout this week",
            last_user_message="Help me close the onboarding rollout this week",
        )

        row = await postgres_store.get_goal_thread(session_id)
        assert row is not None
        assert row["title"] == "Close the onboarding rollout this week"
        assert row["next_step"] == "Draft the rollout note"

        active = await postgres_store.list_active_goal_threads("test_goal_user", limit=10)
        assert any(goal["session_id"] == session_id for goal in active)

        await postgres_store.mark_goal_thread_completed(
            session_id,
            summary="Rollout wrapped up",
        )
        completed = await postgres_store.get_goal_thread(session_id)
        assert completed is not None
        assert completed["status"] == "completed"
        assert completed["summary"] == "Rollout wrapped up"


class TestActionItemDeduplication:
    async def test_save_action_item_reuses_open_duplicate(self, postgres_store):
        user_id = f"test_action_user_{uuid.uuid4().hex[:6]}"
        description = f"Send board update {uuid.uuid4().hex[:6]}"
        due_date = datetime(2026, 5, 1, 12, 0, 0)

        await postgres_store.save_action_item({
            "item_id": f"item_{uuid.uuid4().hex[:8]}",
            "user_id": user_id,
            "assigned_by": "manager",
            "description": description,
            "source_type": "test",
            "source_id": "source-1",
            "source_channel": "slack",
            "due_date": due_date,
            "confidence": 0.8,
            "extracted_text": description,
        })
        await postgres_store.save_action_item({
            "item_id": f"item_{uuid.uuid4().hex[:8]}",
            "user_id": user_id,
            "assigned_by": "manager",
            "description": description,
            "source_type": "test",
            "source_id": "source-1",
            "source_channel": "slack",
            "due_date": due_date,
            "confidence": 0.9,
            "extracted_text": description,
        })

        rows = await postgres_store.get_open_action_items(user_id)
        matching = [row for row in rows if row["description"] == description]

        assert len(matching) == 1
        assert matching[0]["confidence"] == pytest.approx(0.9)


class TestExecutionTraceLedger:
    async def test_execution_trace_roundtrip(self, postgres_store):
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        request_id = f"req_{uuid.uuid4().hex[:8]}"
        approval_id = f"approval_{uuid.uuid4().hex[:8]}"

        await postgres_store.create_execution_run({
            "run_id": run_id,
            "run_type": "request",
            "request_id": request_id,
            "session_id": "sess-trace",
            "user_id": "user-trace",
            "channel": "slack",
            "thread_id": "thread-trace",
            "status": "running",
            "sampled_detail": True,
            "started_at": datetime.utcnow(),
            "model": "claude-test",
        })

        await postgres_store.create_execution_event({
            "run_id": run_id,
            "phase": "RETRIEVE",
            "event_type": "retrieval.completed",
            "status": "ok",
            "duration_ms": 42,
            "payload_summary_json": {"hits": 3},
            "payload_raw_json": None,
            "payload_hash": "hash_123",
            "sampled": True,
            "contains_raw": False,
            "size_bytes": 64,
        })

        await postgres_store.create_tool_execution_log({
            "tool_call_id": f"tool_{uuid.uuid4().hex[:8]}",
            "run_id": run_id,
            "tool_name": "gmail_send_email",
            "provider": "composio",
            "user_id": "user-trace",
            "approved": True,
            "approval_id": approval_id,
            "status": "ok",
            "latency_ms": 88,
            "input_summary_json": {"to": "test@example.com"},
            "output_summary_json": {"message": "sent"},
            "input_raw_json": None,
            "output_raw_json": None,
            "error_code": "",
            "error_message": "",
        })

        await postgres_store.create_approval_event({
            "approval_id": approval_id,
            "run_id": run_id,
            "tool_name": "gmail_send_email",
            "requester_user_id": "user-trace",
            "status": "requested",
            "requested_at": datetime.utcnow(),
            "resolved_at": None,
            "resolver_user_id": "",
        })

        await postgres_store.complete_execution_run(
            run_id,
            status="success",
            response_preview="Done",
            model="claude-test",
        )

        run = await postgres_store.get_execution_run_by_request_id(request_id)
        assert run is not None
        assert run["run_id"] == run_id

        events = await postgres_store.get_execution_events(run_id)
        assert len(events) == 1
        assert events[0]["phase"] == "RETRIEVE"

        tools = await postgres_store.get_tool_execution_logs(run_id)
        assert len(tools) == 1
        assert tools[0]["tool_name"] == "gmail_send_email"

        approvals = await postgres_store.get_approval_events(run_id)
        assert len(approvals) == 1
        assert approvals[0]["status"] == "requested"

    async def test_cleanup_execution_traces(self, postgres_store):
        run_id = f"old_run_{uuid.uuid4().hex[:8]}"

        await postgres_store.create_execution_run({
            "run_id": run_id,
            "run_type": "job",
            "request_id": "",
            "session_id": "",
            "user_id": "",
            "channel": "",
            "thread_id": "",
            "job_id": f"job_{uuid.uuid4().hex[:8]}",
            "job_name": "debug_trace_cleanup",
            "status": "success",
            "sampled_detail": True,
            "started_at": datetime.utcnow(),
            "model": "",
        })

        assert postgres_store.pool is not None
        async with postgres_store.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE execution_runs
                SET started_at = NOW() - INTERVAL '30 days'
                WHERE run_id = $1
                """,
                run_id,
            )

        result = await postgres_store.cleanup_execution_traces(retention_days=14)
        assert result["deleted_runs"] >= 1

        run = await postgres_store.get_execution_run(run_id)
        assert run is None
