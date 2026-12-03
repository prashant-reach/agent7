"""PostgreSQL store — episodic metadata, feedback, contradictions, jobs, audit log."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import asyncpg

from agent7.models.episodic import EpisodicMemory
from agent7.models.feedback import ContradictionRecord, FeedbackRecord
from agent7.models.predictive import PredictivePattern
from agent7.utils.proactive_guardrails import action_item_fingerprint


class PostgresStore:
    """Manages all PostgreSQL-backed tables for Agent 7."""

    def __init__(self, database_url: str):
        # Convert SQLAlchemy URL to asyncpg format
        self.dsn = database_url.replace("postgresql+asyncpg://", "postgresql://")
        self.pool: asyncpg.Pool | None = None

    async def connect(self) -> None:
        self.pool = await asyncpg.create_pool(self.dsn, min_size=2, max_size=10)

    async def close(self) -> None:
        if self.pool:
            await self.pool.close()

    async def ensure_schema(self) -> None:
        """Create tables if they don't exist."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(SCHEMA_SQL)
            # Lightweight, idempotent column adds (CREATE TABLE IF NOT EXISTS
            # won't add columns to a pre-existing table).
            await conn.execute(
                "ALTER TABLE user_identities ADD COLUMN IF NOT EXISTS github_login TEXT DEFAULT ''"
            )
            # Action items store user_id as the Slack id (for lookups); keep
            # the human name for display since it was extracted from text.
            await conn.execute(
                "ALTER TABLE action_items ADD COLUMN IF NOT EXISTS assignee_name TEXT DEFAULT ''"
            )
            # One-time idempotent data repairs — MUST run here because prod
            # RDS is private; ad-hoc scripts from a laptop hit the LOCAL dev
            # DB (which is exactly how a 'backfill' silently never reached
            # prod, 2026-07-14).
            # (1) Re-key name-keyed action items to the Slack id.
            await conn.execute(
                """
                UPDATE action_items ai
                SET assignee_name = ai.user_id, user_id = ui.slack_id,
                    updated_at = NOW()
                FROM user_identities ui
                WHERE ai.user_id NOT LIKE 'U%'
                  AND (LOWER(ai.user_id) = LOWER(ui.real_name)
                       OR LOWER(ai.user_id) = LOWER(ui.display_name))
                """
            )
            # Startup cleanup: remove garbage action items from old broken regex.
            # Any description <= 20 chars is definitively garbage — no real task
            # is that short. Also purge known fragment patterns across all users.
            await conn.execute(
                r"""
                DELETE FROM action_items
                WHERE status = 'open'
                  AND (
                    LENGTH(TRIM(description)) <= 20
                    OR description ~* '^\s*(share\s+\w+|research\s+\w|attend\s+\w|join\s+\w)\s*$'
                  )
                """
            )

    # --- Execution tracing / incident ledger ---

    async def create_execution_run(self, run: dict) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO execution_runs (
                    run_id, run_type, request_id, session_id, user_id, channel,
                    thread_id, job_id, job_name, status, sampled_detail,
                    started_at, model
                ) VALUES (
                    $1, $2, $3, $4, $5, $6,
                    $7, $8, $9, $10, $11,
                    $12, $13
                )
                """,
                run["run_id"],
                run["run_type"],
                run.get("request_id"),
                run.get("session_id"),
                run.get("user_id"),
                run.get("channel"),
                run.get("thread_id"),
                run.get("job_id"),
                run.get("job_name"),
                run.get("status", "running"),
                run.get("sampled_detail", False),
                run.get("started_at"),
                run.get("model"),
            )

    async def complete_execution_run(
        self,
        run_id: str,
        *,
        status: str,
        response_preview: str = "",
        model: str = "",
        error_code: str = "",
        error_summary: str = "",
    ) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE execution_runs
                SET status = $2,
                    completed_at = NOW(),
                    duration_ms = GREATEST(
                        0,
                        CAST(EXTRACT(EPOCH FROM (NOW() - started_at)) * 1000 AS BIGINT)
                    ),
                    model = COALESCE(NULLIF($3, ''), model),
                    response_preview = NULLIF($4, ''),
                    error_code = NULLIF($5, ''),
                    error_summary = NULLIF($6, '')
                WHERE run_id = $1
                """,
                run_id,
                status,
                model,
                response_preview,
                error_code,
                error_summary,
            )

    async def create_execution_event(self, event: dict) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO execution_events (
                    event_id, run_id, phase, event_type, status, timestamp,
                    duration_ms, payload_summary_json, payload_raw_json,
                    payload_hash, sampled, contains_raw, size_bytes
                ) VALUES (
                    gen_random_uuid()::TEXT, $1, $2, $3, $4, NOW(),
                    $5, $6, $7, $8, $9, $10, $11
                )
                """,
                event["run_id"],
                event.get("phase"),
                event.get("event_type"),
                event.get("status", "ok"),
                event.get("duration_ms"),
                json.dumps(event.get("payload_summary_json")) if event.get("payload_summary_json") is not None else None,
                json.dumps(event.get("payload_raw_json")) if event.get("payload_raw_json") is not None else None,
                event.get("payload_hash"),
                event.get("sampled", False),
                event.get("contains_raw", False),
                event.get("size_bytes"),
            )

    async def create_tool_execution_log(self, entry: dict) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO tool_execution_log (
                    tool_call_id, run_id, tool_name, provider, user_id,
                    approved, approval_id, status, latency_ms,
                    input_summary_json, output_summary_json,
                    input_raw_json, output_raw_json,
                    error_code, error_message, created_at
                ) VALUES (
                    $1, $2, $3, $4, $5,
                    $6, $7, $8, $9,
                    $10, $11, $12, $13,
                    $14, $15, NOW()
                )
                """,
                entry["tool_call_id"],
                entry["run_id"],
                entry.get("tool_name"),
                entry.get("provider"),
                entry.get("user_id"),
                entry.get("approved", False),
                entry.get("approval_id"),
                entry.get("status", "ok"),
                entry.get("latency_ms"),
                json.dumps(entry.get("input_summary_json")) if entry.get("input_summary_json") is not None else None,
                json.dumps(entry.get("output_summary_json")) if entry.get("output_summary_json") is not None else None,
                json.dumps(entry.get("input_raw_json")) if entry.get("input_raw_json") is not None else None,
                json.dumps(entry.get("output_raw_json")) if entry.get("output_raw_json") is not None else None,
                entry.get("error_code"),
                entry.get("error_message"),
            )

    async def create_approval_event(self, entry: dict) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO approval_events (
                    approval_id, run_id, tool_name, requester_user_id,
                    status, requested_at, resolved_at, resolver_user_id
                ) VALUES (
                    $1, $2, $3, $4,
                    $5, $6, $7, $8
                )
                ON CONFLICT (approval_id, status) DO NOTHING
                """,
                entry["approval_id"],
                entry.get("run_id"),
                entry.get("tool_name"),
                entry.get("requester_user_id"),
                entry.get("status"),
                entry.get("requested_at"),
                entry.get("resolved_at"),
                entry.get("resolver_user_id"),
            )

    async def get_execution_run(self, run_id: str) -> dict | None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM execution_runs WHERE run_id = $1", run_id)
            return dict(row) if row else None

    async def get_execution_run_by_request_id(self, request_id: str) -> dict | None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT * FROM execution_runs
                WHERE request_id = $1
                ORDER BY started_at DESC
                LIMIT 1
                """,
                request_id,
            )
            return dict(row) if row else None

    async def get_recent_failed_execution_runs(self, limit: int = 10) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM execution_runs
                WHERE status = 'failed'
                ORDER BY started_at DESC
                LIMIT $1
                """,
                limit,
            )
            return [dict(row) for row in rows]

    async def get_execution_runs_by_session(self, session_id: str, limit: int = 10) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM execution_runs
                WHERE session_id = $1
                ORDER BY started_at DESC
                LIMIT $2
                """,
                session_id,
                limit,
            )
            return [dict(row) for row in rows]

    async def get_job_execution_runs(
        self,
        *,
        job_id: str | None = None,
        job_name: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM execution_runs
                WHERE run_type = 'job'
                  AND ($1::TEXT IS NULL OR job_id = $1)
                  AND ($2::TEXT IS NULL OR job_name = $2)
                ORDER BY started_at DESC
                LIMIT $3
                """,
                job_id,
                job_name,
                limit,
            )
            return [dict(row) for row in rows]

    async def get_execution_events(self, run_id: str, include_raw: bool = False) -> list[dict]:
        assert self.pool is not None
        select_raw = "payload_raw_json" if include_raw else "NULL::JSONB AS payload_raw_json"
        query = f"""
            SELECT event_id, run_id, phase, event_type, status, timestamp,
                   duration_ms, payload_summary_json, {select_raw},
                   payload_hash, sampled, contains_raw, size_bytes
            FROM execution_events
            WHERE run_id = $1
            ORDER BY timestamp ASC
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, run_id)
            return [dict(row) for row in rows]

    async def get_tool_execution_logs(self, run_id: str, include_raw: bool = False) -> list[dict]:
        assert self.pool is not None
        input_raw = "input_raw_json" if include_raw else "NULL::JSONB AS input_raw_json"
        output_raw = "output_raw_json" if include_raw else "NULL::JSONB AS output_raw_json"
        query = f"""
            SELECT tool_call_id, run_id, tool_name, provider, user_id, approved,
                   approval_id, status, latency_ms, input_summary_json,
                   output_summary_json, {input_raw}, {output_raw},
                   error_code, error_message, created_at
            FROM tool_execution_log
            WHERE run_id = $1
            ORDER BY created_at ASC
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, run_id)
            return [dict(row) for row in rows]

    async def get_approval_events(self, run_id: str) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM approval_events
                WHERE run_id = $1
                ORDER BY requested_at ASC, resolved_at ASC NULLS LAST
                """,
                run_id,
            )
            return [dict(row) for row in rows]

    async def cleanup_execution_traces(self, retention_days: int) -> dict:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            result = await conn.fetchrow(
                """
                WITH deleted AS (
                    DELETE FROM execution_runs
                    WHERE started_at < NOW() - ($1 || ' days')::INTERVAL
                    RETURNING run_id
                )
                SELECT COUNT(*) AS deleted_runs FROM deleted
                """,
                str(retention_days),
            )
            return {"deleted_runs": int(result["deleted_runs"]) if result else 0}

    # --- Episodic Memory (Layer 2 metadata) ---

    async def save_episode(self, episode: EpisodicMemory) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO episodic_memories (
                    episode_id, session_id, user_id, timestamp, summary,
                    participants, topics, entities, outcome, emotional_valence,
                    user_satisfaction, importance_score, confidence, decay_rate,
                    embedding_id
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)
                ON CONFLICT (episode_id) DO UPDATE SET
                    importance_score = EXCLUDED.importance_score,
                    confidence = EXCLUDED.confidence,
                    access_count = episodic_memories.access_count + 1
                """,
                episode.episode_id,
                episode.session_id,
                episode.user_id,
                episode.timestamp,
                episode.summary,
                episode.participants,
                episode.topics,
                json.dumps(episode.entities),
                episode.outcome,
                episode.emotional_valence.value,
                episode.user_satisfaction,
                episode.importance_score,
                episode.confidence,
                episode.decay_rate,
                episode.embedding_id,
            )

    async def get_episodes_by_user(
        self, user_id: str, since_days: int = 30, limit: int = 50
    ) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM episodic_memories
                WHERE user_id = $1
                  AND timestamp > NOW() - ($2 || ' days')::INTERVAL
                ORDER BY importance_score DESC
                LIMIT $3
                """,
                user_id,
                str(since_days),
                limit,
            )
            return [dict(row) for row in rows]

    async def get_recent_episodes(self, days: int = 30, limit: int = 500) -> list[dict]:
        """Get recent episodes across all users (for org learning / consolidation)."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM episodic_memories
                WHERE timestamp > NOW() - ($1 || ' days')::INTERVAL
                ORDER BY timestamp DESC
                LIMIT $2
                """,
                str(days),
                limit,
            )
            return [dict(row) for row in rows]

    async def get_unconsolidated_episodes(
        self, min_importance: float = 0.3, min_age_days: int = 3
    ) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM episodic_memories
                WHERE consolidated_into IS NULL
                  AND importance_score >= $1
                  AND created_at < NOW() - ($2 || ' days')::INTERVAL
                ORDER BY importance_score DESC
                LIMIT 200
                """,
                min_importance,
                str(min_age_days),
            )
            return [dict(row) for row in rows]

    async def mark_episode_consolidated(self, episode_id: str, fact_id: str) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE episodic_memories SET consolidated_into = $1 WHERE episode_id = $2",
                fact_id,
                episode_id,
            )

    async def mark_episode_accessed(self, episode_id: str) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE episodic_memories
                SET access_count = access_count + 1, last_accessed = NOW()
                WHERE episode_id = $1
                """,
                episode_id,
            )

    # --- Feedback Records ---

    async def save_feedback(self, feedback: FeedbackRecord) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO feedback_records (
                    feedback_id, session_id, user_id, turn_index,
                    feedback_type, raw_signal, interpreted_sentiment,
                    affected_memory_ids, correction_content, timestamp
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                """,
                feedback.feedback_id,
                feedback.session_id,
                feedback.user_id,
                feedback.turn_index,
                feedback.feedback_type.value,
                feedback.raw_signal,
                feedback.interpreted_sentiment,
                feedback.affected_memory_ids,
                feedback.correction_content,
                feedback.timestamp,
            )

    async def get_unprocessed_feedback(self, limit: int = 50) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM feedback_records WHERE NOT processed ORDER BY timestamp LIMIT $1",
                limit,
            )
            return [dict(row) for row in rows]

    async def mark_feedback_processed(self, feedback_id: str) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE feedback_records SET processed = TRUE WHERE feedback_id = $1",
                feedback_id,
            )

    # --- Contradiction Records ---

    async def save_contradiction(self, record: ContradictionRecord) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO contradiction_records (
                    contradiction_id, existing_fact_id, new_assertion,
                    new_source_session_id, new_source_user_id, detected_at
                ) VALUES ($1, $2, $3, $4, $5, $6)
                """,
                record.contradiction_id,
                record.existing_fact_id,
                record.new_assertion,
                record.new_source_session_id,
                record.new_source_user_id,
                record.detected_at,
            )

    # --- Predictive Patterns (Layer 6) ---

    async def save_predictive_pattern(self, pattern: PredictivePattern) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO predictive_patterns (
                    pattern_id, user_id, description, trigger_type,
                    trigger_details, predicted_action, confidence,
                    observation_count, correct_prediction_count,
                    proactive_message_template, is_active
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                ON CONFLICT (pattern_id) DO UPDATE SET
                    confidence = EXCLUDED.confidence,
                    observation_count = EXCLUDED.observation_count,
                    correct_prediction_count = EXCLUDED.correct_prediction_count
                """,
                pattern.pattern_id,
                pattern.user_id,
                pattern.description,
                pattern.trigger_type.value,
                json.dumps(pattern.trigger_details),
                pattern.predicted_action,
                pattern.confidence,
                pattern.observation_count,
                pattern.correct_prediction_count,
                pattern.proactive_message_template,
                pattern.is_active,
            )

    async def get_active_predictions(self, user_id: str) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM predictive_patterns
                WHERE (user_id = $1 OR user_id IS NULL)
                  AND is_active = TRUE
                ORDER BY confidence DESC
                """,
                user_id,
            )
            return [dict(row) for row in rows]

    # --- Consolidation Job Ledger ---

    async def record_job_start(self, job_id: str, job_type: str) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO consolidation_jobs (job_id, job_type, status, started_at)
                VALUES ($1, $2, 'running', NOW())
                """,
                job_id,
                job_type,
            )

    async def record_job_complete(self, job_id: str, result: dict) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE consolidation_jobs
                SET status = 'completed', completed_at = NOW(), result_summary = $1
                WHERE job_id = $2
                """,
                json.dumps(result),
                job_id,
            )

    async def record_job_failure(self, job_id: str, error: str) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE consolidation_jobs
                SET status = 'failed', completed_at = NOW(), error_message = $1
                WHERE job_id = $2
                """,
                error,
                job_id,
            )

    # --- User Profiles (migrated from Neo4j Person nodes) ---

    async def upsert_user_profile(self, profile_data: dict) -> None:
        """Insert or update a user profile."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO user_profiles (
                    user_id, name, communication_style, total_sessions,
                    avg_session_duration_minutes, avg_turns_per_session,
                    peak_activity_hours, frequent_entities,
                    first_interaction, last_interaction, updated_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, NOW())
                ON CONFLICT (user_id) DO UPDATE SET
                    name = COALESCE(EXCLUDED.name, user_profiles.name),
                    communication_style = EXCLUDED.communication_style,
                    total_sessions = EXCLUDED.total_sessions,
                    avg_session_duration_minutes = EXCLUDED.avg_session_duration_minutes,
                    avg_turns_per_session = EXCLUDED.avg_turns_per_session,
                    peak_activity_hours = EXCLUDED.peak_activity_hours,
                    frequent_entities = EXCLUDED.frequent_entities,
                    first_interaction = COALESCE(user_profiles.first_interaction, EXCLUDED.first_interaction),
                    last_interaction = EXCLUDED.last_interaction,
                    updated_at = NOW()
                """,
                profile_data["user_id"],
                profile_data.get("name", ""),
                profile_data.get("communication_style", "neutral"),
                profile_data.get("total_sessions", 0),
                profile_data.get("avg_session_duration_minutes", 0.0),
                profile_data.get("avg_turns_per_session", 0.0),
                profile_data.get("peak_activity_hours", []),
                json.dumps(profile_data.get("frequent_entities", [])),
                profile_data.get("first_interaction"),
                profile_data.get("last_interaction"),
            )

    async def get_user_profile(self, user_id: str) -> dict | None:
        """Get a user profile by user_id."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM user_profiles WHERE user_id = $1", user_id
            )
            return dict(row) if row else None

    # --- User Expertise (migrated from Neo4j EXPERT_IN edges) ---

    async def set_expertise(
        self, user_id: str, topic: str, confidence: float, episode_count: int = 0
    ) -> None:
        """Record or update a user's expertise in a topic."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO user_expertise (user_id, topic, confidence, episode_count, last_updated)
                VALUES ($1, $2, $3, $4, NOW())
                ON CONFLICT (user_id, topic) DO UPDATE SET
                    confidence = GREATEST(user_expertise.confidence, EXCLUDED.confidence),
                    episode_count = EXCLUDED.episode_count,
                    last_updated = NOW()
                """,
                user_id,
                topic,
                confidence,
                episode_count,
            )

    async def get_user_expertise(self, user_id: str, limit: int = 10) -> list[dict]:
        """Get a user's top expertise areas."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT topic, confidence, episode_count
                FROM user_expertise
                WHERE user_id = $1
                ORDER BY confidence DESC
                LIMIT $2
                """,
                user_id,
                limit,
            )
            return [dict(row) for row in rows]

    async def find_experts(self, topic: str, limit: int = 5) -> list[dict]:
        """Find users who are experts on a topic."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT e.user_id, e.confidence, e.episode_count,
                       p.name
                FROM user_expertise e
                LEFT JOIN user_profiles p ON e.user_id = p.user_id
                WHERE LOWER(e.topic) = LOWER($1) AND e.confidence >= 0.4
                ORDER BY e.confidence DESC
                LIMIT $2
                """,
                topic,
                limit,
            )
            return [dict(row) for row in rows]

    # --- Collaborations (migrated from Neo4j COLLABORATES_WITH edges) ---

    async def update_collaboration(
        self, person1: str, person2: str, interaction_count: int
    ) -> None:
        """Record or update a collaboration between two people."""
        # Ensure consistent ordering (person1 < person2) for dedup
        p1, p2 = sorted([person1, person2])
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO collaborations (person1, person2, interaction_count, last_interaction)
                VALUES ($1, $2, $3, NOW())
                ON CONFLICT (person1, person2) DO UPDATE SET
                    interaction_count = GREATEST(collaborations.interaction_count, EXCLUDED.interaction_count),
                    last_interaction = NOW()
                """,
                p1,
                p2,
                interaction_count,
            )

    async def get_collaborators(self, user_id: str, limit: int = 10) -> list[dict]:
        """Get a user's top collaborators."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT
                    CASE WHEN person1 = $1 THEN person2 ELSE person1 END AS collaborator,
                    interaction_count, last_interaction
                FROM collaborations
                WHERE person1 = $1 OR person2 = $1
                ORDER BY interaction_count DESC
                LIMIT $2
                """,
                user_id,
                limit,
            )
            return [dict(row) for row in rows]

    # --- Memory Audit Log ---

    async def log_memory_audit(
        self,
        memory_type: str,
        memory_id: str,
        action: str,
        reason: str = "",
        actor: str = "system",
        old_value: dict | None = None,
        new_value: dict | None = None,
    ) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO memory_audit_log (
                    memory_type, memory_id, action, reason, actor,
                    old_value, new_value, timestamp
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, NOW())
                """,
                memory_type,
                memory_id,
                action,
                reason,
                actor,
                json.dumps(old_value) if old_value else None,
                json.dumps(new_value) if new_value else None,
            )

    # --- Action Items ---

    async def save_action_item(self, item: dict) -> None:
        """Insert or update an action item."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            existing_item_id = await self._find_matching_open_action_item(conn, item)
            target_item_id = existing_item_id or item["item_id"]
            await conn.execute(
                """
                INSERT INTO action_items (
                    item_id, user_id, assigned_by, description, source_type,
                    source_id, source_channel, due_date, status, confidence,
                    extracted_text, assignee_name, created_at, updated_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, NOW(), NOW())
                ON CONFLICT (item_id) DO UPDATE SET
                    description = EXCLUDED.description,
                    assignee_name = COALESCE(NULLIF(EXCLUDED.assignee_name, ''), action_items.assignee_name),
                    due_date = COALESCE(EXCLUDED.due_date, action_items.due_date),
                    status = EXCLUDED.status,
                    assigned_by = COALESCE(NULLIF(EXCLUDED.assigned_by, ''), action_items.assigned_by),
                    source_type = COALESCE(NULLIF(EXCLUDED.source_type, ''), action_items.source_type),
                    source_id = COALESCE(NULLIF(EXCLUDED.source_id, ''), action_items.source_id),
                    source_channel = COALESCE(NULLIF(EXCLUDED.source_channel, ''), action_items.source_channel),
                    confidence = GREATEST(action_items.confidence, EXCLUDED.confidence),
                    extracted_text = COALESCE(NULLIF(EXCLUDED.extracted_text, ''), action_items.extracted_text),
                    updated_at = NOW()
                """,
                target_item_id,
                item["user_id"],
                item.get("assigned_by"),
                item["description"],
                item["source_type"],
                item.get("source_id"),
                item.get("source_channel"),
                item.get("due_date"),
                item.get("status", "open"),
                item.get("confidence", 0.7),
                item.get("extracted_text"),
                item.get("assignee_name", ""),
            )

    async def _find_matching_open_action_item(
        self,
        conn: asyncpg.Connection,
        item: dict[str, Any],
    ) -> str | None:
        """Return an existing open item id when the new item is a near-duplicate."""
        description = str(item.get("description", "") or "").strip()
        user_id = str(item.get("user_id", "") or "").strip()
        if not description or not user_id:
            return None

        incoming_fp = action_item_fingerprint(description, item.get("due_date"))
        if not incoming_fp:
            return None

        rows = await conn.fetch(
            """
            SELECT item_id, description, due_date, source_id
            FROM action_items
            WHERE user_id = $1
              AND status = 'open'
            ORDER BY updated_at DESC
            LIMIT 50
            """,
            user_id,
        )

        source_id = str(item.get("source_id", "") or "").strip()
        for row in rows:
            existing = dict(row)
            if source_id and source_id == str(existing.get("source_id", "") or "").strip():
                if action_item_fingerprint(existing.get("description", ""), existing.get("due_date")) == incoming_fp:
                    return str(existing["item_id"])
            elif action_item_fingerprint(existing.get("description", ""), existing.get("due_date")) == incoming_fp:
                return str(existing["item_id"])

        return None

    async def get_open_action_items(self, user_id: str) -> list[dict]:
        """Get all open action items for a user."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM action_items
                WHERE user_id = $1 AND status = 'open'
                ORDER BY due_date ASC NULLS LAST, created_at DESC
                """,
                user_id,
            )
            return [dict(row) for row in rows]

    async def get_all_open_action_items(self, limit: int = 50) -> list[dict]:
        """Get all open action items across all users (for briefings/reports)."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM action_items
                WHERE status = 'open'
                ORDER BY due_date ASC NULLS LAST, created_at DESC
                LIMIT $1
                """,
                limit,
            )
            return [dict(row) for row in rows]

    async def get_overdue_action_items(self) -> list[dict]:
        """Get all overdue action items across all users."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM action_items
                WHERE status = 'open' AND due_date IS NOT NULL AND due_date < NOW()
                ORDER BY due_date ASC
                """
            )
            return [dict(row) for row in rows]

    async def get_action_items_due_soon(self, hours: int = 24) -> list[dict]:
        """Get action items due within the next N hours."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM action_items
                WHERE status = 'open'
                  AND due_date IS NOT NULL
                  AND due_date > NOW()
                  AND due_date < NOW() + make_interval(hours => $1)
                ORDER BY due_date ASC
                """,
                hours,
            )
            return [dict(row) for row in rows]

    async def mark_action_item_completed(self, item_id: str) -> bool:
        """True when an open item was actually closed (asyncpg status 'UPDATE 1')."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            status = await conn.execute(
                """
                UPDATE action_items
                SET status = 'completed', completed_at = NOW(), updated_at = NOW()
                WHERE item_id = $1 AND status <> 'completed'
                """,
                item_id,
            )
        return str(status).endswith(" 1")

    async def get_action_item_week_stats(self, days: int = 7) -> dict:
        """Follow-through numbers for the founder scorecard: created vs
        completed in the window, plus who is carrying the open ones."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            created = await conn.fetchval(
                "SELECT COUNT(*) FROM action_items "
                "WHERE created_at > NOW() - make_interval(days => $1)", days,
            )
            completed = await conn.fetchval(
                "SELECT COUNT(*) FROM action_items WHERE status = 'completed' "
                "AND completed_at > NOW() - make_interval(days => $1)", days,
            )
            open_total = await conn.fetchval(
                "SELECT COUNT(*) FROM action_items WHERE status = 'open'"
            )
            rows = await conn.fetch(
                """
                SELECT ai.user_id, COALESCE(NULLIF(ai.assignee_name, ''),
                       ui.real_name, ai.user_id) AS name, COUNT(*) AS count
                FROM action_items ai
                LEFT JOIN user_identities ui ON ui.slack_id = ai.user_id
                WHERE ai.status = 'open'
                GROUP BY ai.user_id, name
                ORDER BY count DESC
                LIMIT 8
                """
            )
        return {
            "created": created or 0,
            "completed": completed or 0,
            "open_total": open_total or 0,
            "open_by_owner": [dict(r) for r in rows],
        }

    # ── Browser tasks / watches ──────────────────────────────────────

    async def save_browser_task(self, task: dict) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO browser_tasks (task_id, requester, goal, start_url, status)
                VALUES ($1, $2, $3, $4, $5)
                ON CONFLICT (task_id) DO UPDATE SET status = EXCLUDED.status
                """,
                task["task_id"], task["requester"], task["goal"],
                task.get("start_url", ""), task.get("status", "queued"),
            )

    async def update_browser_task(self, task_id: str, fields: dict) -> None:
        allowed = {"status", "success", "result", "final_url", "steps", "cost_usd",
                   "error", "finished_at"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        assert self.pool is not None
        sets = ", ".join(f"{col} = ${i + 2}" for i, col in enumerate(updates))
        async with self.pool.acquire() as conn:
            await conn.execute(
                f"UPDATE browser_tasks SET {sets} WHERE task_id = $1",
                task_id, *updates.values(),
            )

    async def get_browser_task(self, task_id: str) -> dict | None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM browser_tasks WHERE task_id = $1", task_id)
            return dict(row) if row else None

    # ── User details (name/phone/addresses used on a person's behalf) ────────────

    async def get_user_details(self, slack_id: str) -> dict | None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT fields FROM user_details WHERE slack_id = $1", slack_id
            )
        if not row:
            return None
        fields = row["fields"]
        if isinstance(fields, str):
            fields = json.loads(fields)
        return dict(fields or {})

    async def upsert_user_details(self, slack_id: str, fields: dict) -> None:
        """Merge; an empty string value clears that key."""
        assert self.pool is not None
        current = await self.get_user_details(slack_id) or {}
        for k, v in fields.items():
            if v:
                current[k] = v
            else:
                current.pop(k, None)
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO user_details (slack_id, fields, updated_at)
                VALUES ($1, $2::jsonb, NOW())
                ON CONFLICT (slack_id) DO UPDATE
                    SET fields = EXCLUDED.fields, updated_at = NOW()
                """,
                slack_id, json.dumps(current),
            )

    async def delete_user_details_fields(self, slack_id: str, keys: list[str]) -> None:
        await self.upsert_user_details(slack_id, {k: "" for k in keys})

    async def save_browser_watch(self, watch: dict) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO browser_watches
                    (watch_id, requester, check_goal, condition, then_goal, every_minutes)
                VALUES ($1, $2, $3, $4, $5, $6)
                """,
                watch["watch_id"], watch["requester"], watch["check_goal"],
                watch["condition"], watch.get("then_goal", ""), int(watch.get("every_minutes", 60)),
            )

    async def get_due_browser_watches(self) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM browser_watches
                WHERE status = 'active'
                  AND (last_checked IS NULL
                       OR last_checked < NOW() - make_interval(mins => every_minutes))
                ORDER BY last_checked NULLS FIRST
                LIMIT 5
                """
            )
            return [dict(r) for r in rows]

    async def list_browser_watches(self, requester: str) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM browser_watches WHERE requester = $1 AND status = 'active' "
                "ORDER BY created_at DESC", requester,
            )
            return [dict(r) for r in rows]

    async def update_browser_watch(self, watch_id: str, fields: dict) -> None:
        allowed = {"status", "last_value", "last_checked", "triggered_at"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        assert self.pool is not None
        sets = ", ".join(f"{col} = ${i + 2}" for i, col in enumerate(updates))
        async with self.pool.acquire() as conn:
            await conn.execute(
                f"UPDATE browser_watches SET {sets} WHERE watch_id = $1",
                watch_id, *updates.values(),
            )

    async def update_action_item_fields(self, item_id: str, fields: dict) -> dict | None:
        """Update selected columns on one action item ("move that to Friday",
        "reassign that to Jordan"). Only whitelisted columns apply; returns the
        updated row, or None when the item doesn't exist / nothing to change."""
        allowed = {"description", "due_date", "user_id", "assignee_name", "notes"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return None
        assert self.pool is not None
        sets = ", ".join(f"{col} = ${i + 2}" for i, col in enumerate(updates))
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                f"UPDATE action_items SET {sets}, updated_at = NOW() "
                f"WHERE item_id = $1 RETURNING *",
                item_id,
                *updates.values(),
            )
        return dict(row) if row else None

    async def mark_action_item_reminded(self, item_id: str) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE action_items
                SET reminder_count = reminder_count + 1, last_reminded = NOW(), updated_at = NOW()
                WHERE item_id = $1
                """,
                item_id,
            )

    # --- Proactive Messages ---

    async def log_proactive_message(
        self,
        message_id: str,
        user_id: str,
        message_type: str,
        channel_id: str = "",
        content_summary: str = "",
        thread_ts: str = "",
    ) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO proactive_messages (
                    message_id, user_id, message_type, channel_id,
                    thread_ts, content_summary, sent_at
                ) VALUES ($1, $2, $3, $4, $5, $6, NOW())
                """,
                message_id,
                user_id,
                message_type,
                channel_id,
                thread_ts,
                content_summary,
            )

    async def count_proactive_messages_today(self, user_id: str) -> int:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT COUNT(*) AS cnt FROM proactive_messages
                WHERE user_id = $1 AND sent_at > CURRENT_DATE
                """,
                user_id,
            )
            return row["cnt"] if row else 0

    # --- Data Sync State ---

    async def get_sync_state(self, user_id: str, source: str) -> dict | None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM data_sync_state WHERE user_id = $1 AND source = $2",
                user_id,
                source,
            )
            return dict(row) if row else None

    async def update_sync_state(
        self,
        user_id: str,
        source: str,
        cursor: str = "",
        items_synced: int = 0,
        errors: int = 0,
        metadata: dict | None = None,
    ) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO data_sync_state (user_id, source, last_sync_at, sync_cursor, items_synced, errors, metadata)
                VALUES ($1, $2, NOW(), $3, $4, $5, $6)
                ON CONFLICT (user_id, source) DO UPDATE SET
                    last_sync_at = NOW(),
                    sync_cursor = EXCLUDED.sync_cursor,
                    items_synced = data_sync_state.items_synced + EXCLUDED.items_synced,
                    errors = data_sync_state.errors + EXCLUDED.errors,
                    metadata = COALESCE(EXCLUDED.metadata, data_sync_state.metadata)
                """,
                user_id,
                source,
                cursor,
                items_synced,
                errors,
                json.dumps(metadata) if metadata else "{}",
            )

    async def get_recent_episodes(self, days: int = 1, limit: int = 50) -> list[dict]:
        """Get recent episodic memories for action item scanning."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM episodic_memories
                WHERE timestamp > NOW() - make_interval(days => $1)
                ORDER BY timestamp DESC
                LIMIT $2
                """,
                days,
                limit,
            )
            return [dict(row) for row in rows]

    # ── Identity Resolver ────────────────────────────────────────────

    async def upsert_user_identity(
        self,
        slack_id: str,
        real_name: str,
        display_name: str = "",
        email: str = "",
        title: str = "",
        timezone: str = "",
    ) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO user_identities (slack_id, real_name, display_name, email, title, timezone, synced_at, updated_at)
                VALUES ($1, $2, $3, $4, $5, $6, NOW(), NOW())
                ON CONFLICT (slack_id) DO UPDATE SET
                    real_name = EXCLUDED.real_name,
                    display_name = EXCLUDED.display_name,
                    email = EXCLUDED.email,
                    title = EXCLUDED.title,
                    timezone = EXCLUDED.timezone,
                    updated_at = NOW()
                """,
                slack_id, real_name, display_name, email, title, timezone,
            )

    async def find_identity_by_name(self, name_lower: str) -> str | None:
        """Fuzzy match a name to a Slack ID. Checks real_name, display_name, email prefix."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            # Exact match first
            row = await conn.fetchrow(
                "SELECT slack_id FROM user_identities WHERE LOWER(real_name) = $1 OR LOWER(display_name) = $1",
                name_lower,
            )
            if row:
                return row["slack_id"]

            # Email prefix match
            row = await conn.fetchrow(
                "SELECT slack_id FROM user_identities WHERE LOWER(SPLIT_PART(email, '@', 1)) = $1",
                name_lower,
            )
            if row:
                return row["slack_id"]

            # Partial match (contains)
            row = await conn.fetchrow(
                "SELECT slack_id FROM user_identities WHERE LOWER(real_name) LIKE '%' || $1 || '%' OR LOWER(display_name) LIKE '%' || $1 || '%' LIMIT 1",
                name_lower,
            )
            if row:
                return row["slack_id"]

            return None

    async def find_identity_by_email(self, email_lower: str) -> str | None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT slack_id FROM user_identities WHERE LOWER(email) = $1",
                email_lower,
            )
            return row["slack_id"] if row else None

    async def resolve_name_to_slack_id(self, name: str) -> str | None:
        """Best-effort person-name -> Slack id. Matches full real_name /
        display_name (case-insensitive), then a unique first-name match.
        Used to key action items by Slack id instead of the extracted name."""
        n = (name or "").strip().lower()
        if not n:
            return None
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT slack_id FROM user_identities "
                "WHERE LOWER(real_name) = $1 OR LOWER(display_name) = $1 LIMIT 1", n,
            )
            if row:
                return row["slack_id"]
            first = n.split()[0]
            rows = await conn.fetch(
                "SELECT slack_id FROM user_identities "
                "WHERE LOWER(real_name) LIKE $1 OR LOWER(display_name) LIKE $1",
                f"{first} %",
            )
            return rows[0]["slack_id"] if len(rows) == 1 else None

    async def get_user_identity(self, slack_id: str) -> dict | None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM user_identities WHERE slack_id = $1", slack_id
            )
            return dict(row) if row else None

    async def get_all_user_identities(self) -> list[dict]:
        """All employees with a known email — the org roster the background
        jobs iterate over. With domain-wide delegation Agent 7 can act for
        every one of them (no per-user connection needed)."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM user_identities WHERE email IS NOT NULL AND email != ''"
            )
            return [dict(r) for r in rows]

    # ── Tracked Communications (Dropped Ball Detection) ──────────────

    async def save_tracked_communication(self, comm: dict) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO tracked_communications (comm_id, user_id, sender, comm_type, subject, snippet, received_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                ON CONFLICT (comm_id) DO NOTHING
                """,
                comm["comm_id"], comm["user_id"], comm["sender"],
                comm["comm_type"], comm.get("subject", ""), comm.get("snippet", ""),
                comm["received_at"],
            )

    async def get_overdue_communications(self, email_hours: int = 48, dm_hours: int = 24) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM tracked_communications
                WHERE status = 'pending'
                  AND (
                    (comm_type = 'email' AND received_at < NOW() - make_interval(hours => $1))
                    OR (comm_type = 'slack_dm' AND received_at < NOW() - make_interval(hours => $2))
                  )
                ORDER BY received_at ASC
                LIMIT 50
                """,
                email_hours, dm_hours,
            )
            return [dict(row) for row in rows]

    async def mark_communication_nudged(self, comm_id: str) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE tracked_communications SET nudge_count = nudge_count + 1, last_nudged = NOW() WHERE comm_id = $1",
                comm_id,
            )

    async def mark_communication_replied(self, comm_id: str) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE tracked_communications SET status = 'replied', replied_at = NOW() WHERE comm_id = $1",
                comm_id,
            )

    # ── Decision Log ─────────────────────────────────────────────────

    async def save_decision(self, decision_id: str, decision: dict) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO decision_log (decision_id, summary, context, decided_by, source_type, source_id, topics, confidence, decided_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                ON CONFLICT (decision_id) DO NOTHING
                """,
                decision_id,
                decision.get("summary", ""),
                decision.get("context", ""),
                decision.get("decided_by", []),
                decision.get("source_type", ""),
                decision.get("source_id", ""),
                decision.get("topics", []),
                decision.get("confidence", 0.7),
                decision.get("decided_at"),
            )

    async def get_recent_decisions(self, days: int = 7) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM decision_log
                WHERE created_at > NOW() - make_interval(days => $1)
                ORDER BY created_at DESC
                LIMIT 20
                """,
                days,
            )
            return [dict(row) for row in rows]

    async def delete_decisions_by_ids(self, decision_ids: list[str]) -> int:
        """Remove logged decisions (stale/wrong entries pollute the daily
        brief's decisions section). Returns how many rows were deleted."""
        if not decision_ids:
            return 0
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            result = await conn.execute(
                "DELETE FROM decision_log WHERE decision_id = ANY($1::text[])",
                decision_ids,
            )
        try:
            return int(result.split()[-1])
        except (ValueError, IndexError):
            return 0

    # ── Action Item Helpers ──────────────────────────────────────────

    async def get_action_items_by_source(self, source_id: str) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM action_items WHERE source_id = $1", source_id
            )
            return [dict(row) for row in rows]

    async def get_recent_action_items(
        self,
        hours: int = 1,
        limit: int = 20,
        user_id: str | None = None,
    ) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            if user_id:
                rows = await conn.fetch(
                    """
                    SELECT * FROM action_items
                    WHERE user_id = $1
                      AND created_at > NOW() - make_interval(hours => $2)
                    ORDER BY created_at DESC
                    LIMIT $3
                    """,
                    user_id,
                    hours,
                    limit,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT * FROM action_items
                    WHERE created_at > NOW() - make_interval(hours => $1)
                    ORDER BY created_at DESC
                    LIMIT $2
                    """,
                    hours,
                    limit,
                )
            return [dict(row) for row in rows]

    async def get_recent_completed_action_items(
        self,
        user_id: str,
        hours: int = 72,
        limit: int = 20,
    ) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM action_items
                WHERE user_id = $1
                  AND status = 'completed'
                  AND completed_at IS NOT NULL
                  AND completed_at > NOW() - make_interval(hours => $2)
                ORDER BY completed_at DESC
                LIMIT $3
                """,
                user_id,
                hours,
                limit,
            )
            return [dict(row) for row in rows]

    async def get_team_activity_stats(self, days: int = 7) -> dict:
        """Aggregate, team-wide activity stats for the trivia job.

        Cheap single-round-trip aggregates over action_items — no per-user
        API calls. Returns closed/opened counts, per-person closers, and the
        overall to-do ratio for the window."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            closed = await conn.fetchval(
                "SELECT COUNT(*) FROM action_items WHERE status = 'completed' "
                "AND completed_at > NOW() - make_interval(days => $1)", days,
            )
            opened = await conn.fetchval(
                "SELECT COUNT(*) FROM action_items WHERE created_at > NOW() - make_interval(days => $1)",
                days,
            )
            still_open = await conn.fetchval(
                "SELECT COUNT(*) FROM action_items WHERE status = 'open'"
            )
            top_closers = await conn.fetch(
                "SELECT user_id, COUNT(*) AS n FROM action_items "
                "WHERE status = 'completed' AND completed_at > NOW() - make_interval(days => $1) "
                "GROUP BY user_id ORDER BY n DESC LIMIT 3", days,
            )
            busiest_assigner = await conn.fetch(
                "SELECT assigned_by, COUNT(*) AS n FROM action_items "
                "WHERE created_at > NOW() - make_interval(days => $1) AND assigned_by != '' "
                "GROUP BY assigned_by ORDER BY n DESC LIMIT 3", days,
            )
        return {
            "days": days,
            "closed": closed or 0,
            "opened": opened or 0,
            "still_open": still_open or 0,
            "todo_ratio": round((closed or 0) / max(opened or 0, 1), 2),
            "top_closers": [{"user_id": r["user_id"], "count": r["n"]} for r in top_closers],
            "top_assigners": [{"user_id": r["assigned_by"], "count": r["n"]} for r in busiest_assigner],
        }

    async def get_user_weekly_stats(self, user_id: str, days: int = 7) -> dict:
        """Per-person weekly stats for the (private, motivational) trivia DM.

        All positive or neutral signals — things a person can feel good about
        or gently act on. No cross-person ranking here; comparisons that could
        sting stay out of individual DMs."""
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            closed = await conn.fetchval(
                "SELECT COUNT(*) FROM action_items WHERE user_id = $1 AND status = 'completed' "
                "AND completed_at > NOW() - make_interval(days => $2)", user_id, days,
            )
            open_owned = await conn.fetchval(
                "SELECT COUNT(*) FROM action_items WHERE user_id = $1 AND status = 'open'", user_id,
            )
            assigned_out = await conn.fetchval(
                "SELECT COUNT(*) FROM action_items WHERE assigned_by = $1 "
                "AND created_at > NOW() - make_interval(days => $2)", user_id, days,
            )
            # How much they leaned on Agent 7 this week (every request = one run).
            interactions = await conn.fetchval(
                "SELECT COUNT(*) FROM execution_runs WHERE user_id = $1 AND run_type = 'request' "
                "AND started_at > NOW() - make_interval(days => $2)", user_id, days,
            )
        return {
            "days": days,
            "closed": closed or 0,
            "open_owned": open_owned or 0,
            "assigned_out": assigned_out or 0,
            "agent7_interactions": interactions or 0,
        }

    # --- Goal Threads ---

    async def upsert_goal_thread(
        self,
        *,
        session_id: str,
        user_id: str,
        title: str,
        channel_id: str = "",
        thread_id: str = "",
        status: str = "active",
        summary: str = "",
        next_step: str = "",
        source_message: str = "",
        last_user_message: str = "",
    ) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO goal_threads (
                    session_id, user_id, channel_id, thread_id, title, status,
                    summary, next_step, source_message, last_user_message,
                    created_at, updated_at, last_active_at
                ) VALUES (
                    $1, $2, $3, $4, $5, $6,
                    $7, $8, $9, $10,
                    NOW(), NOW(), NOW()
                )
                ON CONFLICT (session_id) DO UPDATE SET
                    user_id = EXCLUDED.user_id,
                    channel_id = COALESCE(NULLIF(EXCLUDED.channel_id, ''), goal_threads.channel_id),
                    thread_id = COALESCE(NULLIF(EXCLUDED.thread_id, ''), goal_threads.thread_id),
                    title = COALESCE(NULLIF(EXCLUDED.title, ''), goal_threads.title),
                    status = COALESCE(NULLIF(EXCLUDED.status, ''), goal_threads.status),
                    summary = COALESCE(NULLIF(EXCLUDED.summary, ''), goal_threads.summary),
                    next_step = COALESCE(NULLIF(EXCLUDED.next_step, ''), goal_threads.next_step),
                    source_message = COALESCE(NULLIF(EXCLUDED.source_message, ''), goal_threads.source_message),
                    last_user_message = COALESCE(NULLIF(EXCLUDED.last_user_message, ''), goal_threads.last_user_message),
                    updated_at = NOW(),
                    last_active_at = NOW(),
                    completed_at = CASE
                        WHEN EXCLUDED.status = 'completed' THEN COALESCE(goal_threads.completed_at, NOW())
                        WHEN EXCLUDED.status IN ('active', 'on_track', 'blocked') THEN NULL
                        ELSE goal_threads.completed_at
                    END
                """,
                session_id,
                user_id,
                channel_id,
                thread_id,
                title,
                status,
                summary,
                next_step,
                source_message,
                last_user_message,
            )

    async def get_goal_thread(self, session_id: str) -> dict | None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM goal_threads WHERE session_id = $1",
                session_id,
            )
            return dict(row) if row else None

    async def list_active_goal_threads(
        self,
        user_id: str,
        limit: int = 5,
    ) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM goal_threads
                WHERE user_id = $1 AND status IN ('active', 'on_track', 'blocked')
                ORDER BY last_active_at DESC, updated_at DESC
                LIMIT $2
                """,
                user_id,
                limit,
            )
            return [dict(row) for row in rows]

    async def mark_goal_thread_completed(
        self,
        session_id: str,
        *,
        summary: str = "",
    ) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE goal_threads
                SET status = 'completed',
                    summary = COALESCE(NULLIF($2, ''), summary),
                    completed_at = NOW(),
                    updated_at = NOW(),
                    last_active_at = NOW()
                WHERE session_id = $1
                """,
                session_id,
                summary,
            )

    # ── Memory Source Index / Queue / Semantic State ───────────────────

    async def get_memory_source_index(self, external_key: str) -> dict | None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM memory_source_index WHERE external_key = $1",
                external_key,
            )
            return dict(row) if row else None

    async def upsert_memory_source_index(
        self,
        external_key: str,
        memory_id: str,
        scope: str,
        content_hash: str,
        user_id: str | None = None,
        run_id: str | None = None,
        memory_type: str | None = None,
        metadata: dict | None = None,
    ) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO memory_source_index (
                    external_key, memory_id, scope, user_id, run_id,
                    memory_type, content_hash, metadata, updated_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, NOW())
                ON CONFLICT (external_key) DO UPDATE SET
                    memory_id = EXCLUDED.memory_id,
                    scope = EXCLUDED.scope,
                    user_id = EXCLUDED.user_id,
                    run_id = EXCLUDED.run_id,
                    memory_type = EXCLUDED.memory_type,
                    content_hash = EXCLUDED.content_hash,
                    metadata = EXCLUDED.metadata,
                    updated_at = NOW()
                """,
                external_key,
                memory_id,
                scope,
                user_id,
                run_id,
                memory_type,
                content_hash,
                json.dumps(metadata or {}),
            )

    async def list_memory_source_index(
        self,
        scope: str | None = None,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        assert self.pool is not None
        query = """
            SELECT * FROM memory_source_index
            WHERE ($1::TEXT IS NULL OR scope = $1)
              AND ($2::TEXT IS NULL OR user_id = $2)
            ORDER BY updated_at DESC
            LIMIT $3
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, scope, user_id, limit)
            return [dict(row) for row in rows]

    async def get_memory_admin_report(self) -> dict:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT
                    COUNT(*) FILTER (WHERE scope = 'org_legacy') AS legacy_org_records,
                    COUNT(*) FILTER (
                        WHERE scope = 'session'
                          AND COALESCE(memory_type, '') <> 'conversation_context'
                    ) AS session_scoped_long_term_records,
                    COUNT(*) AS total_records
                FROM memory_source_index
                """
            )
            return dict(row) if row else {
                "legacy_org_records": 0,
                "session_scoped_long_term_records": 0,
                "total_records": 0,
            }

    async def upsert_memory_semantic_state(
        self,
        memory_id: str,
        user_id: str,
        confidence: float,
        confirmation_count: int = 0,
        contradiction_count: int = 0,
        stale: bool = False,
        confidence_recalculated_at: datetime | None = None,
    ) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO memory_semantic_state (
                    memory_id, user_id, confidence, confirmation_count,
                    contradiction_count, stale, confidence_recalculated_at, updated_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, NOW())
                ON CONFLICT (memory_id) DO UPDATE SET
                    user_id = EXCLUDED.user_id,
                    confidence = EXCLUDED.confidence,
                    confirmation_count = EXCLUDED.confirmation_count,
                    contradiction_count = EXCLUDED.contradiction_count,
                    stale = EXCLUDED.stale,
                    confidence_recalculated_at = EXCLUDED.confidence_recalculated_at,
                    updated_at = NOW()
                """,
                memory_id,
                user_id,
                confidence,
                confirmation_count,
                contradiction_count,
                stale,
                confidence_recalculated_at,
            )

    async def get_memory_semantic_state(self, memory_id: str) -> dict | None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM memory_semantic_state WHERE memory_id = $1",
                memory_id,
            )
            return dict(row) if row else None

    async def get_memory_semantic_states(self, memory_ids: list[str]) -> dict[str, dict]:
        if not memory_ids:
            return {}
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM memory_semantic_state WHERE memory_id = ANY($1::TEXT[])",
                memory_ids,
            )
            return {
                row["memory_id"]: dict(row)
                for row in rows
            }

    async def enqueue_memory_write(
        self,
        op: str,
        payload: dict,
        priority: str = "normal",
        status: str = "pending",
        next_attempt_at: datetime | None = None,
    ) -> str:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                """
                INSERT INTO memory_write_queue (
                    priority, op, payload, status, next_attempt_at, updated_at
                ) VALUES (
                    $1, $2, $3, $4, COALESCE($5, NOW()), NOW()
                )
                RETURNING id
                """,
                priority,
                op,
                json.dumps(payload),
                status,
                next_attempt_at,
            )

    async def get_due_memory_writes(self, limit: int = 10) -> list[dict]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM memory_write_queue
                WHERE status IN ('pending', 'retry')
                  AND next_attempt_at <= NOW()
                ORDER BY
                    CASE priority
                        WHEN 'critical' THEN 0
                        WHEN 'high' THEN 1
                        ELSE 2
                    END,
                    created_at ASC
                LIMIT $1
                """,
                limit,
            )
            return [dict(row) for row in rows]

    async def claim_memory_write(self, write_id: str) -> bool:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE memory_write_queue
                SET status = 'processing', attempt_count = attempt_count + 1, updated_at = NOW()
                WHERE id = $1
                  AND status IN ('pending', 'retry')
                RETURNING id
                """,
                write_id,
            )
            return bool(row)

    async def mark_memory_write_completed(self, write_id: str) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE memory_write_queue
                SET status = 'completed', updated_at = NOW(), last_error = NULL
                WHERE id = $1
                """,
                write_id,
            )

    async def mark_memory_write_failed(
        self,
        write_id: str,
        last_error: str,
        retry_delay_seconds: int = 60,
        terminal: bool = False,
    ) -> None:
        assert self.pool is not None
        next_status = "failed" if terminal else "retry"
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE memory_write_queue
                SET status = $2,
                    last_error = $3,
                    next_attempt_at = CASE
                        WHEN $2 = 'failed' THEN next_attempt_at
                        ELSE NOW() + make_interval(secs => $4)
                    END,
                    updated_at = NOW()
                WHERE id = $1
                """,
                write_id,
                next_status,
                last_error[:2000],
                retry_delay_seconds,
            )


# --- Schema SQL ---

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS episodic_memories (
    episode_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    summary TEXT NOT NULL,
    participants TEXT[] DEFAULT '{}',
    topics TEXT[] DEFAULT '{}',
    entities JSONB DEFAULT '[]',
    outcome TEXT,
    emotional_valence TEXT DEFAULT 'neutral',
    user_satisfaction FLOAT,
    importance_score FLOAT DEFAULT 0.5,
    confidence FLOAT DEFAULT 0.8,
    access_count INT DEFAULT 0,
    last_accessed TIMESTAMPTZ,
    decay_rate FLOAT DEFAULT 0.05,
    embedding_id TEXT,
    consolidated_into TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_episodic_user ON episodic_memories(user_id);
CREATE INDEX IF NOT EXISTS idx_episodic_timestamp ON episodic_memories(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_episodic_importance ON episodic_memories(importance_score DESC);

CREATE TABLE IF NOT EXISTS procedural_memories (
    procedure_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    trigger_pattern TEXT,
    steps JSONB NOT NULL,
    applicable_users TEXT[] DEFAULT '{}',
    applicable_contexts TEXT[] DEFAULT '{}',
    success_count INT DEFAULT 0,
    failure_count INT DEFAULT 0,
    success_rate FLOAT DEFAULT 0.0,
    avg_execution_time_ms INT DEFAULT 0,
    last_used TIMESTAMPTZ,
    last_modified TIMESTAMPTZ DEFAULT NOW(),
    confidence FLOAT DEFAULT 0.5,
    version INT DEFAULT 1,
    source_episode_ids TEXT[] DEFAULT '{}',
    embedding_id TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS feedback_records (
    feedback_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    turn_index INT NOT NULL,
    feedback_type TEXT NOT NULL,
    raw_signal TEXT,
    interpreted_sentiment FLOAT DEFAULT 0.0,
    affected_memory_ids TEXT[] DEFAULT '{}',
    correction_content TEXT,
    timestamp TIMESTAMPTZ DEFAULT NOW(),
    processed BOOLEAN DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_feedback_unprocessed
    ON feedback_records(processed) WHERE processed = FALSE;

CREATE TABLE IF NOT EXISTS contradiction_records (
    contradiction_id TEXT PRIMARY KEY,
    existing_fact_id TEXT NOT NULL,
    new_assertion TEXT NOT NULL,
    new_source_session_id TEXT NOT NULL,
    new_source_user_id TEXT NOT NULL,
    detected_at TIMESTAMPTZ DEFAULT NOW(),
    resolution TEXT,
    resolution_reasoning TEXT,
    resolved_at TIMESTAMPTZ,
    resolver TEXT DEFAULT 'auto'
);

CREATE TABLE IF NOT EXISTS predictive_patterns (
    pattern_id TEXT PRIMARY KEY,
    user_id TEXT,
    description TEXT NOT NULL,
    trigger_type TEXT NOT NULL,
    trigger_details JSONB DEFAULT '{}',
    predicted_action TEXT,
    confidence FLOAT DEFAULT 0.5,
    observation_count INT DEFAULT 1,
    correct_prediction_count INT DEFAULT 0,
    last_triggered TIMESTAMPTZ,
    next_expected TIMESTAMPTZ,
    proactive_message_template TEXT,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS meta_memory_entries (
    entry_id TEXT PRIMARY KEY,
    meta_type TEXT NOT NULL,
    domain TEXT,
    description TEXT NOT NULL,
    related_fact_ids TEXT[] DEFAULT '{}',
    related_episode_ids TEXT[] DEFAULT '{}',
    severity FLOAT DEFAULT 0.5,
    occurrence_count INT DEFAULT 1,
    last_occurrence TIMESTAMPTZ DEFAULT NOW(),
    resolution_strategy TEXT,
    is_resolved BOOLEAN DEFAULT FALSE,
    resolved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS consolidation_jobs (
    job_id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL,
    status TEXT DEFAULT 'pending',
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    input_params JSONB DEFAULT '{}',
    result_summary JSONB DEFAULT '{}',
    error_message TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS memory_audit_log (
    audit_id TEXT PRIMARY KEY DEFAULT gen_random_uuid()::TEXT,
    memory_type TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    action TEXT NOT NULL,
    old_value JSONB,
    new_value JSONB,
    reason TEXT,
    actor TEXT DEFAULT 'system',
    timestamp TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_memory ON memory_audit_log(memory_type, memory_id);
CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON memory_audit_log(timestamp DESC);

-- Org model tables (migrated from Neo4j)

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id TEXT PRIMARY KEY,
    name TEXT,
    communication_style TEXT DEFAULT 'neutral',
    total_sessions INT DEFAULT 0,
    avg_session_duration_minutes FLOAT DEFAULT 0.0,
    avg_turns_per_session FLOAT DEFAULT 0.0,
    peak_activity_hours INT[] DEFAULT '{}',
    frequent_entities JSONB DEFAULT '[]',
    first_interaction TIMESTAMPTZ,
    last_interaction TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS user_expertise (
    user_id TEXT NOT NULL,
    topic TEXT NOT NULL,
    confidence FLOAT DEFAULT 0.5,
    episode_count INT DEFAULT 0,
    last_updated TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (user_id, topic)
);

CREATE INDEX IF NOT EXISTS idx_expertise_topic ON user_expertise(LOWER(topic));

CREATE TABLE IF NOT EXISTS collaborations (
    person1 TEXT NOT NULL,
    person2 TEXT NOT NULL,
    interaction_count INT DEFAULT 0,
    last_interaction TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (person1, person2)
);

CREATE INDEX IF NOT EXISTS idx_collab_person1 ON collaborations(person1);
CREATE INDEX IF NOT EXISTS idx_collab_person2 ON collaborations(person2);

-- Action item tracking (proactive Chief of Staff)

CREATE TABLE IF NOT EXISTS action_items (
    item_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    assigned_by TEXT,
    description TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_id TEXT,
    source_channel TEXT,
    due_date TIMESTAMPTZ,
    status TEXT DEFAULT 'open',
    reminder_count INT DEFAULT 0,
    last_reminded TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    confidence FLOAT DEFAULT 0.7,
    extracted_text TEXT,
    notes TEXT DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

ALTER TABLE action_items ADD COLUMN IF NOT EXISTS notes TEXT DEFAULT '';
CREATE INDEX IF NOT EXISTS idx_action_items_user ON action_items(user_id, status);
CREATE INDEX IF NOT EXISTS idx_action_items_due ON action_items(due_date) WHERE status = 'open';

-- Goal threads (durable focus areas / outcomes)

CREATE TABLE IF NOT EXISTS goal_threads (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    channel_id TEXT DEFAULT '',
    thread_id TEXT DEFAULT '',
    title TEXT NOT NULL,
    status TEXT DEFAULT 'active',
    summary TEXT DEFAULT '',
    next_step TEXT DEFAULT '',
    source_message TEXT DEFAULT '',
    last_user_message TEXT DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    last_active_at TIMESTAMPTZ DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_goal_threads_user ON goal_threads(user_id, status, last_active_at DESC);
CREATE INDEX IF NOT EXISTS idx_goal_threads_updated ON goal_threads(updated_at DESC);

-- Proactive message log (anti-spam + feedback)

CREATE TABLE IF NOT EXISTS proactive_messages (
    message_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    message_type TEXT NOT NULL,
    channel_id TEXT,
    thread_ts TEXT,
    content_summary TEXT,
    sent_at TIMESTAMPTZ DEFAULT NOW(),
    acknowledged BOOLEAN DEFAULT FALSE,
    feedback TEXT
);

CREATE INDEX IF NOT EXISTS idx_proactive_user_type ON proactive_messages(user_id, message_type, sent_at DESC);

-- Browser agent tasks (autonomy plan Phase 1): one row per goal run
CREATE TABLE IF NOT EXISTS browser_tasks (
    task_id TEXT PRIMARY KEY,
    requester TEXT NOT NULL,
    goal TEXT NOT NULL,
    start_url TEXT DEFAULT '',
    status TEXT DEFAULT 'queued',
    success BOOLEAN,
    result TEXT DEFAULT '',
    final_url TEXT DEFAULT '',
    steps INT DEFAULT 0,
    cost_usd DOUBLE PRECISION DEFAULT 0,
    error TEXT DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    finished_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_browser_tasks_requester ON browser_tasks(requester, created_at DESC);

-- Browser watches: recurring checks with a condition ("tell me when the
-- price of X drops below Y") and an optional follow-up goal
CREATE TABLE IF NOT EXISTS browser_watches (
    watch_id TEXT PRIMARY KEY,
    requester TEXT NOT NULL,
    check_goal TEXT NOT NULL,
    condition TEXT NOT NULL,
    then_goal TEXT DEFAULT '',
    every_minutes INT DEFAULT 60,
    status TEXT DEFAULT 'active',
    last_value TEXT DEFAULT '',
    last_checked TIMESTAMPTZ,
    triggered_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Per-person details used on their behalf (name, phone, addresses, company
-- billing info). Plain data the browser agent may type; logins go in the
-- vault. slack_id 'org' holds company-wide facts everyone inherits.
CREATE TABLE IF NOT EXISTS user_details (
    slack_id TEXT PRIMARY KEY,
    fields JSONB NOT NULL DEFAULT '{}',
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Data sync state (incremental cursors per source per user)

CREATE TABLE IF NOT EXISTS data_sync_state (
    user_id TEXT NOT NULL,
    source TEXT NOT NULL,
    last_sync_at TIMESTAMPTZ,
    sync_cursor TEXT,
    items_synced INT DEFAULT 0,
    errors INT DEFAULT 0,
    metadata JSONB DEFAULT '{}',
    PRIMARY KEY (user_id, source)
);

-- User identity mapping (name/email/Slack-ID resolver)

CREATE TABLE IF NOT EXISTS user_identities (
    slack_id TEXT PRIMARY KEY,
    real_name TEXT NOT NULL,
    display_name TEXT DEFAULT '',
    email TEXT DEFAULT '',
    title TEXT DEFAULT '',
    timezone TEXT DEFAULT '',
    synced_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_identities_name ON user_identities(LOWER(real_name));
CREATE INDEX IF NOT EXISTS idx_identities_display ON user_identities(LOWER(display_name));
CREATE INDEX IF NOT EXISTS idx_identities_email ON user_identities(LOWER(email));

-- Tracked communications (dropped ball detection)

CREATE TABLE IF NOT EXISTS tracked_communications (
    comm_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    sender TEXT NOT NULL,
    comm_type TEXT NOT NULL,
    subject TEXT DEFAULT '',
    snippet TEXT DEFAULT '',
    received_at TIMESTAMPTZ NOT NULL,
    replied_at TIMESTAMPTZ,
    nudge_count INT DEFAULT 0,
    last_nudged TIMESTAMPTZ,
    status TEXT DEFAULT 'pending',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tracked_comms_user ON tracked_communications(user_id, status);
CREATE INDEX IF NOT EXISTS idx_tracked_comms_received ON tracked_communications(received_at) WHERE status = 'pending';

-- Decision log

CREATE TABLE IF NOT EXISTS decision_log (
    decision_id TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    context TEXT DEFAULT '',
    decided_by TEXT[] DEFAULT '{}',
    source_type TEXT NOT NULL,
    source_id TEXT DEFAULT '',
    topics TEXT[] DEFAULT '{}',
    confidence FLOAT DEFAULT 0.7,
    decided_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_decisions_topics ON decision_log USING GIN(topics);
CREATE INDEX IF NOT EXISTS idx_decisions_date ON decision_log(decided_at DESC);

-- Memory source index / overlay / queue

CREATE TABLE IF NOT EXISTS memory_source_index (
    external_key TEXT PRIMARY KEY,
    memory_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    user_id TEXT,
    run_id TEXT,
    memory_type TEXT,
    content_hash TEXT NOT NULL,
    metadata JSONB DEFAULT '{}',
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memory_source_scope ON memory_source_index(scope, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_memory_source_user ON memory_source_index(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS memory_semantic_state (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    confidence FLOAT DEFAULT 0.5,
    confirmation_count INT DEFAULT 0,
    contradiction_count INT DEFAULT 0,
    stale BOOLEAN DEFAULT FALSE,
    confidence_recalculated_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memory_semantic_state_user ON memory_semantic_state(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS memory_write_queue (
    id TEXT PRIMARY KEY DEFAULT gen_random_uuid()::TEXT,
    priority TEXT NOT NULL DEFAULT 'normal',
    op TEXT NOT NULL,
    payload JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempt_count INT DEFAULT 0,
    next_attempt_at TIMESTAMPTZ DEFAULT NOW(),
    last_error TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memory_write_queue_due
    ON memory_write_queue(status, next_attempt_at, priority, created_at);

-- Execution tracing / debug ledger

CREATE TABLE IF NOT EXISTS execution_runs (
    run_id TEXT PRIMARY KEY,
    run_type TEXT NOT NULL,
    request_id TEXT,
    session_id TEXT,
    user_id TEXT,
    channel TEXT,
    thread_id TEXT,
    job_id TEXT,
    job_name TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    sampled_detail BOOLEAN DEFAULT FALSE,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    duration_ms BIGINT,
    model TEXT DEFAULT '',
    response_preview TEXT DEFAULT '',
    error_code TEXT DEFAULT '',
    error_summary TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_execution_runs_request ON execution_runs(request_id);
CREATE INDEX IF NOT EXISTS idx_execution_runs_session ON execution_runs(session_id, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_execution_runs_job ON execution_runs(job_name, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_execution_runs_status ON execution_runs(status, started_at DESC);

CREATE TABLE IF NOT EXISTS execution_events (
    event_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES execution_runs(run_id) ON DELETE CASCADE,
    phase TEXT NOT NULL,
    event_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    duration_ms BIGINT,
    payload_summary_json JSONB,
    payload_raw_json JSONB,
    payload_hash TEXT DEFAULT '',
    sampled BOOLEAN DEFAULT FALSE,
    contains_raw BOOLEAN DEFAULT FALSE,
    size_bytes BIGINT
);

CREATE INDEX IF NOT EXISTS idx_execution_events_run ON execution_events(run_id, timestamp ASC);
CREATE INDEX IF NOT EXISTS idx_execution_events_phase ON execution_events(run_id, phase, timestamp ASC);

CREATE TABLE IF NOT EXISTS tool_execution_log (
    tool_call_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES execution_runs(run_id) ON DELETE CASCADE,
    tool_name TEXT NOT NULL,
    provider TEXT NOT NULL,
    user_id TEXT DEFAULT '',
    approved BOOLEAN DEFAULT FALSE,
    approval_id TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'ok',
    latency_ms BIGINT,
    input_summary_json JSONB,
    output_summary_json JSONB,
    input_raw_json JSONB,
    output_raw_json JSONB,
    error_code TEXT DEFAULT '',
    error_message TEXT DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tool_execution_run ON tool_execution_log(run_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_tool_execution_tool ON tool_execution_log(tool_name, created_at DESC);

CREATE TABLE IF NOT EXISTS approval_events (
    approval_id TEXT NOT NULL,
    run_id TEXT REFERENCES execution_runs(run_id) ON DELETE CASCADE,
    tool_name TEXT NOT NULL,
    requester_user_id TEXT DEFAULT '',
    status TEXT NOT NULL,
    requested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at TIMESTAMPTZ,
    resolver_user_id TEXT DEFAULT '',
    PRIMARY KEY (approval_id, status)
);

CREATE INDEX IF NOT EXISTS idx_approval_events_run ON approval_events(run_id, requested_at ASC);
"""
