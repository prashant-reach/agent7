"""Durable execution trace recorder for requests and background jobs."""

from __future__ import annotations

import logging
import random
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from agent7.observability.context import TraceContext
from agent7.observability.metrics import debug_trace_runs_total
from agent7.observability.redaction import build_payload_artifacts, summarize_text
from agent7.stores.postgres_store import PostgresStore

logger = logging.getLogger(__name__)


class TraceRecorder:
    """Stores execution summaries, detailed events, tool calls, and approvals."""

    def __init__(
        self,
        postgres: PostgresStore,
        *,
        enabled: bool = True,
        success_sample_rate: float = 0.10,
        capture_raw_failures: bool = True,
    ):
        self.postgres = postgres
        self.enabled = enabled
        self.success_sample_rate = success_sample_rate
        self.capture_raw_failures = capture_raw_failures

    async def start_run(
        self,
        *,
        run_type: str,
        request_id: str = "",
        session_id: str = "",
        user_id: str = "",
        channel: str = "",
        thread_id: str = "",
        job_id: str = "",
        job_name: str = "",
        model: str = "",
        force_detail: bool = False,
    ) -> TraceContext | None:
        """Create the top-level execution run row and return bound context."""
        if not self.enabled:
            return None

        sampled_detail = force_detail or run_type == "job" or random.random() < self.success_sample_rate
        run_id = str(uuid4())
        started_at = datetime.now(UTC)
        try:
            await self.postgres.create_execution_run({
                "run_id": run_id,
                "run_type": run_type,
                "request_id": request_id,
                "session_id": session_id,
                "user_id": user_id,
                "channel": channel,
                "thread_id": thread_id,
                "job_id": job_id,
                "job_name": job_name,
                "status": "running",
                "sampled_detail": sampled_detail,
                "started_at": started_at,
                "model": model,
            })
            debug_trace_runs_total.labels(
                run_type=run_type,
                status="running",
                sampled_detail=str(sampled_detail).lower(),
            ).inc()
        except Exception:
            logger.exception("Failed to create execution run for %s", request_id or job_name)
            return None

        return TraceContext(
            run_id=run_id,
            run_type=run_type,
            sampled_detail=sampled_detail,
            request_id=request_id,
            session_id=session_id,
            user_id=user_id,
            channel=channel,
            thread_id=thread_id,
            job_id=job_id,
            job_name=job_name,
        )

    async def record_event(
        self,
        *,
        run_id: str,
        phase: str,
        event_type: str,
        status: str = "ok",
        payload: Any | None = None,
        duration_ms: int | None = None,
        sampled_detail: bool = False,
        capture_raw: bool = False,
    ) -> None:
        """Record an execution event, with raw payloads only when allowed."""
        if not self.enabled:
            return
        include_raw = bool(capture_raw and self.capture_raw_failures)
        artifacts = build_payload_artifacts(payload, include_raw=include_raw)
        try:
            await self.postgres.create_execution_event({
                "run_id": run_id,
                "phase": phase,
                "event_type": event_type,
                "status": status,
                "duration_ms": duration_ms,
                "payload_summary_json": artifacts["summary"],
                "payload_raw_json": artifacts["raw"],
                "payload_hash": artifacts["hash"],
                "sampled": sampled_detail,
                "contains_raw": artifacts["contains_raw"],
                "size_bytes": artifacts["size_bytes"],
            })
        except Exception:
            logger.exception("Failed to record execution event %s/%s", phase, event_type)

    async def record_tool_call(
        self,
        *,
        run_id: str,
        tool_name: str,
        provider: str,
        user_id: str,
        approved: bool,
        approval_id: str = "",
        status: str = "ok",
        latency_ms: int | None = None,
        tool_input: Any | None = None,
        tool_output: Any | None = None,
        error_code: str = "",
        error_message: str = "",
        sampled_detail: bool = False,
        capture_raw: bool = False,
    ) -> None:
        """Persist a normalized tool execution record."""
        if not self.enabled:
            return
        include_raw = bool(capture_raw and self.capture_raw_failures)
        input_artifacts = build_payload_artifacts(tool_input, include_raw=include_raw)
        output_artifacts = build_payload_artifacts(tool_output, include_raw=include_raw)
        try:
            await self.postgres.create_tool_execution_log({
                "tool_call_id": str(uuid4()),
                "run_id": run_id,
                "tool_name": tool_name,
                "provider": provider,
                "user_id": user_id,
                "approved": approved,
                "approval_id": approval_id,
                "status": status,
                "latency_ms": latency_ms,
                "input_summary_json": input_artifacts["summary"],
                "output_summary_json": output_artifacts["summary"],
                "input_raw_json": input_artifacts["raw"],
                "output_raw_json": output_artifacts["raw"],
                "error_code": error_code,
                "error_message": summarize_text(error_message, limit=300),
            })
        except Exception:
            logger.exception("Failed to record tool call %s", tool_name)

    async def record_approval(
        self,
        *,
        approval_id: str,
        run_id: str,
        tool_name: str,
        requester_user_id: str,
        status: str,
        resolver_user_id: str = "",
        requested_at: datetime | None = None,
        resolved_at: datetime | None = None,
    ) -> None:
        """Persist approval state transitions."""
        if not self.enabled:
            return
        try:
            await self.postgres.create_approval_event({
                "approval_id": approval_id,
                "run_id": run_id,
                "tool_name": tool_name,
                "requester_user_id": requester_user_id,
                "status": status,
                "requested_at": requested_at or datetime.now(UTC),
                "resolved_at": resolved_at,
                "resolver_user_id": resolver_user_id,
            })
        except Exception:
            logger.exception("Failed to record approval event %s", approval_id)

    async def finish_run(
        self,
        *,
        run_id: str,
        run_type: str = "request",
        sampled_detail: bool = False,
        status: str = "success",
        response_preview: str = "",
        model: str = "",
        error_code: str = "",
        error_summary: str = "",
    ) -> None:
        """Mark a run complete."""
        if not self.enabled:
            return
        try:
            await self.postgres.complete_execution_run(
                run_id=run_id,
                status=status,
                response_preview=summarize_text(response_preview, limit=500),
                model=model,
                error_code=error_code,
                error_summary=summarize_text(error_summary, limit=500),
            )
            debug_trace_runs_total.labels(
                run_type=run_type,
                status=status,
                sampled_detail=str(sampled_detail).lower(),
            ).inc()
        except Exception:
            logger.exception("Failed to complete execution run %s", run_id)

    async def fail_run(
        self,
        *,
        run_id: str,
        run_type: str = "request",
        sampled_detail: bool = True,
        error_code: str,
        error_summary: str,
        response_preview: str = "",
        model: str = "",
    ) -> None:
        """Mark a run failed."""
        await self.finish_run(
            run_id=run_id,
            run_type=run_type,
            sampled_detail=sampled_detail,
            status="failed",
            response_preview=response_preview,
            model=model,
            error_code=error_code,
            error_summary=error_summary,
        )
