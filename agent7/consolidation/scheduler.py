"""Consolidation scheduler — APScheduler + Redis distributed locks for 10 background jobs."""

from __future__ import annotations

import logging
import time
import uuid

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from agent7.observability.context import bind_component, bind_trace_context, clear_trace_context
from agent7.observability.metrics import job_duration, jobs_total
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore

logger = logging.getLogger(__name__)


class ConsolidationScheduler:
    """Manages all background memory consolidation jobs.

    Uses APScheduler for scheduling and Redis distributed locks
    to prevent concurrent execution across multiple workers.
    """

    def __init__(self, redis: RedisStore, postgres: PostgresStore, trace_recorder=None):
        self.redis = redis
        self.postgres = postgres
        self.trace = trace_recorder
        self.scheduler = AsyncIOScheduler()
        self._handlers: dict[str, callable] = {}

    def register_job(
        self,
        name: str,
        cron: str,
        handler: callable,
        timeout_seconds: int = 300,
    ) -> None:
        """Register a consolidation job with its schedule and handler."""
        self._handlers[name] = handler

        async def wrapped():
            await self._run_with_lock(name, handler, timeout_seconds)

        self.scheduler.add_job(
            wrapped,
            trigger=CronTrigger.from_crontab(cron),
            id=name,
            name=name,
            max_instances=1,
            misfire_grace_time=60,
        )

    async def _run_with_lock(
        self, job_name: str, handler: callable, timeout: int
    ) -> None:
        """Execute a job with distributed locking."""
        lock_token = str(uuid.uuid4())
        job_id = str(uuid.uuid4())
        trace_context = None
        started = time.perf_counter()

        if self.trace:
            trace_context = await self.trace.start_run(
                run_type="job",
                job_id=job_id,
                job_name=job_name,
                force_detail=True,
            )
            if trace_context:
                bind_trace_context(trace_context)
                bind_component("scheduler")

        acquired = await self.redis.acquire_lock(
            f"consolidation:{job_name}", lock_token, timeout
        )
        if not acquired:
            jobs_total.labels(job_name=job_name, status="skipped").inc()
            logger.info("Job '%s' already running on another worker, skipping", job_name)
            if trace_context and self.trace:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="JOB",
                    event_type="lock.skipped",
                    status="skipped",
                    payload={"job_name": job_name},
                    sampled_detail=True,
                )
                await self.trace.finish_run(
                    run_id=trace_context.run_id,
                    run_type=trace_context.run_type,
                    sampled_detail=True,
                    status="skipped",
                    response_preview=f"{job_name} skipped because another worker already held the lock.",
                )
                clear_trace_context()
            return

        try:
            if trace_context and self.trace:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="JOB",
                    event_type="lock.acquired",
                    payload={"job_name": job_name},
                    sampled_detail=True,
                )
            await self.postgres.record_job_start(job_id, job_name)
            result = await handler()
            await self.postgres.record_job_complete(job_id, result or {})
            jobs_total.labels(job_name=job_name, status="success").inc()
            job_duration.labels(job_name=job_name, status="success").observe(
                time.perf_counter() - started
            )
            if trace_context and self.trace:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="JOB",
                    event_type="job.completed",
                    payload=result or {},
                    duration_ms=int((time.perf_counter() - started) * 1000),
                    sampled_detail=True,
                )
                await self.trace.finish_run(
                    run_id=trace_context.run_id,
                    run_type=trace_context.run_type,
                    sampled_detail=True,
                    status="success",
                    response_preview=str(result or {}),
                )
            logger.info("Job '%s' completed: %s", job_name, result)

        except Exception as e:
            await self.postgres.record_job_failure(job_id, str(e))
            jobs_total.labels(job_name=job_name, status="failed").inc()
            job_duration.labels(job_name=job_name, status="failed").observe(
                time.perf_counter() - started
            )
            if trace_context and self.trace:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="JOB",
                    event_type="job.failed",
                    status="failed",
                    payload={"error": str(e)},
                    duration_ms=int((time.perf_counter() - started) * 1000),
                    sampled_detail=True,
                    capture_raw=True,
                )
                await self.trace.fail_run(
                    run_id=trace_context.run_id,
                    run_type=trace_context.run_type,
                    sampled_detail=True,
                    error_code="job_failed",
                    error_summary=str(e),
                )
            logger.exception("Job '%s' failed", job_name)

        finally:
            await self.redis.release_lock(f"consolidation:{job_name}", lock_token)
            if trace_context:
                clear_trace_context()

    def start(self) -> None:
        """Start the scheduler."""
        logger.info("Starting consolidation scheduler with %d jobs", len(self._handlers))
        self.scheduler.start()

    def stop(self) -> None:
        """Stop the scheduler."""
        self.scheduler.shutdown()
