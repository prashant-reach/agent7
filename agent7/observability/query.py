"""Query helpers for Slack-facing debug workflows."""

from __future__ import annotations

from agent7.stores.postgres_store import PostgresStore


class DebugQueryService:
    """Read-only query helpers for incident investigation."""

    def __init__(self, postgres: PostgresStore):
        self.postgres = postgres

    async def get_recent_failures(self, limit: int = 10) -> list[dict]:
        return await self.postgres.get_recent_failed_execution_runs(limit=limit)

    async def get_request_trace(self, request_id: str, include_raw: bool = False) -> dict | None:
        run = await self.postgres.get_execution_run_by_request_id(request_id)
        if not run:
            return None
        return await self._hydrate_run(run, include_raw=include_raw)

    async def get_session_runs(self, session_id: str, limit: int = 10) -> list[dict]:
        return await self.postgres.get_execution_runs_by_session(session_id=session_id, limit=limit)

    async def get_job_trace(
        self, job_id: str | None = None, job_name: str | None = None, limit: int = 10
    ) -> list[dict]:
        return await self.postgres.get_job_execution_runs(job_id=job_id, job_name=job_name, limit=limit)

    async def get_run_trace(self, run_id: str, include_raw: bool = False) -> dict | None:
        run = await self.postgres.get_execution_run(run_id=run_id)
        if not run:
            return None
        return await self._hydrate_run(run, include_raw=include_raw)

    async def _hydrate_run(self, run: dict, *, include_raw: bool = False) -> dict:
        run_id = run["run_id"]
        events = await self.postgres.get_execution_events(run_id=run_id, include_raw=include_raw)
        tools = await self.postgres.get_tool_execution_logs(run_id=run_id, include_raw=include_raw)
        approvals = await self.postgres.get_approval_events(run_id=run_id)
        return {
            "run": run,
            "events": events,
            "tools": tools,
            "approvals": approvals,
        }
