"""Debug trace cleanup job — prune old execution trace rows from Postgres.

Runs daily at 1 AM UTC. Deletes execution_runs, execution_events,
tool_execution_log, and approval_events rows older than the configured
retention window (default: 30 days).
"""

import logging

from agent7.stores.postgres_store import PostgresStore

logger = logging.getLogger(__name__)


class DebugTraceCleanupJob:
    """Prunes old debug trace rows to prevent unbounded table growth."""

    def __init__(self, postgres: PostgresStore, retention_days: int = 30):
        self.postgres = postgres
        self.retention_days = retention_days

    async def run(self) -> dict:
        """Delete trace rows older than retention_days."""
        try:
            result = await self.postgres.cleanup_execution_traces(self.retention_days)
            deleted = result.get("deleted", 0) if isinstance(result, dict) else 0
            logger.info(
                "Debug trace cleanup: removed %d rows older than %d days",
                deleted,
                self.retention_days,
            )
            return {"deleted": deleted, "retention_days": self.retention_days}
        except Exception:
            logger.exception("Debug trace cleanup failed")
            return {"error": "cleanup failed", "retention_days": self.retention_days}
