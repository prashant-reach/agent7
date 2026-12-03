"""Audit trail — logs every agent action for compliance and debugging."""

import logging

from agent7.stores.postgres_store import PostgresStore

logger = logging.getLogger(__name__)


class AuditLogger:
    """Append-only audit log for all agent actions."""

    def __init__(self, postgres: PostgresStore):
        self.postgres = postgres

    async def log_action(
        self,
        memory_type: str,
        memory_id: str,
        action: str,
        reason: str = "",
        actor: str = "system",
    ) -> None:
        """Log a memory mutation to the audit trail."""
        await self.postgres.log_memory_audit(
            memory_type=memory_type,
            memory_id=memory_id,
            action=action,
            reason=reason,
            actor=actor,
        )
