"""Document sync job — periodically crawls connected sources for new/updated content.

Runs every 6 hours. Checks Google Drive, Notion, Confluence, and Slack channels
for documents that have been created or modified since the last sync, then pushes
them through the ingestion pipeline (chunk → embed → store in Qdrant).

This complements real-time Slack file ingestion by catching content shared in
other tools or older Slack messages that weren't captured live.
"""

import logging
from datetime import datetime

from agent7.ingestion.pipeline import IngestionPipeline
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore

logger = logging.getLogger(__name__)

# Redis key for tracking last sync timestamps per source
SYNC_TS_KEY = "agent7:doc_sync:last_ts"


class DocumentSyncJob:
    """Periodic document sync across all connected sources."""

    def __init__(
        self,
        pipeline: IngestionPipeline,
        postgres: PostgresStore,
        redis: RedisStore,
        slack_bot_token: str = "",
        google_service_account_info: dict | None = None,
        privilege_guard=None,
    ):
        self.pipeline = pipeline
        self.postgres = postgres
        self.redis = redis
        self.slack_bot_token = slack_bot_token
        self.google_service_account_info = google_service_account_info
        # DrivePrivilegeGuard — files under protected folders must NEVER be
        # ingested into org-scoped memory (memory search would leak their
        # content to everyone, bypassing Drive ACLs). None = no filtering.
        self.privilege_guard = privilege_guard

    async def run(self) -> dict:
        """Run sync across all configured sources."""
        total_docs = 0
        total_chunks = 0
        errors = 0

        # 1. Sync Slack channel history
        if self.slack_bot_token:
            result = await self._sync_slack()
            total_docs += result.get("documents", 0)
            total_chunks += result.get("total_chunks", 0)
            errors += result.get("errors", 0)

        # 2. Sync Google Drive
        if self.google_service_account_info:
            result = await self._sync_google_drive()
            total_docs += result.get("documents", 0)
            total_chunks += result.get("total_chunks", 0)
            errors += result.get("errors", 0)

        # Update last sync timestamp
        await self.redis.redis.hset(
            SYNC_TS_KEY, "last_run", datetime.utcnow().isoformat()
        )

        logger.info(
            "Document sync complete: %d docs, %d chunks, %d errors",
            total_docs, total_chunks, errors,
        )
        return {
            "documents": total_docs,
            "total_chunks": total_chunks,
            "errors": errors,
        }

    async def _sync_slack(self) -> dict:
        """Sync recent messages from active Slack channels."""
        try:
            from agent7.ingestion.sources.slack_history import SlackHistorySource

            source = SlackHistorySource(self.slack_bot_token)
            channels = await source.list_channels()

            # Only sync channels with meaningful activity (>5 members)
            active_channels = [c for c in channels if c.get("num_members", 0) >= 5]

            # Check last sync time for Slack
            last_ts = await self.redis.redis.hget(SYNC_TS_KEY, "slack")
            days_back = 7 if not last_ts else 1  # Full week on first run, then daily

            documents = []
            for channel in active_channels[:20]:  # Cap at 20 channels per sync
                doc = await source.fetch_channel_history(
                    channel_id=channel["id"],
                    days_back=days_back,
                    max_messages=200,
                )
                if doc and len(doc.get("text", "")) > 100:
                    documents.append(doc)

            if documents:
                result = await self.pipeline.ingest_batch(documents)
                await self.redis.redis.hset(
                    SYNC_TS_KEY, "slack", datetime.utcnow().isoformat()
                )
                return result

        except Exception:
            logger.exception("Slack sync failed")
            return {"documents": 0, "total_chunks": 0, "errors": 1}

        return {"documents": 0, "total_chunks": 0, "errors": 0}

    async def _sync_google_drive(self) -> dict:
        """Sync recently modified documents from Google Drive."""
        try:
            from agent7.ingestion.sources.google_drive import GoogleDriveSource

            source = GoogleDriveSource(self.google_service_account_info)

            # Fetch recently modified files
            files = await source.list_files(max_results=50)

            documents = []
            skipped_protected = 0
            for f in files:
                if self.privilege_guard is not None and self.privilege_guard.ingest_blocked(
                    f.get("parents"), f.get("id", "")
                ):
                    skipped_protected += 1
                    continue
                doc = await source.fetch_document(f["id"])
                if doc:
                    documents.append(doc)
            if skipped_protected:
                logger.info(
                    "Drive sync: skipped %d file(s) in protected folders", skipped_protected
                )

            if documents:
                result = await self.pipeline.ingest_batch(documents)
                await self.redis.redis.hset(
                    SYNC_TS_KEY, "google_drive", datetime.utcnow().isoformat()
                )
                return result

        except Exception:
            logger.exception("Google Drive sync failed")
            return {"documents": 0, "total_chunks": 0, "errors": 1}

        return {"documents": 0, "total_chunks": 0, "errors": 0}
