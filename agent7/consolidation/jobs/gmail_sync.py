"""Gmail sync job — background ingestion of email context.

Runs every 2 hours. For each user with an active Gmail/Google Super connection,
fetches recent emails and uses Claude to extract decisions, action items, and
key context. Stores in PostgreSQL (action items) and the memory store (context).
"""

import hashlib
import json
import logging
import uuid
from datetime import datetime

from agent7.engine.agent import Agent7Engine
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore
from agent7.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

GMAIL_EXTRACTION_PROMPT = """You are extracting actionable information from email summaries.

Given a batch of email summaries, extract:

1. "action_items": Tasks or commitments mentioned in emails.
   Format: [{"assignee": "person name", "description": "what needs to be done", "due_date": "ISO date or null", "confidence": 0.0-1.0, "email_subject": "subject line"}]

2. "decisions": Key decisions communicated via email.
   Format: [{"decision": "what was decided", "who": "decision maker", "email_subject": "subject line"}]

3. "key_context": Important information worth remembering.
   Format: [{"summary": "1-2 sentence summary", "topic": "category", "email_subject": "subject line"}]

Be conservative. Only extract clear, actionable items. Ignore newsletters, automated notifications, and marketing emails.

Return valid JSON only."""


class GmailSyncJob:
    """Syncs Gmail for all connected users and extracts knowledge."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        agent_engine: Agent7Engine,
        tool_registry: ToolRegistry,
        memory_store=None,
    ):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine
        self.tools = tool_registry
        self.memory = memory_store

    async def run(self) -> dict:
        """Sync Gmail for all connected users."""
        users_processed = 0
        total_items = 0

        # Get users with active Gmail connections
        connected_users = await self._get_gmail_users()
        if not connected_users:
            return {"users_processed": 0, "note": "no gmail connections found"}

        for user_id in connected_users:
            try:
                items = await self._sync_user_gmail(user_id)
                total_items += items
                users_processed += 1
            except Exception:
                logger.exception("Gmail sync failed for user %s", user_id)
                await self.postgres.update_sync_state(
                    user_id, "gmail", errors=1,
                )

        return {"users_processed": users_processed, "items_extracted": total_items}

    async def _get_gmail_users(self) -> list[str]:
        """Get user IDs from the org roster (domain-wide delegation reaches all)."""
        try:
            identities = await self.tools.postgres.get_all_user_identities()
            return [i["slack_id"] for i in identities if i.get("slack_id")]
        except Exception:
            logger.debug("Could not fetch org roster from Postgres")
        return []

    async def _sync_user_gmail(self, user_id: str) -> int:
        """Sync one user's Gmail and return count of items extracted."""
        # Check sync state for cursor
        sync_state = await self.postgres.get_sync_state(user_id, "gmail")
        query = "is:important newer_than:2d"
        if sync_state and sync_state.get("sync_cursor"):
            query = "is:important newer_than:4h"

        # Fetch emails via native Gmail tool
        try:
            emails_result = await self.tools.execute_tool(
                "gmail_fetch_emails",
                {"query": query, "max_results": 30},
                entity_id=user_id,
            )
        except Exception:
            logger.debug("Gmail fetch_emails failed for %s", user_id)
            return 0

        if not emails_result or isinstance(emails_result, dict) and emails_result.get("error"):
            return 0

        # Format email summaries for Claude
        email_text = self._format_emails(emails_result)
        if not email_text or len(email_text) < 50:
            await self.postgres.update_sync_state(user_id, "gmail", items_synced=0)
            return 0

        # Extract with Claude (use fast model via reduced max_iterations)
        extraction_text = (await self.agent.run_agentic_loop(
            system_prompt=GMAIL_EXTRACTION_PROMPT,
            messages=[{"role": "user", "content": email_text[:12000]}],
            tool_schemas=[],
            max_iterations=1,
            user_id=user_id,
        )).text

        extraction = self._parse_json(extraction_text)
        if not extraction:
            return 0

        items_count = 0

        # Save action items
        for item in extraction.get("action_items", []):
            due_date = None
            if item.get("due_date"):
                try:
                    due_date = datetime.fromisoformat(item["due_date"])
                except (ValueError, TypeError):
                    pass

            await self.postgres.save_action_item({
                "item_id": str(uuid.uuid4()),
                "user_id": item.get("assignee", user_id),
                "assigned_by": "email",
                "description": item.get("description", ""),
                "source_type": "email",
                "source_id": item.get("email_subject", ""),
                "due_date": due_date,
                "confidence": item.get("confidence", 0.6),
                "extracted_text": item.get("description", ""),
            })
            items_count += 1

        # Store key context in the memory store
        if self.memory and self.memory.is_available:
            for ctx in extraction.get("key_context", [])[:5]:
                summary = (ctx.get("summary") or "").strip()
                subject = (ctx.get("email_subject") or "unknown").strip()
                if not summary:
                    continue
                source_hash = hashlib.sha1(f"{subject}:{summary}".encode()).hexdigest()[:16]
                await self.memory.upsert_source_memory(
                    external_key=f"gmail:{user_id}:{source_hash}",
                    scope="user",
                    user_id=user_id,
                    content=summary,
                    memory_type="semantic_memory",
                    metadata={
                        "source": "gmail",
                        "topic": ctx.get("topic", ""),
                        "email_subject": subject,
                    },
                    write_policy="best_effort",
                )

        await self.postgres.update_sync_state(
            user_id, "gmail",
            cursor=datetime.utcnow().isoformat(),
            items_synced=items_count,
        )

        return items_count

    @staticmethod
    def _format_emails(emails_result) -> str:
        """Format email results into a text summary for Claude."""
        if isinstance(emails_result, str):
            return emails_result

        if isinstance(emails_result, dict):
            messages = emails_result.get("messages", emails_result.get("data", []))
        elif isinstance(emails_result, list):
            messages = emails_result
        else:
            return str(emails_result)[:5000]

        lines = []
        for msg in messages[:30]:
            if isinstance(msg, dict):
                subject = msg.get("subject", msg.get("Subject", "No subject"))
                sender = msg.get("from", msg.get("From", "Unknown"))
                snippet = msg.get("snippet", msg.get("body", ""))[:300]
                lines.append(f"From: {sender}\nSubject: {subject}\n{snippet}\n---")
            else:
                lines.append(str(msg)[:300])

        return "\n".join(lines)

    @staticmethod
    def _parse_json(text: str) -> dict | None:
        """Extract JSON from Claude's response."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass
        return None
