"""Granola sync job — ingests meeting notes, extracts action items and decisions.

Runs every 30 minutes. Fetches new Granola meeting notes, uses Claude to
extract action items, decisions, and follow-up needs. Stores results in
PostgreSQL (action items) and the memory store (meeting context).
"""

import json
import logging
import uuid
from datetime import datetime

from agent7.engine.agent import Agent7Engine
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore

logger = logging.getLogger(__name__)

GRANOLA_EXTRACTION_PROMPT = """You are extracting structured data from a meeting transcript.

Analyze the meeting and return a JSON object with:

1. "action_items": Commitments or tasks assigned during the meeting.
   Format: [{"assignee": "person name", "description": "what they need to do", "due_date": "ISO date or null", "confidence": 0.0-1.0}]

2. "decisions": Key decisions made during the meeting.
   Format: [{"decision": "what was decided", "context": "brief context", "participants": ["names"]}]

3. "follow_up_needed": true/false — whether unresolved items need a follow-up meeting.

4. "follow_up_suggestion": If follow_up_needed is true, suggest when and why.

5. "key_topics": ["topic1", "topic2", ...] — main topics discussed.

6. "summary": A 2-3 sentence summary of the meeting.

Only extract clear, explicitly stated items. Be conservative with action items — they must be real commitments, not vague intentions.

Return valid JSON only."""


class GranolaSyncJob:
    """Syncs Granola meeting notes and extracts structured knowledge."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        agent_engine: Agent7Engine,
        memory_store=None,
    ):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine
        self.memory = memory_store

    async def run(self) -> dict:
        """Fetch new Granola notes and extract knowledge."""
        from agent7.tools.mcp_servers.internal_tools import (
            granola_get_note,
            granola_list_notes,
        )

        notes_processed = 0
        items_extracted = 0

        # Get sync cursor
        sync_state = await self.postgres.get_sync_state("system", "granola")
        last_sync = sync_state["last_sync_at"].isoformat() if sync_state and sync_state.get("last_sync_at") else ""

        # Fetch new notes
        result = await granola_list_notes(created_after=last_sync, limit=20)
        if result.get("error"):
            logger.warning("Granola list_notes failed: %s", result["error"])
            return {"error": result["error"], "notes_processed": 0}

        notes = result.get("notes", [])
        if not notes:
            return {"notes_processed": 0, "items_extracted": 0}

        for note_summary in notes:
            note_id = note_summary.get("id") or note_summary.get("note_id", "")
            if not note_id:
                continue

            # Check if already processed
            cache_key = f"granola:processed:{note_id}"
            if await self.redis.cache_get(cache_key):
                continue

            try:
                # Get full note with transcript
                note = await granola_get_note(note_id, include_transcript=True)
                if note.get("error"):
                    logger.debug("Skipping note %s: %s", note_id, note.get("error"))
                    continue

                # Build context for Claude
                title = note.get("title", "Untitled meeting")
                transcript = note.get("transcript", note.get("content", ""))
                creator = note.get("creator", {})
                creator_name = creator.get("name", "") if isinstance(creator, dict) else ""

                note_text = f"Meeting: {title}\n"
                if creator_name:
                    note_text += f"Organizer: {creator_name}\n"
                note_text += f"\n{transcript}"

                # Use Claude to extract structured data
                extraction_text = (await self.agent.run_agentic_loop(
                    system_prompt=GRANOLA_EXTRACTION_PROMPT,
                    messages=[{"role": "user", "content": note_text[:15000]}],
                    tool_schemas=[],
                    max_iterations=1,
                    user_id="system",
                )).text

                # Parse extraction
                extraction = self._parse_json(extraction_text)
                if not extraction:
                    logger.debug("Could not parse extraction for note %s", note_id)
                    await self.redis.cache_set(cache_key, "parsed_fail", ttl=86400)
                    continue

                # Save action items
                for item in extraction.get("action_items", []):
                    description = (item.get("description") or "").strip()
                    if len(description) < 10:
                        logger.info("Granola sync: skipping item with short/empty description: %r", description[:50])
                        continue

                    assignee = (item.get("assignee") or "unknown").strip() or "unknown"

                    due_date = None
                    if item.get("due_date"):
                        try:
                            due_date = datetime.fromisoformat(item["due_date"])
                        except (ValueError, TypeError):
                            pass

                    logger.info(
                        "Granola sync: saving action item — assignee=%s, desc=%s",
                        assignee, description[:80],
                    )

                    await self.postgres.save_action_item({
                        "item_id": str(uuid.uuid4()),
                        "user_id": assignee,
                        "assigned_by": creator_name or "meeting",
                        "description": description,
                        "source_type": "granola",
                        "source_id": note_id,
                        "due_date": due_date,
                        "confidence": item.get("confidence", 0.7),
                        "extracted_text": item.get("description", ""),
                    })
                    items_extracted += 1

                # Store meeting context in the memory store
                if self.memory and self.memory.is_available:
                    summary = extraction.get("summary", f"Meeting: {title}")
                    topics = extraction.get("key_topics", [])

                    await self.memory.upsert_source_memory(
                        external_key=f"granola:{note_id}",
                        scope="org",
                        content=f"{summary}\nTopics: {', '.join(topics)}",
                        memory_type="org_knowledge",
                        metadata={
                            "source": "granola",
                            "note_id": note_id,
                            "title": title,
                            "topics": topics,
                        },
                        write_policy="best_effort",
                    )

                # If follow-up needed, notify organizer
                if extraction.get("follow_up_needed") and extraction.get("follow_up_suggestion"):
                    suggestion = extraction["follow_up_suggestion"]
                    # Try to notify via Slack if we can identify the organizer
                    if creator_name:
                        logger.info(
                            "Follow-up suggested for meeting '%s': %s",
                            title, suggestion,
                        )

                await self.redis.cache_set(cache_key, "done", ttl=86400 * 7)
                notes_processed += 1

            except Exception:
                logger.exception("Failed to process Granola note %s", note_id)

        # Update sync state
        await self.postgres.update_sync_state(
            "system", "granola",
            cursor="",
            items_synced=notes_processed,
        )

        logger.info(
            "Granola sync complete: %d notes processed, %d action items extracted",
            notes_processed, items_extracted,
        )
        return {"notes_processed": notes_processed, "items_extracted": items_extracted}

    @staticmethod
    def _parse_json(text: str) -> dict | None:
        """Extract JSON from Claude's response (may be wrapped in markdown)."""
        text = text.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON object in the text
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass
        return None
