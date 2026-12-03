"""Google Meet transcript sync — proactive ingestion of meeting transcripts from Drive.

Runs every 30 minutes. For each user with an active Google connection, searches
their Drive for recent meeting transcript documents (auto-created by Google Meet
with Gemini), extracts action items, decisions, and follow-ups via Claude, and
stores them in PostgreSQL + the memory store.
"""

import json
import logging
import uuid
from datetime import datetime, timedelta

from agent7.engine.agent import Agent7Engine
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore
from agent7.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

TRANSCRIPT_EXTRACTION_PROMPT = """You are extracting structured data from a Google Meet meeting transcript.

Analyze the transcript and return a JSON object with:

1. "action_items": Commitments or tasks assigned during the meeting.
   Format: [{"assignee": "person name", "description": "what they need to do", "due_date": "ISO date or null", "confidence": 0.0-1.0}]

2. "decisions": Key decisions made during the meeting.
   Format: [{"decision": "what was decided", "context": "brief context", "participants": ["names"]}]

3. "follow_up_needed": true/false — whether unresolved items need a follow-up meeting.

4. "follow_up_suggestion": If follow_up_needed is true, suggest when and why.

5. "key_topics": ["topic1", "topic2", ...] — main topics discussed.

6. "summary": A 2-3 sentence summary of the meeting.

7. "participants": ["name1", "name2", ...] — people who spoke in the meeting.

Only extract clear, explicitly stated items. Be conservative with action items — they must be real commitments, not vague intentions.

Return valid JSON only."""


class MeetTranscriptSyncJob:
    """Syncs Google Meet transcripts from Drive and extracts structured knowledge."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        tool_registry: ToolRegistry,
        agent_engine: Agent7Engine,
        memory_store=None,
    ):
        self.postgres = postgres
        self.redis = redis
        self.tools = tool_registry
        self.agent = agent_engine
        self.memory = memory_store

    async def run(self) -> dict:
        """Fetch new Google Meet transcripts and extract knowledge."""
        transcripts_processed = 0
        items_extracted = 0
        users_processed = 0

        connected_users = await self._get_drive_users()
        if not connected_users:
            return {"users_processed": 0, "note": "no Google connections found"}

        for user_id in connected_users:
            try:
                result = await self._sync_user_transcripts(user_id)
                transcripts_processed += result["transcripts"]
                items_extracted += result["items"]
                users_processed += 1
            except Exception:
                logger.exception("Meet transcript sync failed for user %s", user_id)

        logger.info(
            "Meet transcript sync complete: %d users, %d transcripts, %d action items",
            users_processed, transcripts_processed, items_extracted,
        )
        return {
            "users_processed": users_processed,
            "transcripts_processed": transcripts_processed,
            "items_extracted": items_extracted,
        }

    async def _get_drive_users(self) -> list[str]:
        """Get user IDs from the org roster (domain-wide delegation reaches all)."""
        try:
            identities = await self.tools.postgres.get_all_user_identities()
            return [i["slack_id"] for i in identities if i.get("slack_id")]
        except Exception:
            logger.debug("Could not fetch org roster from Postgres")
        return []

    async def _sync_user_transcripts(self, user_id: str) -> dict:
        """Sync one user's meeting transcripts from Drive."""
        transcripts = 0
        items = 0

        # Get last sync time for this user
        sync_state = await self.postgres.get_sync_state(user_id, "meet_transcript")
        if sync_state and sync_state.get("last_sync_at"):
            since = sync_state["last_sync_at"].isoformat() + "Z"
        else:
            # First run: look back 7 days
            since = (datetime.utcnow() - timedelta(days=7)).isoformat() + "Z"

        # Search Drive for meeting transcript documents
        # Google Meet names transcripts like "[Meeting] - Transcript" or
        # "Meeting transcript - [name] - [date]"
        search_query = (
            f"name contains 'Transcript' and "
            f"mimeType = 'application/vnd.google-apps.document' and "
            f"modifiedTime > '{since}'"
        )

        try:
            files_result = await self.tools.execute_tool(
                "drive_list_files",
                {"query": search_query, "max_results": 20},
                entity_id=user_id,
            )
        except Exception:
            logger.debug("Drive list_files failed for %s", user_id)
            return {"transcripts": 0, "items": 0}

        files = self._extract_files(files_result)
        if not files:
            await self.postgres.update_sync_state(user_id, "meet_transcript", items_synced=0)
            return {"transcripts": 0, "items": 0}

        for file_info in files:
            file_id = file_info.get("id", "")
            file_name = file_info.get("name", "")
            if not file_id:
                continue

            # Skip already-processed files
            cache_key = f"meet_transcript:processed:{file_id}"
            if await self.redis.cache_get(cache_key):
                continue

            try:
                # Download transcript content
                content_result = await self.tools.execute_tool(
                    "drive_download_file",
                    {"file_id": file_id},
                    entity_id=user_id,
                )

                content = str(content_result).strip()
                if not content or len(content) < 100:
                    await self.redis.cache_set(cache_key, "too_short", ttl=86400)
                    continue

                # Use Claude to extract structured data
                transcript_text = f"Meeting: {file_name}\n\n{content}"

                extraction_text = (await self.agent.run_agentic_loop(
                    system_prompt=TRANSCRIPT_EXTRACTION_PROMPT,
                    messages=[{"role": "user", "content": transcript_text[:15000]}],
                    tool_schemas=[],
                    max_iterations=1,
                    user_id="system",
                )).text

                extraction = self._parse_json(extraction_text)
                if not extraction:
                    logger.debug("Could not parse extraction for transcript %s", file_id)
                    await self.redis.cache_set(cache_key, "parse_fail", ttl=86400)
                    continue

                # Save action items to PostgreSQL
                for item in extraction.get("action_items", []):
                    description = (item.get("description") or "").strip()
                    if len(description) < 10:
                        logger.info("Meet transcript sync: skipping item with short/empty description: %r", description[:50])
                        continue

                    assignee = (item.get("assignee") or "unknown").strip() or "unknown"

                    due_date = None
                    if item.get("due_date"):
                        try:
                            due_date = datetime.fromisoformat(item["due_date"])
                        except (ValueError, TypeError):
                            pass

                    logger.info(
                        "Meet transcript sync: saving action item — assignee=%s, desc=%s",
                        assignee, description[:80],
                    )

                    await self.postgres.save_action_item({
                        "item_id": str(uuid.uuid4()),
                        "user_id": assignee,
                        "assigned_by": "meeting",
                        "description": description,
                        "source_type": "meet_transcript",
                        "source_id": file_id,
                        "due_date": due_date,
                        "confidence": item.get("confidence", 0.7),
                        "extracted_text": item.get("description", ""),
                    })
                    items += 1

                # Store meeting context in the memory store
                if self.memory and self.memory.is_available:
                    summary = extraction.get("summary", f"Meeting: {file_name}")
                    topics = extraction.get("key_topics", [])
                    participants = extraction.get("participants", [])
                    decisions = extraction.get("decisions", [])

                    memory_content = f"{summary}\nTopics: {', '.join(topics)}"
                    if participants:
                        memory_content += f"\nParticipants: {', '.join(participants)}"
                    if decisions:
                        decision_strs = [d.get("decision", "") for d in decisions if d.get("decision")]
                        if decision_strs:
                            memory_content += f"\nDecisions: {'; '.join(decision_strs)}"

                    await self.memory.upsert_source_memory(
                        external_key=f"meet_transcript:{file_id}",
                        scope="org",
                        content=memory_content,
                        memory_type="org_knowledge",
                        metadata={
                            "source": "meet_transcript",
                            "file_id": file_id,
                            "title": file_name,
                            "topics": topics,
                            "participants": participants,
                        },
                        write_policy="best_effort",
                    )

                await self.redis.cache_set(cache_key, "done", ttl=86400 * 7)
                transcripts += 1

            except Exception:
                logger.exception("Failed to process transcript %s for user %s", file_id, user_id)

        # Update sync state
        await self.postgres.update_sync_state(
            user_id, "meet_transcript",
            cursor="",
            items_synced=transcripts,
        )

        return {"transcripts": transcripts, "items": items}

    @staticmethod
    def _extract_files(files_result) -> list[dict]:
        """Normalize file listing result into a list of dicts."""
        if isinstance(files_result, list):
            return [f for f in files_result if isinstance(f, dict)]
        if isinstance(files_result, dict):
            return files_result.get("files", files_result.get("items", files_result.get("data", [])))
        # String result — try to parse as JSON
        if isinstance(files_result, str):
            try:
                parsed = json.loads(files_result)
                if isinstance(parsed, list):
                    return parsed
                if isinstance(parsed, dict):
                    return parsed.get("files", parsed.get("items", []))
            except json.JSONDecodeError:
                pass
        return []

    @staticmethod
    def _parse_json(text: str) -> dict | None:
        """Extract JSON from Claude's response (may be wrapped in markdown)."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [line for line in lines if not line.strip().startswith("```")]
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
