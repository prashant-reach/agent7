"""Knowledge extraction — extracts structured knowledge from conversation sessions."""

from __future__ import annotations

import json
import logging

from agent7.models.episodic import EmotionalValence, EpisodicMemory
from agent7.models.semantic import SemanticFact
from agent7.stores.postgres_store import PostgresStore
from agent7.utils.embeddings import EmbeddingService
from agent7.utils.simple_completion import simple_completion

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """You are a knowledge extraction engine for an AI agent called Agent 7.
Given a conversation transcript, extract structured knowledge.

Return a JSON object with these keys:

1. "episodes": Array of notable events/interactions worth remembering.
   Format: [{"summary": "...", "topics": [...], "emotional_valence": "neutral|positive|negative", "importance": 0.0-1.0}]

2. "facts": Factual assertions confirmed during the conversation.
   Format: [{"subject": "...", "predicate": "...", "object": "...", "category": "person_preference|org_fact|technical_fact|process_rule", "confidence": 0.0-1.0}]

3. "corrections": Places where the user corrected the agent.
   Format: [{"incorrect_claim": "...", "correct_value": "...", "subject": "..."}]

4. "preferences": User preferences revealed.
   Format: [{"preference_type": "...", "value": "...", "strength": "strong|moderate|weak"}]

5. "unknowns": Things the agent could not answer or was unsure about.
   Format: [{"domain": "...", "description": "...", "severity": "high|medium|low"}]

6. "action_items": Commitments or tasks someone agreed to do.
   Format: [{"assignee": "person name or user_id", "description": "what they committed to do", "due_date": "ISO date string or null", "confidence": 0.0-1.0, "source_text": "the exact sentence from the conversation"}]
   Look for: "I'll do X", "Can you do X?" with agreement, "[Person] needs to do X by [date]", deadlines like "by Friday", "end of week".
   Only extract clear commitments, not vague intentions.

Be conservative — only extract clearly stated or strongly implied information."""


class KnowledgeExtractor:
    """Extracts structured knowledge from conversation sessions.

    Called at session end to distill conversations into episodic memories,
    semantic facts, preferences, and knowledge gaps.

    Supports two backends:
    - Legacy: Qdrant (vectors) + Neo4j (graph) + PostgreSQL (metadata)
    - Memory store: Qdrant memory store + PostgreSQL (metadata)
    """

    def __init__(
        self,
        keys: list[str],
        model: str,
        embeddings: EmbeddingService,
        postgres: PostgresStore,
        qdrant=None,
        neo4j=None,
        memory_store=None,
    ):
        # Ordered OpenRouter keys (config.openrouter_keys) — primary first, then
        # the credit-exhaustion fallback.
        self.keys = keys
        self.model = model
        self.embeddings = embeddings
        self.postgres = postgres
        self.qdrant = qdrant
        self.neo4j = neo4j
        self.memory = memory_store

    async def extract_from_session(
        self, session_id: str, user_id: str, turns: list[dict]
    ) -> dict:
        """Main extraction entry point. Called at session end."""
        if not turns:
            return {}

        transcript = self._format_transcript(turns)

        try:
            text = await simple_completion(
                keys=self.keys,
                model=self.model,
                max_tokens=4096,
                messages=[
                    {
                        "role": "user",
                        "content": f"{EXTRACTION_PROMPT}\n\nConversation transcript:\n\n{transcript}",
                    }
                ],
            )

            parsed = json.loads(text)

            # Process each category
            await self._process_episodes(parsed.get("episodes", []), session_id, user_id)
            await self._process_facts(parsed.get("facts", []), session_id, user_id)
            await self._process_unknowns(parsed.get("unknowns", []), session_id, user_id)

            return parsed

        except Exception:
            logger.exception("Knowledge extraction failed for session %s", session_id)
            return {}

    @property
    def _use_memory(self) -> bool:
        return self.memory is not None and self.memory.is_available

    async def _process_episodes(
        self, episodes: list[dict], session_id: str, user_id: str
    ) -> None:
        """Store extracted episodes."""
        for ep_data in episodes[:5]:  # Max 5 episodes per session
            episode = EpisodicMemory(
                session_id=session_id,
                user_id=user_id,
                summary=ep_data["summary"],
                topics=ep_data.get("topics", []),
                emotional_valence=EmotionalValence(ep_data.get("emotional_valence", "neutral")),
                importance_score=ep_data.get("importance", 0.5),
            )

            if self._use_memory:
                await self.memory.add_session_memory(
                    user_id=user_id,
                    session_id=session_id,
                    content=episode.summary,
                    memory_type="episodic_memory",
                    expiration_days=14,
                    metadata={
                        "episode_id": episode.episode_id,
                        "session_id": session_id,
                        "topics": episode.topics,
                        "importance_score": episode.importance_score,
                        "emotional_valence": episode.emotional_valence.value,
                    },
                    includes="Focus on notable events, decisions, and outcomes",
                )
            elif self.qdrant:
                # Legacy: embed + store in Qdrant
                embedding = await self.embeddings.embed(episode.summary)
                await self.qdrant.upsert(
                    collection="episodic",
                    point_id=episode.episode_id,
                    vector=embedding,
                    payload={
                        "episode_id": episode.episode_id,
                        "summary": episode.summary,
                        "user_id": user_id,
                        "topics": episode.topics,
                        "importance_score": episode.importance_score,
                        "timestamp": episode.timestamp.isoformat(),
                    },
                )
                episode.embedding_id = episode.episode_id

            # Always store metadata in PostgreSQL (powers temporal strategy)
            await self.postgres.save_episode(episode)

    async def _process_facts(
        self, facts: list[dict], session_id: str, user_id: str = "default"
    ) -> None:
        """Store extracted facts."""
        for fact_data in facts:
            if self._use_memory:
                await self.memory.add_fact(
                    subject=fact_data["subject"],
                    predicate=fact_data["predicate"],
                    obj=fact_data["object"],
                    user_id=user_id,
                    confidence=fact_data.get("confidence", 0.5),
                    category=fact_data.get("category", "general"),
                )
            elif self.neo4j:
                # Legacy: check for existing, then store in Neo4j + Qdrant
                existing = await self.neo4j.search_facts(
                    subject=fact_data.get("subject"), predicate=fact_data.get("predicate")
                )

                if existing:
                    await self.neo4j.reinforce_fact(existing[0].get("fact_id", ""))
                else:
                    fact = SemanticFact(
                        subject=fact_data["subject"],
                        predicate=fact_data["predicate"],
                        object=fact_data["object"],
                        category=fact_data.get("category", "general"),
                        confidence=fact_data.get("confidence", 0.5),
                        source_episode_ids=[session_id],
                    )

                    await self.neo4j.upsert_fact(fact)

                    if self.qdrant:
                        fact_text = f"{fact.subject} {fact.predicate} {fact.object}"
                        embedding = await self.embeddings.embed(fact_text)
                        await self.qdrant.upsert(
                            collection="semantic",
                            point_id=fact.fact_id,
                            vector=embedding,
                            payload={
                                "fact_id": fact.fact_id,
                                "subject": fact.subject,
                                "predicate": fact.predicate,
                                "object": fact.object,
                                "category": fact.category,
                                "confidence": fact.confidence,
                            },
                        )

    async def _process_unknowns(
        self, unknowns: list[dict], session_id: str, user_id: str
    ) -> None:
        """Store knowledge gaps."""
        from agent7.models.meta import MetaMemoryEntry, MetaMemoryType

        for unknown in unknowns:
            if self._use_memory:
                await self.memory.add_user_memory(
                    user_id=user_id,
                    content=f"[Knowledge gap] {unknown['description']}",
                    memory_type="knowledge_gaps",
                    expiration_days=30,
                    metadata={
                        "domain": unknown.get("domain", "general"),
                        "severity": unknown.get("severity", "medium"),
                        "gap_type": "missing",
                        "session_id": session_id,
                    },
                )
            elif self.neo4j:
                entry = MetaMemoryEntry(
                    meta_type=MetaMemoryType.KNOWLEDGE_GAP,
                    domain=unknown.get("domain", "general"),
                    description=unknown["description"],
                    related_episode_ids=[session_id],
                    severity={"high": 0.9, "medium": 0.5, "low": 0.2}.get(
                        unknown.get("severity", "medium"), 0.5
                    ),
                )
                await self.neo4j.upsert_knowledge_gap(entry)

    @staticmethod
    def _format_transcript(turns: list[dict]) -> str:
        """Format conversation turns into a readable transcript."""
        lines = []
        for turn in turns:
            if "user" in turn:
                lines.append(f"User: {turn['user']}")
            if "assistant" in turn:
                lines.append(f"Agent 7: {turn['assistant']}")
        return "\n\n".join(lines)
