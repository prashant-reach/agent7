"""Feedback processor — detects explicit, implicit, and derived feedback signals."""

from __future__ import annotations

import logging

from agent7.models.feedback import FeedbackRecord, FeedbackType
from agent7.utils.embeddings import EmbeddingService
from agent7.utils.simple_completion import simple_completion

logger = logging.getLogger(__name__)

FEEDBACK_CLASSIFICATION_PROMPT = """Analyze this user message for feedback signals about the AI assistant's previous response.

Classify as one of:
- POSITIVE: User expresses satisfaction ("thanks", "perfect", "exactly what I needed")
- NEGATIVE: User expresses dissatisfaction ("no", "wrong", "that's not right", "not what I asked")
- CORRECTION: User corrects a factual error ("actually it's X", "no, the correct answer is Y")
- NONE: No feedback signal detected

If CORRECTION, also extract:
- incorrect_claim: What the assistant said that was wrong
- correct_value: What the user says is correct

Respond as JSON: {"classification": "...", "incorrect_claim": "...", "correct_value": "..."}"""


class FeedbackProcessor:
    """Processes feedback signals from every conversation turn.

    Three levels of feedback detection:
    1. EXPLICIT — keyword/sentiment classification via Haiku
    2. IMPLICIT — rephrasing detection (cosine similarity), topic abandonment
    3. DERIVED — correction extraction for semantic memory updates
    """

    def __init__(self, keys: list[str], fast_model: str, embeddings: EmbeddingService):
        # Ordered OpenRouter keys (config.openrouter_keys) — primary first, then
        # the credit-exhaustion fallback.
        self.keys = keys
        self.fast_model = fast_model
        self.embeddings = embeddings

    async def process_turn(
        self,
        session_id: str,
        user_id: str,
        turn_index: int,
        user_message: str,
        agent_response: str,
        previous_agent_response: str | None = None,
    ) -> list[FeedbackRecord]:
        """Detect all feedback signals from a conversation turn."""
        signals: list[FeedbackRecord] = []

        # 1. Explicit feedback detection
        explicit = await self._detect_explicit_feedback(
            session_id, user_id, turn_index, user_message, agent_response
        )
        if explicit:
            signals.append(explicit)

        # 2. Implicit feedback: rephrasing detection
        if previous_agent_response:
            rephrasing = await self._detect_rephrasing(
                session_id, user_id, turn_index, user_message, previous_agent_response
            )
            if rephrasing:
                signals.append(rephrasing)

        return signals

    async def _detect_explicit_feedback(
        self,
        session_id: str,
        user_id: str,
        turn_index: int,
        user_message: str,
        agent_response: str,
    ) -> FeedbackRecord | None:
        """Use Haiku to classify explicit feedback in user message."""
        try:
            text = await simple_completion(
                keys=self.keys,
                model=self.fast_model,
                max_tokens=200,
                messages=[
                    {
                        "role": "user",
                        "content": f"{FEEDBACK_CLASSIFICATION_PROMPT}\n\nAssistant's response: {agent_response[:500]}\nUser's reply: {user_message}",
                    }
                ],
            )

            import json
            result = json.loads(text)
            classification = result.get("classification", "NONE").upper()

            if classification == "NONE":
                return None

            feedback_type_map = {
                "POSITIVE": FeedbackType.EXPLICIT_POSITIVE,
                "NEGATIVE": FeedbackType.EXPLICIT_NEGATIVE,
                "CORRECTION": FeedbackType.EXPLICIT_CORRECTION,
            }

            sentiment_map = {"POSITIVE": 0.8, "NEGATIVE": -0.7, "CORRECTION": -0.5}

            return FeedbackRecord(
                session_id=session_id,
                user_id=user_id,
                turn_index=turn_index,
                feedback_type=feedback_type_map.get(classification, FeedbackType.EXPLICIT_NEGATIVE),
                raw_signal=user_message[:500],
                interpreted_sentiment=sentiment_map.get(classification, 0.0),
                correction_content=result.get("correct_value"),
            )

        except Exception:
            logger.warning("Explicit feedback detection failed", exc_info=True)
            return None

    async def _detect_rephrasing(
        self,
        session_id: str,
        user_id: str,
        turn_index: int,
        user_message: str,
        previous_response: str,
    ) -> FeedbackRecord | None:
        """Detect if the user is rephrasing their previous request (implicit rejection)."""
        try:
            embeddings = await self.embeddings.embed_batch(
                [user_message, previous_response], task_type="SEMANTIC_SIMILARITY",
            )
            similarity = self._cosine_similarity(embeddings[0], embeddings[1])

            if similarity > 0.7:
                return FeedbackRecord(
                    session_id=session_id,
                    user_id=user_id,
                    turn_index=turn_index,
                    feedback_type=FeedbackType.IMPLICIT_REJECTION,
                    raw_signal=f"Rephrasing detected (similarity={similarity:.2f}): {user_message[:200]}",
                    interpreted_sentiment=-0.5,
                )
        except Exception:
            logger.warning("Rephrasing detection failed", exc_info=True)

        return None

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
