"""Importance scoring — 6-factor model for scoring memory importance."""

from agent7.models.episodic import EmotionalValence

EMOTIONAL_SCORES = {
    EmotionalValence.VERY_NEGATIVE: 0.9,
    EmotionalValence.NEGATIVE: 0.6,
    EmotionalValence.NEUTRAL: 0.2,
    EmotionalValence.POSITIVE: 0.5,
    EmotionalValence.VERY_POSITIVE: 0.85,
}

WEIGHTS = {
    "emotional_intensity": 0.15,
    "entity_significance": 0.20,
    "novelty": 0.15,
    "actionability": 0.15,
    "reference_frequency": 0.20,
    "user_signal": 0.15,
}


class ImportanceScorer:
    """Scores memory importance using 6 factors.

    Factors: emotional intensity, entity significance, novelty,
    actionability, reference frequency, user signal.
    """

    @staticmethod
    def score(
        emotional_valence: EmotionalValence = EmotionalValence.NEUTRAL,
        has_outcome: bool = False,
        novelty_score: float = 0.5,
        entity_significance: float = 0.3,
        reference_count: int = 0,
        user_importance_signal: float = 0.0,
    ) -> float:
        """Compute importance score as weighted sum of 6 factors."""
        import math

        factors = {
            "emotional_intensity": EMOTIONAL_SCORES.get(emotional_valence, 0.2),
            "entity_significance": entity_significance,
            "novelty": novelty_score,
            "actionability": 1.0 if has_outcome else 0.3,
            "reference_frequency": min(1.0, 0.1 * math.log(1 + reference_count)),
            "user_signal": user_importance_signal,
        }

        score = sum(WEIGHTS[k] * v for k, v in factors.items())
        return max(0.0, min(1.0, score))
