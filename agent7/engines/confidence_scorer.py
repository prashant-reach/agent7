"""Confidence scoring — multi-factor confidence computation for memory accuracy."""

import math


class ConfidenceScorer:
    """Computes confidence scores using confirmation frequency, recency, and contradictions.

    Formula:
    C = base * source_reliability
        * (1 + log(1 + confirmations))
        * (1 / (1 + contradictions * 0.3))
        * exp(-0.01 * days_since_confirmed)
    """

    @staticmethod
    def compute(
        base_confidence: float,
        confirmation_count: int,
        contradiction_count: int,
        days_since_last_confirmation: float,
        source_reliability: float = 0.8,
    ) -> float:
        """Compute composite confidence score, clamped to [0.0, 1.0]."""
        confirmation_boost = 1 + math.log(1 + confirmation_count)
        contradiction_penalty = 1 / (1 + contradiction_count * 0.3)
        recency_factor = math.exp(-0.01 * days_since_last_confirmation)

        score = (
            base_confidence
            * source_reliability
            * confirmation_boost
            * contradiction_penalty
            * recency_factor
        )

        return max(0.0, min(1.0, score))
