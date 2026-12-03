"""Unit tests for pure-logic engines — no database mocking needed."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from agent7.engines.confidence_scorer import ConfidenceScorer
from agent7.engines.decay_engine import (
    DECAY_RATES,
    DORMANT_THRESHOLD,
    FADING_THRESHOLD,
    GC_THRESHOLD,
    MemoryDecayEngine,
)
from agent7.engines.importance_scorer import ImportanceScorer
from agent7.models.episodic import EmotionalValence

# ===========================================================================
# ConfidenceScorer
# ===========================================================================

class TestConfidenceScorer:
    """Tests for the multi-factor confidence computation."""

    def test_base_confidence_only(self):
        """With zero confirmations, zero contradictions, zero age → score near base * reliability."""
        score = ConfidenceScorer.compute(
            base_confidence=1.0,
            confirmation_count=0,
            contradiction_count=0,
            days_since_last_confirmation=0.0,
            source_reliability=1.0,
        )
        # log(1+0)=0, so confirmation_boost=1; exp(0)=1; denominator=1
        # 1.0 * 1.0 * 1 * 1 * 1 = 1.0
        assert score == pytest.approx(1.0)

    def test_confirmations_increase_score(self):
        """More confirmations should increase confidence."""
        # Use low base so scores don't all clamp to 1.0
        score_0 = ConfidenceScorer.compute(0.2, 0, 0, 0.0)
        score_5 = ConfidenceScorer.compute(0.2, 5, 0, 0.0)
        score_20 = ConfidenceScorer.compute(0.2, 20, 0, 0.0)
        assert score_5 > score_0
        assert score_20 > score_5

    def test_contradictions_decrease_score(self):
        """More contradictions should decrease confidence."""
        score_0 = ConfidenceScorer.compute(0.5, 3, 0, 0.0)
        score_2 = ConfidenceScorer.compute(0.5, 3, 2, 0.0)
        score_10 = ConfidenceScorer.compute(0.5, 3, 10, 0.0)
        assert score_2 < score_0
        assert score_10 < score_2

    def test_recency_decay(self):
        """Older confirmations should yield lower confidence."""
        recent = ConfidenceScorer.compute(0.5, 3, 0, 0.0)
        week_old = ConfidenceScorer.compute(0.5, 3, 0, 7.0)
        month_old = ConfidenceScorer.compute(0.5, 3, 0, 30.0)
        assert week_old < recent
        assert month_old < week_old

    def test_clamped_to_0_1(self):
        """Score should never exceed 1.0 or go below 0.0."""
        high = ConfidenceScorer.compute(1.0, 100, 0, 0.0, 1.0)
        low = ConfidenceScorer.compute(0.01, 0, 50, 365.0, 0.1)
        assert 0.0 <= high <= 1.0
        assert 0.0 <= low <= 1.0

    def test_source_reliability_scaling(self):
        """Higher source reliability should yield higher score."""
        low_rel = ConfidenceScorer.compute(0.5, 2, 0, 0.0, source_reliability=0.3)
        high_rel = ConfidenceScorer.compute(0.5, 2, 0, 0.0, source_reliability=1.0)
        assert high_rel > low_rel

    def test_specific_calculation(self):
        """Verify a specific calculation matches the formula manually."""
        # base=0.6, confirmations=3, contradictions=1, days=10, reliability=0.8
        base = 0.6
        rel = 0.8
        confirm_boost = 1 + math.log(1 + 3)  # 1 + ln(4) ≈ 2.386
        contra_penalty = 1 / (1 + 1 * 0.3)  # 1/1.3 ≈ 0.769
        recency = math.exp(-0.01 * 10)  # e^-0.1 ≈ 0.905
        expected = base * rel * confirm_boost * contra_penalty * recency
        expected = max(0.0, min(1.0, expected))

        actual = ConfidenceScorer.compute(0.6, 3, 1, 10.0, 0.8)
        assert actual == pytest.approx(expected, rel=1e-6)


# ===========================================================================
# MemoryDecayEngine
# ===========================================================================

class TestMemoryDecayEngine:
    """Tests for Ebbinghaus-inspired memory decay."""

    def test_new_memory_high_retention(self):
        """A just-created, important memory should have high retention."""
        now = datetime.utcnow()
        retention = MemoryDecayEngine.compute_retention(
            memory_type="episodic",
            importance_score=0.9,
            created_at=now,
            last_accessed=now,
            access_count=1,
        )
        assert retention > 0.8

    def test_old_episodic_memory_decays(self):
        """Episodic memories should decay significantly after 60 days."""
        old = datetime.utcnow() - timedelta(days=60)
        retention = MemoryDecayEngine.compute_retention(
            memory_type="episodic",
            importance_score=0.5,
            created_at=old,
            last_accessed=None,
            access_count=0,
        )
        # exp(-0.05 * 60) ≈ 0.05, so 0.5 * 0.05 ≈ 0.025
        assert retention < 0.1  # Very low

    def test_semantic_decays_slowly(self):
        """Semantic memories should retain much longer than episodic."""
        old = datetime.utcnow() - timedelta(days=60)
        episodic = MemoryDecayEngine.compute_retention(
            memory_type="episodic",
            importance_score=0.5,
            created_at=old,
            last_accessed=None,
            access_count=0,
        )
        semantic = MemoryDecayEngine.compute_retention(
            memory_type="semantic",
            importance_score=0.5,
            created_at=old,
            last_accessed=None,
            access_count=0,
        )
        assert semantic > episodic  # Semantic decays 10x slower

    def test_access_count_boosts_retention(self):
        """More accesses should increase retention."""
        old = datetime.utcnow() - timedelta(days=30)
        low_access = MemoryDecayEngine.compute_retention(
            "episodic", 0.5, old, None, access_count=0,
        )
        high_access = MemoryDecayEngine.compute_retention(
            "episodic", 0.5, old, None, access_count=50,
        )
        assert high_access > low_access

    def test_confirmation_slows_decay(self):
        """Confirmed memories should decay slower."""
        old = datetime.utcnow() - timedelta(days=30)
        unconfirmed = MemoryDecayEngine.compute_retention(
            "episodic", 0.5, old, None, 0, confirmation_count=0,
        )
        confirmed = MemoryDecayEngine.compute_retention(
            "episodic", 0.5, old, None, 0, confirmation_count=10,
        )
        assert confirmed > unconfirmed

    def test_recent_access_boosts_retention(self):
        """Recently accessed memory should retain better than never accessed."""
        old = datetime.utcnow() - timedelta(days=30)
        no_access = MemoryDecayEngine.compute_retention(
            "episodic", 0.5, old, last_accessed=None, access_count=1,
        )
        recent = MemoryDecayEngine.compute_retention(
            "episodic", 0.5, old,
            last_accessed=datetime.utcnow() - timedelta(hours=1),
            access_count=1,
        )
        assert recent > no_access

    def test_retention_clamped(self):
        """Retention should stay within [0, 1]."""
        now = datetime.utcnow()
        # Very high importance + fresh + many accesses
        high = MemoryDecayEngine.compute_retention(
            "semantic", 1.0, now, now, 1000, 100,
        )
        # Very old, never accessed
        ancient = datetime.utcnow() - timedelta(days=3650)  # 10 years
        low = MemoryDecayEngine.compute_retention(
            "episodic", 0.01, ancient, None, 0,
        )
        assert 0.0 <= high <= 1.0
        assert 0.0 <= low <= 1.0

    def test_custom_decay_rate(self):
        """Custom decay rate should override the type default."""
        old = datetime.utcnow() - timedelta(days=30)
        fast_decay = MemoryDecayEngine.compute_retention(
            "semantic", 0.5, old, None, 0, custom_decay_rate=0.1,
        )
        normal = MemoryDecayEngine.compute_retention(
            "semantic", 0.5, old, None, 0,
        )
        assert fast_decay < normal

    def test_decay_rates_defined(self):
        """All expected memory types should have decay rates."""
        assert "episodic" in DECAY_RATES
        assert "semantic" in DECAY_RATES
        assert "procedural" in DECAY_RATES
        assert "predictive" in DECAY_RATES
        # Semantic should be the slowest
        assert DECAY_RATES["semantic"] < DECAY_RATES["episodic"]

    def test_timezone_aware_timestamps_do_not_crash(self):
        """Prod regression (2026-07-08): Qdrant payloads store AWARE UTC ISO
        timestamps while compute_retention used naive utcnow() — the nightly
        decay_sweep crashed with 'can't subtract offset-naive and
        offset-aware datetimes' on every run. Both flavors must work, and
        mixed naive/aware inputs must agree."""

        aware = datetime.now(UTC) - timedelta(days=30)
        naive = aware.replace(tzinfo=None)

        r_aware = MemoryDecayEngine.compute_retention(
            "episodic", 0.5, aware, aware, 2,
        )
        r_naive = MemoryDecayEngine.compute_retention(
            "episodic", 0.5, naive, naive, 2,
        )
        r_mixed = MemoryDecayEngine.compute_retention(
            "episodic", 0.5, aware, naive, 2,
        )
        assert r_aware == pytest.approx(r_naive, abs=1e-6)
        assert r_aware == pytest.approx(r_mixed, abs=1e-6)


class TestMemoryStates:
    """Tests for memory lifecycle state classification."""

    def test_active_state(self):
        assert MemoryDecayEngine.get_memory_state(0.9) == "active"
        assert MemoryDecayEngine.get_memory_state(0.7) == "active"

    def test_dormant_state(self):
        assert MemoryDecayEngine.get_memory_state(0.5) == "dormant"
        assert MemoryDecayEngine.get_memory_state(0.3) == "dormant"

    def test_fading_state(self):
        assert MemoryDecayEngine.get_memory_state(0.2) == "fading"
        assert MemoryDecayEngine.get_memory_state(0.1) == "fading"

    def test_gc_candidate(self):
        assert MemoryDecayEngine.get_memory_state(0.05) == "gc_candidate"
        assert MemoryDecayEngine.get_memory_state(0.0) == "gc_candidate"

    def test_boundary_values(self):
        """Test exact boundary thresholds."""
        assert MemoryDecayEngine.get_memory_state(DORMANT_THRESHOLD) == "active"
        assert MemoryDecayEngine.get_memory_state(DORMANT_THRESHOLD - 0.001) == "dormant"
        assert MemoryDecayEngine.get_memory_state(FADING_THRESHOLD) == "dormant"
        assert MemoryDecayEngine.get_memory_state(FADING_THRESHOLD - 0.001) == "fading"
        assert MemoryDecayEngine.get_memory_state(GC_THRESHOLD) == "fading"
        assert MemoryDecayEngine.get_memory_state(GC_THRESHOLD - 0.001) == "gc_candidate"


# ===========================================================================
# ImportanceScorer
# ===========================================================================

class TestImportanceScorer:
    """Tests for the 6-factor importance scoring model."""

    def test_neutral_defaults(self):
        """With all defaults, should get a middling score."""
        score = ImportanceScorer.score()
        assert 0.1 < score < 0.5

    def test_very_negative_emotion_high_importance(self):
        """Highly negative emotions (frustration) should boost importance."""
        neutral = ImportanceScorer.score(emotional_valence=EmotionalValence.NEUTRAL)
        very_neg = ImportanceScorer.score(emotional_valence=EmotionalValence.VERY_NEGATIVE)
        assert very_neg > neutral

    def test_very_positive_emotion_high_importance(self):
        """Very positive emotions should also boost importance."""
        neutral = ImportanceScorer.score(emotional_valence=EmotionalValence.NEUTRAL)
        very_pos = ImportanceScorer.score(emotional_valence=EmotionalValence.VERY_POSITIVE)
        assert very_pos > neutral

    def test_actionable_outcome(self):
        """Having a concrete outcome should increase importance."""
        no_outcome = ImportanceScorer.score(has_outcome=False)
        with_outcome = ImportanceScorer.score(has_outcome=True)
        assert with_outcome > no_outcome

    def test_high_novelty(self):
        """Novel information should score higher."""
        low_novelty = ImportanceScorer.score(novelty_score=0.1)
        high_novelty = ImportanceScorer.score(novelty_score=0.9)
        assert high_novelty > low_novelty

    def test_entity_significance(self):
        """Higher entity significance should boost score."""
        low = ImportanceScorer.score(entity_significance=0.1)
        high = ImportanceScorer.score(entity_significance=0.9)
        assert high > low

    def test_reference_frequency(self):
        """More references should increase importance (with diminishing returns)."""
        zero = ImportanceScorer.score(reference_count=0)
        some = ImportanceScorer.score(reference_count=5)
        many = ImportanceScorer.score(reference_count=50)
        assert some > zero
        assert many > some
        # Diminishing returns: gap between 50 and 5 < gap between 5 and 0
        # Actually, let's check this precisely: 0.1 * log(1 + n)
        # gap_1 = 0.1 * log(6) - 0 = 0.179
        # gap_2 = 0.1 * log(51) - 0.1 * log(6) = 0.393 - 0.179 = 0.214
        # Hmm, may not hold for these specific values. Just check ordering.

    def test_user_importance_signal(self):
        """Explicit user signal should increase importance."""
        no_signal = ImportanceScorer.score(user_importance_signal=0.0)
        strong_signal = ImportanceScorer.score(user_importance_signal=1.0)
        assert strong_signal > no_signal

    def test_all_factors_max(self):
        """All factors at maximum should approach 1.0."""
        score = ImportanceScorer.score(
            emotional_valence=EmotionalValence.VERY_NEGATIVE,
            has_outcome=True,
            novelty_score=1.0,
            entity_significance=1.0,
            reference_count=1000,
            user_importance_signal=1.0,
        )
        assert score > 0.8

    def test_all_factors_min(self):
        """All factors minimized should give a low score."""
        score = ImportanceScorer.score(
            emotional_valence=EmotionalValence.NEUTRAL,
            has_outcome=False,
            novelty_score=0.0,
            entity_significance=0.0,
            reference_count=0,
            user_importance_signal=0.0,
        )
        assert score < 0.15

    def test_score_clamped(self):
        """Score should never exceed 1.0 or go below 0.0."""
        high = ImportanceScorer.score(
            emotional_valence=EmotionalValence.VERY_NEGATIVE,
            has_outcome=True,
            novelty_score=1.0,
            entity_significance=1.0,
            reference_count=10000,
            user_importance_signal=1.0,
        )
        low = ImportanceScorer.score(
            emotional_valence=EmotionalValence.NEUTRAL,
            has_outcome=False,
            novelty_score=0.0,
            entity_significance=0.0,
            reference_count=0,
            user_importance_signal=0.0,
        )
        assert 0.0 <= high <= 1.0
        assert 0.0 <= low <= 1.0
