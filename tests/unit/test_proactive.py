"""Unit tests for ProactiveEngine — specifically the pure _is_triggered logic."""

from __future__ import annotations

from datetime import datetime

import pytest

from agent7.engines.proactive_engine import ProactiveEngine


class TestIsTriggerred:
    """Tests for the temporal trigger evaluation logic (pure function)."""

    def test_empty_trigger_always_matches(self):
        """No constraints → always triggered."""
        now = datetime(2024, 1, 15, 10, 30)  # Monday
        assert ProactiveEngine._is_triggered({}, now) is True

    def test_correct_day_of_week(self):
        monday = datetime(2024, 1, 15, 10, 0)  # Monday = 0
        assert ProactiveEngine._is_triggered({"day_of_week": 0}, monday) is True

    def test_wrong_day_of_week(self):
        monday = datetime(2024, 1, 15, 10, 0)  # Monday = 0
        assert ProactiveEngine._is_triggered({"day_of_week": 4}, monday) is False  # Friday

    def test_within_hour_range(self):
        morning = datetime(2024, 1, 15, 9, 30)
        assert ProactiveEngine._is_triggered(
            {"hour_range": [8, 10]}, morning
        ) is True

    def test_outside_hour_range(self):
        evening = datetime(2024, 1, 15, 18, 0)
        assert ProactiveEngine._is_triggered(
            {"hour_range": [8, 10]}, evening
        ) is False

    def test_day_and_hour_both_match(self):
        """Both day and hour constraints must match."""
        monday_9am = datetime(2024, 1, 15, 9, 0)  # Monday = 0
        assert ProactiveEngine._is_triggered(
            {"day_of_week": 0, "hour_range": [8, 10]},
            monday_9am,
        ) is True

    def test_day_matches_hour_doesnt(self):
        monday_5pm = datetime(2024, 1, 15, 17, 0)
        assert ProactiveEngine._is_triggered(
            {"day_of_week": 0, "hour_range": [8, 10]},
            monday_5pm,
        ) is False

    def test_hour_matches_day_doesnt(self):
        tuesday_9am = datetime(2024, 1, 16, 9, 0)  # Tuesday = 1
        assert ProactiveEngine._is_triggered(
            {"day_of_week": 0, "hour_range": [8, 10]},
            tuesday_9am,
        ) is False

    def test_hour_range_single_hour(self):
        """Trigger at exactly one hour."""
        noon = datetime(2024, 1, 15, 12, 0)
        assert ProactiveEngine._is_triggered(
            {"hour_range": [12, 12]}, noon
        ) is True
        assert ProactiveEngine._is_triggered(
            {"hour_range": [12, 12]}, datetime(2024, 1, 15, 13, 0)
        ) is False

    def test_all_weekdays(self):
        """Verify each weekday number maps correctly."""
        # 2024-01-15 is Monday (0), 16 Tue (1), ... 21 Sun (6)
        for day_offset in range(7):
            dt = datetime(2024, 1, 15 + day_offset, 12, 0)
            assert ProactiveEngine._is_triggered(
                {"day_of_week": day_offset}, dt
            ) is True
            # Wrong day should fail
            assert ProactiveEngine._is_triggered(
                {"day_of_week": (day_offset + 1) % 7}, dt
            ) is False


class TestConfidenceNormalization:
    def test_string_severity_maps_to_numeric_confidence(self):
        assert ProactiveEngine._normalize_confidence("high") == pytest.approx(0.85)
        assert ProactiveEngine._normalize_confidence("medium") == pytest.approx(0.55)
        assert ProactiveEngine._normalize_confidence("low") == pytest.approx(0.3)

    def test_numeric_confidence_passes_through(self):
        assert ProactiveEngine._normalize_confidence(0.42) == pytest.approx(0.42)
