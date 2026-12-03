"""Regression tests for ProactiveEngine's entity-context loop: parallelization
and the PERSON-only, capped-at-5 filter.

Real incident (2026-07-02): production logs traced ~15 entities in one
message to ~46 sequential mem0 calls (~23s) because generate_pre_context and
generate_suggestions each awaited _get_entity_proactive_context one entity
at a time, with no type filter or cap. Fixing that to asyncio.gather alone
made things WORSE in production — a burst of 15-20 entities of ANY type
(people, emails, JIRA tickets, dates) fanned out into ~45-60 concurrent mem0
calls (each entity search fanned out into up to 3 mem0 calls itself, see the
since-removed test_mem0_parallel_search.py), overwhelming mem0's actual
rate limit even with a local circuit breaker in place (see the
since-removed test_mem0_circuit_breaker.py).

The real fix: filter to PERSON-type entities only and cap at
_MAX_ENTITY_CONTEXT_LOOKUPS (5), mirroring the pattern used at the time by
the since-removed retrieval/strategies/mem0_strategy.py (PERSON-only,
capped at 2) for the same reason — non-person entities rarely have
meaningful memory "facts."
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.engines.proactive_engine import ProactiveEngine
from agent7.models.working import WorkingMemoryState

pytestmark = [pytest.mark.asyncio]


def _make_engine() -> ProactiveEngine:
    redis = MagicMock()
    postgres = MagicMock()
    engine = ProactiveEngine(redis=redis, postgres=postgres)
    engine._check_temporal_predictions = AsyncMock(return_value=[])
    engine._check_pending_followups = AsyncMock(return_value=[])
    return engine


def _person(name: str) -> dict:
    return {"type": "PERSON", "value": name}


def _entity(entity_type: str, value: str) -> dict:
    return {"type": entity_type, "value": value}


def _make_session_context(entities: list) -> WorkingMemoryState:
    ctx = MagicMock(spec=WorkingMemoryState)
    ctx.active_entities = entities
    return ctx


class TestPersonEntitiesFilter:
    def test_filters_out_non_person_entity_types(self):
        engine = _make_engine()
        entities = [
            _person("Alice"),
            _entity("EMAIL", "alice@example.com"),
            _entity("JIRA_TICKET", "ENG-123"),
            _entity("DATE", "2026-07-02"),
            _entity("URL", "https://example.com"),
        ]

        result = engine._person_entities(_make_session_context(entities))

        assert result == [_person("Alice")]

    def test_caps_at_max_entity_context_lookups(self):
        engine = _make_engine()
        entities = [_person(f"Person{i}") for i in range(20)]

        result = engine._person_entities(_make_session_context(entities))

        assert len(result) == ProactiveEngine._MAX_ENTITY_CONTEXT_LOOKUPS == 5

    def test_drops_person_entities_missing_a_value(self):
        engine = _make_engine()
        entities = [{"type": "PERSON"}, _person("Bob")]

        result = engine._person_entities(_make_session_context(entities))

        assert result == [_person("Bob")]

    def test_ignores_non_dict_entities(self):
        engine = _make_engine()
        entities = ["Alice", _person("Bob")]

        result = engine._person_entities(_make_session_context(entities))

        assert result == [_person("Bob")]


class TestGeneratePreContext:
    async def test_queries_every_person_entity_and_merges_results_in_order(self):
        engine = _make_engine()
        entities = [_person("Alice"), _person("Bob"), _person("Carol")]

        async def fake_context(entity, user_id):
            # Reverse-order artificial delay so completion order differs
            # from input order — verifies gather preserves input order.
            name = entity["value"]
            delay = {"Alice": 0.03, "Bob": 0.01, "Carol": 0.02}[name]
            await asyncio.sleep(delay)
            return [{"message": f"fact about {name}", "confidence": 0.9}]

        engine._get_entity_proactive_context = AsyncMock(side_effect=fake_context)

        result = await engine.generate_pre_context("U1", _make_session_context(entities))

        assert engine._get_entity_proactive_context.await_count == 3
        entity_blocks = [r for r in result if r["type"] == "proactive_entity"]
        assert [b["content"] for b in entity_blocks] == [
            "fact about Alice", "fact about Bob", "fact about Carol",
        ]

    async def test_non_person_entities_never_trigger_a_lookup(self):
        engine = _make_engine()
        entities = [
            _entity("EMAIL", "alice@example.com"),
            _entity("JIRA_TICKET", "ENG-123"),
        ]
        engine._get_entity_proactive_context = AsyncMock()

        result = await engine.generate_pre_context("U1", _make_session_context(entities))

        engine._get_entity_proactive_context.assert_not_awaited()
        assert result == []

    async def test_one_entity_erroring_does_not_drop_the_others(self):
        engine = _make_engine()
        entities = [_person("Alice"), _person("Bob")]

        async def fake_context(entity, user_id):
            if entity["value"] == "Alice":
                return []  # _get_entity_proactive_context self-catches, returns []
            return [{"message": "fact about Bob", "confidence": 0.9}]

        engine._get_entity_proactive_context = AsyncMock(side_effect=fake_context)

        result = await engine.generate_pre_context("U1", _make_session_context(entities))

        entity_blocks = [r for r in result if r["type"] == "proactive_entity"]
        assert [b["content"] for b in entity_blocks] == ["fact about Bob"]

    async def test_no_entities_short_circuits_cleanly(self):
        engine = _make_engine()
        engine._get_entity_proactive_context = AsyncMock()

        result = await engine.generate_pre_context("U1", _make_session_context([]))

        engine._get_entity_proactive_context.assert_not_awaited()
        assert result == []

    async def test_more_than_cap_person_entities_only_queries_up_to_the_cap(self):
        engine = _make_engine()
        entities = [_person(f"Person{i}") for i in range(20)]
        engine._get_entity_proactive_context = AsyncMock(return_value=[])

        await engine.generate_pre_context("U1", _make_session_context(entities))

        assert engine._get_entity_proactive_context.await_count == 5


class TestGenerateSuggestions:
    async def test_queries_every_person_entity_up_to_the_cap(self):
        engine = _make_engine()
        entities = [_person("Alice"), _person("Bob"), _person("Carol"), _person("Dave")]
        engine._get_entity_proactive_context = AsyncMock(
            side_effect=lambda entity, user_id: [{"type": "entity_context", "message": entity["value"]}]
        )

        # generate_suggestions also runs the rate-limited memory-heavy checks —
        # neutralize those via the redis mock so this test isolates the
        # entity-loop behavior.
        engine.redis.cache_get = AsyncMock(return_value="1")  # cooldown active, skip

        result = await engine.generate_suggestions("U1", _make_session_context(entities))

        assert engine._get_entity_proactive_context.await_count == 4
        messages = {r["message"] for r in result if r.get("type") == "entity_context"}
        assert messages == {"Alice", "Bob", "Carol", "Dave"}

    async def test_non_person_entities_never_trigger_a_lookup(self):
        engine = _make_engine()
        entities = [_entity("DATE", "2026-07-02"), _entity("URL", "https://example.com")]
        engine._get_entity_proactive_context = AsyncMock()
        engine.redis.cache_get = AsyncMock(return_value="1")

        await engine.generate_suggestions("U1", _make_session_context(entities))

        engine._get_entity_proactive_context.assert_not_awaited()
