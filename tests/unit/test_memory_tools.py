"""Store-management tools: memories, decisions, action-item updates.

Generalization of the rev-60 action-items incident: any store the agent can
only ADD to produces false "done, forgotten!" claims. These tools give the
full add/list/remove loop, and every handler's return value is ground truth
— including honest degradation when the embedding backend is down.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.approval.policy_engine import ApprovalDecision, PolicyEngine
from agent7.tools.memory_tools import register_memory_tools
from agent7.tools.registry import ToolRegistry

pytestmark = [pytest.mark.asyncio]

ME = "U0AAAAAAAA1"


def _setup(mem_overrides: dict | None = None):
    mem = MagicMock()
    mem.add_user_memory = AsyncMock(return_value={"id": "m1"})
    mem.add_org_memory = AsyncMock(return_value={"id": "m2"})
    mem.find_memories = AsyncMock(return_value={
        "status": "ok",
        "results": [{
            "id": "m1", "memory": "Alex prefers evening demos",
            "score": 0.81,
            "metadata": {"scope": "user", "created_at": "2026-07-10T05:00:00"},
        }],
    })
    mem.get_memory = AsyncMock(return_value={
        "id": "m1",
        "payload": {"user_id": ME, "scope": "user",
                    "content": "Alex prefers evening demos"},
    })
    mem.delete = AsyncMock(return_value={"deleted": "m1"})
    for k, v in (mem_overrides or {}).items():
        setattr(mem, k, v)

    pg = MagicMock()
    pg.get_recent_decisions = AsyncMock(return_value=[
        {"decision_id": "d1", "summary": "Move standup to 9:45",
         "decided_at": "2026-07-15"},
        {"decision_id": "d2", "summary": "Adopt an AI reviewer for pull requests",
         "decided_at": "2026-07-14"},
    ])
    pg.delete_decisions_by_ids = AsyncMock(return_value=1)
    pg.update_action_item_fields = AsyncMock(return_value={
        "item_id": "a1", "user_id": ME, "due_date": "2026-07-24",
        "description": "Review the Q3 budget deck",
    })

    reg = ToolRegistry(MagicMock(), MagicMock(), pg)
    register_memory_tools(reg, mem, pg)
    return reg, mem, pg


class TestSaveMemory:
    async def test_saves_user_memory(self):
        reg, mem, _ = _setup()
        out = await reg.execute("save_memory",
                                {"content": "Alex prefers evening demos"},
                                user_id=ME)
        assert "Saved" in out and "m1" in out
        mem.add_user_memory.assert_awaited_once()

    async def test_org_scope_routes_to_org_memory(self):
        reg, mem, _ = _setup()
        out = await reg.execute("save_memory",
                                {"content": "Sprint demos are on Fridays",
                                 "scope": "org"}, user_id=ME)
        assert "Saved" in out
        mem.add_org_memory.assert_awaited_once()

    async def test_backend_down_reports_not_saved(self):
        reg, _, _ = _setup({"add_user_memory": AsyncMock(
            return_value={"error": "embedding failed"})})
        out = await reg.execute("save_memory", {"content": "x y z"}, user_id=ME)
        assert "NOT saved" in out


class TestSearchMemories:
    async def test_returns_ids_and_content(self):
        reg, _, _ = _setup()
        out = await reg.execute("search_memories", {"query": "demos"}, user_id=ME)
        assert "[m1]" in out and "evening demos" in out

    async def test_backend_down_is_distinguished_from_no_match(self):
        reg, _, _ = _setup({"find_memories": AsyncMock(
            return_value={"status": "embedding_unavailable", "results": []})})
        out = await reg.execute("search_memories", {"query": "demos"}, user_id=ME)
        assert "unavailable" in out

    async def test_no_match_is_honest(self):
        reg, _, _ = _setup({"find_memories": AsyncMock(
            return_value={"status": "ok", "results": []})})
        out = await reg.execute("search_memories", {"query": "zzz"}, user_id=ME)
        assert "No stored memories matched" in out


class TestForgetMemories:
    async def test_forget_by_id_deletes_own_memory(self):
        reg, mem, _ = _setup()
        out = await reg.execute("forget_memories", {"memory_ids": "m1"}, user_id=ME)
        assert "Deleted 1" in out and "evening demos" in out
        mem.delete.assert_awaited_once_with("m1")

    async def test_forget_by_id_refuses_someone_elses_memory(self):
        reg, mem, _ = _setup({"get_memory": AsyncMock(return_value={
            "id": "m9", "payload": {"user_id": "UOTHER", "scope": "user",
                                    "content": "secret"}})})
        out = await reg.execute("forget_memories", {"memory_ids": "m9"}, user_id=ME)
        assert "belongs to someone else" in out
        mem.delete.assert_not_awaited()

    async def test_forget_by_query_deletes_confident_match(self):
        reg, mem, _ = _setup()
        out = await reg.execute("forget_memories",
                                {"query": "evening demos"}, user_id=ME)
        assert "Deleted 1" in out
        mem.delete.assert_awaited_once_with("m1")

    async def test_weak_match_returns_candidates_without_deleting(self):
        reg, mem, _ = _setup({"find_memories": AsyncMock(return_value={
            "status": "ok",
            "results": [{"id": "m1", "memory": "something vaguely related",
                         "score": 0.30, "metadata": {}}]})})
        out = await reg.execute("forget_memories", {"query": "demos"}, user_id=ME)
        assert "nothing was deleted" in out and "[m1]" in out
        mem.delete.assert_not_awaited()

    async def test_backend_down_reports_nothing_deleted(self):
        reg, mem, _ = _setup({"find_memories": AsyncMock(
            return_value={"status": "embedding_unavailable", "results": []})})
        out = await reg.execute("forget_memories", {"query": "demos"}, user_id=ME)
        assert "nothing was deleted" in out
        mem.delete.assert_not_awaited()


class TestDecisions:
    async def test_list_shows_ids_and_summaries(self):
        reg, _, _ = _setup()
        out = await reg.execute("list_recent_decisions", {}, user_id=ME)
        assert "[d1]" in out and "standup" in out

    async def test_delete_by_keywords(self):
        reg, _, pg = _setup()
        out = await reg.execute("delete_decisions",
                                {"query": "the standup decision"}, user_id=ME)
        assert "Deleted 1" in out and "standup" in out
        pg.delete_decisions_by_ids.assert_awaited_once_with(["d1"])

    async def test_no_match_is_honest(self):
        reg, _, pg = _setup()
        out = await reg.execute("delete_decisions",
                                {"query": "zzz nonexistent thing"}, user_id=ME)
        assert "nothing was deleted" in out
        pg.delete_decisions_by_ids.assert_not_awaited()


class TestUpdateActionItem:
    async def test_updates_due_date(self):
        reg, _, pg = _setup()
        out = await reg.execute("update_action_item",
                                {"item_id": "a1", "due_date": "2026-07-24"},
                                user_id=ME)
        assert "Updated [a1]" in out and "2026-07-24" in out
        args = pg.update_action_item_fields.await_args
        assert args.args[0] == "a1" and "due_date" in args.args[1]

    async def test_unknown_id_is_honest(self):
        reg, _, pg = _setup()
        pg.update_action_item_fields = AsyncMock(return_value=None)
        out = await reg.execute("update_action_item",
                                {"item_id": "nope", "due_date": "2026-07-24"},
                                user_id=ME)
        assert "nothing was updated" in out

    async def test_bad_date_errors_before_db(self):
        reg, _, pg = _setup()
        out = await reg.execute("update_action_item",
                                {"item_id": "a1", "due_date": "next friday"},
                                user_id=ME)
        assert "not ISO format" in out
        pg.update_action_item_fields.assert_not_awaited()


class TestPolicyCoverage:
    async def test_all_store_management_tools_are_auto_approved(self):
        """'forget X' / 'drop X' must be frictionless — an approval detour
        would reintroduce the claim-without-doing failure mode."""
        pe = PolicyEngine("config/approval_policies.yaml")
        for name in ("save_memory", "search_memories", "forget_memories",
                     "list_recent_decisions", "delete_decisions",
                     "update_action_item"):
            assert pe.evaluate(name) == ApprovalDecision.AUTO_APPROVE, name
