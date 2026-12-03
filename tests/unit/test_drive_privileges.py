"""Protected-folder privilege control (tools/drive_privileges.py).

Certain Drive folders are readable through Agent 7 only by allowlisted
users, and their files never enter org-scoped memory via ingestion.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.tools.drive_privileges import DrivePrivilegeGuard

pytestmark = [pytest.mark.asyncio]

CONFIG = (
    '{"FOLDER_FIN": {"name": "Finance", "allowed": ["cfo@example.com"]},'
    ' "FOLDER_HR": {"name": "HR", "allowed": []}}'
)


def _gw(parents_map: dict[str, list[str]]):
    """Fake GoogleWorkspaceClient whose Drive metadata walk follows
    parents_map. files().get(fileId=X) "request" is just X; _run resolves it
    against the map, mimicking the real get→execute flow."""
    gw = MagicMock()
    gw._service = MagicMock(return_value=MagicMock())

    def files_get(fileId, fields="", supportsAllDrives=True):  # noqa: N803 — Google API kwargs
        return fileId

    gw._service.return_value.files.return_value.get = files_get

    async def _run(file_id):
        if file_id not in parents_map:
            raise RuntimeError("404 not visible")
        return {"id": file_id, "parents": parents_map[file_id]}

    gw._run = _run
    return gw


class TestGuardCheck:
    async def test_denies_non_allowlisted_user_in_protected_subtree(self):
        guard = DrivePrivilegeGuard(CONFIG)
        # doc -> subfolder -> FOLDER_FIN
        gw = _gw({"doc1": ["sub1"], "sub1": ["FOLDER_FIN"], "FOLDER_FIN": []})
        denial = await guard.check(gw, "sam@example.com", "doc1")
        assert "Finance" in denial and "denied" in denial.lower()

    async def test_allows_allowlisted_user(self):
        guard = DrivePrivilegeGuard(CONFIG)
        gw = _gw({"doc1": ["sub1"], "sub1": ["FOLDER_FIN"], "FOLDER_FIN": []})
        assert await guard.check(gw, "CFO@example.com", "doc1") == ""

    async def test_unprotected_file_passes_for_anyone(self):
        guard = DrivePrivilegeGuard(CONFIG)
        gw = _gw({"doc2": ["FOLDER_PUBLIC"], "FOLDER_PUBLIC": []})
        assert await guard.check(gw, "sam@example.com", "doc2") == ""

    async def test_empty_allowlist_blocks_everyone(self):
        guard = DrivePrivilegeGuard(CONFIG)
        gw = _gw({"hrdoc": ["FOLDER_HR"], "FOLDER_HR": []})
        denial = await guard.check(gw, "cfo@example.com", "hrdoc")
        assert "HR" in denial

    async def test_inactive_guard_never_blocks(self):
        guard = DrivePrivilegeGuard("")
        assert not guard.is_active
        assert await guard.check(MagicMock(), "anyone@x.com", "doc1") == ""

    async def test_invalid_json_disables_guard(self):
        guard = DrivePrivilegeGuard("{not json")
        assert not guard.is_active


class TestIngestBlocked:
    def test_blocks_direct_children_of_protected_folder(self):
        guard = DrivePrivilegeGuard(CONFIG)
        assert guard.ingest_blocked(["FOLDER_FIN"]) is True
        assert guard.ingest_blocked(["FOLDER_PUBLIC"]) is False

    def test_blocks_the_folder_itself(self):
        guard = DrivePrivilegeGuard(CONFIG)
        assert guard.ingest_blocked([], file_id="FOLDER_HR") is True

    def test_inactive_guard_blocks_nothing(self):
        guard = DrivePrivilegeGuard("")
        assert guard.ingest_blocked(["FOLDER_FIN"]) is False


class TestHandlerEnforcement:
    async def test_drive_read_is_gated_by_guard(self):
        """The tool handler must consult the guard before hitting the API."""
        from agent7.tools.google_workspace import GOOGLE_WORKSPACE_TOOLS, _make_handler

        spec = next(s for s in GOOGLE_WORKSPACE_TOOLS if s.name == "drive_download_file")
        gw = MagicMock()
        gw.drive_download_file = AsyncMock(return_value={"text": "SECRET"})
        setattr(gw, spec.method, gw.drive_download_file)
        postgres = MagicMock()
        postgres.get_user_identity = AsyncMock(
            return_value={"email": "sam@example.com"}
        )
        guard = MagicMock()
        guard.is_active = True
        guard.check = AsyncMock(return_value="Access denied: protected.")

        handler = _make_handler(gw, postgres, spec, guard)
        result = await handler(user_id="U1", file_id="doc1")

        assert result == "Access denied: protected."
        gw.drive_download_file.assert_not_awaited()  # never reached the API

    async def test_allowed_read_goes_through(self):
        from agent7.tools.google_workspace import GOOGLE_WORKSPACE_TOOLS, _make_handler

        spec = next(s for s in GOOGLE_WORKSPACE_TOOLS if s.name == "drive_download_file")
        gw = MagicMock()
        method = AsyncMock(return_value={"text": "content"})
        setattr(gw, spec.method, method)
        postgres = MagicMock()
        postgres.get_user_identity = AsyncMock(
            return_value={"email": "cfo@example.com"}
        )
        guard = MagicMock()
        guard.is_active = True
        guard.check = AsyncMock(return_value="")

        handler = _make_handler(gw, postgres, spec, guard)
        result = await handler(user_id="U1", file_id="doc1")

        assert "content" in result
        method.assert_awaited_once()
