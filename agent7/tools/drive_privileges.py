"""Protected-folder privilege control for Drive/Docs/Sheets access.

Two layers already exist underneath this one:
1. Direct tool reads impersonate the REQUESTER, so Google Drive's own
   sharing ACLs apply — someone who can't open a file in Drive can't fetch
   it through Agent 7 either.
2. This guard adds an AGENT-LEVEL allowlist on top: folders declared in
   AGENT7_PROTECTED_FOLDERS are readable through Agent 7 only by the users
   named there — even if the file is shared more broadly in Drive. It also
   lets ingestion (document_sync) exclude protected content from org-scoped
   memory, which would otherwise leak it to everyone via memory search.

Config (env AGENT7_PROTECTED_FOLDERS), JSON:
    {"<drive-folder-id>": {"name": "Finance", "allowed": ["cfo@example.com"]}}
The folder id is the tail of its Drive URL (drive.google.com/drive/folders/<id>).
Empty config = feature off, nothing changes.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# How many parent hops to walk when resolving a file's ancestry. Drive
# hierarchies at a startup are shallow; 8 covers any sane nesting.
_MAX_ANCESTOR_HOPS = 8
# file_id -> (ancestor id set, cached_at). Ancestry rarely changes;
# 10 minutes keeps repeated reads cheap without going stale for long.
_ANCESTRY_TTL = 600


class DrivePrivilegeGuard:
    def __init__(self, protected_folders_json: str = ""):
        self.protected: dict[str, dict] = {}
        self._ancestry_cache: dict[str, tuple[set[str], float]] = {}
        if protected_folders_json.strip():
            try:
                raw = json.loads(protected_folders_json)
                for folder_id, spec in raw.items():
                    allowed = [e.strip().lower() for e in spec.get("allowed", []) if e.strip()]
                    self.protected[folder_id] = {
                        "name": spec.get("name", folder_id),
                        "allowed": set(allowed),
                    }
                logger.info(
                    "Drive privilege guard active: %d protected folder(s)", len(self.protected)
                )
            except (ValueError, AttributeError):
                logger.exception(
                    "AGENT7_PROTECTED_FOLDERS is not valid JSON — guard DISABLED"
                )

    @property
    def is_active(self) -> bool:
        return bool(self.protected)

    async def _ancestors(self, gw_client: Any, acting_email: str, file_id: str) -> set[str]:
        """The file's id plus every ancestor folder id, walking up the parent
        chain as the requester. A parent the requester can't read ends the
        walk (it also can't be one they were granted through)."""
        cached = self._ancestry_cache.get(file_id)
        if cached and time.time() - cached[1] < _ANCESTRY_TTL:
            return cached[0]

        seen: set[str] = set()
        frontier = file_id
        for _ in range(_MAX_ANCESTOR_HOPS):
            if frontier in seen:
                break
            seen.add(frontier)
            try:
                svc = gw_client._service("drive", "v3", acting_email)
                meta = await gw_client._run(
                    svc.files().get(fileId=frontier, fields="id,parents", supportsAllDrives=True)
                )
            except Exception:
                break  # unreadable parent = end of the requester's visibility
            parents = meta.get("parents") or []
            if not parents:
                break
            frontier = parents[0]

        self._ancestry_cache[file_id] = (seen, time.time())
        return seen

    async def check(self, gw_client: Any, acting_email: str, file_id: str) -> str:
        """Empty string if allowed; a human-readable denial otherwise.

        Fails CLOSED: if ancestry can't be resolved while protected folders
        are configured and the file itself is a declared protected id, deny.
        """
        if not self.protected or not file_id:
            return ""
        email = acting_email.strip().lower()
        ancestors = await self._ancestors(gw_client, acting_email, file_id)
        for folder_id, spec in self.protected.items():
            if folder_id in ancestors and email not in spec["allowed"]:
                logger.warning(
                    "Drive privilege DENIED: %s asked for %s (protected folder %r)",
                    email, file_id, spec["name"],
                )
                return (
                    f"Access denied: this file is in the protected folder "
                    f"'{spec['name']}', which you don't have Agent 7 access to. "
                    f"Ask the workspace admin if you need it."
                )
        return ""

    def ingest_blocked(self, parent_ids: list[str] | None, file_id: str = "") -> bool:
        """True if a file must be EXCLUDED from org-memory ingestion — its
        direct parents (or itself) match a protected folder. Protected
        content in org-scoped memory would leak to everyone via retrieval."""
        if not self.protected:
            return False
        candidates = set(parent_ids or [])
        if file_id:
            candidates.add(file_id)
        return bool(candidates & set(self.protected))
