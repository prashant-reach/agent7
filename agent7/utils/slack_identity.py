"""Bulletproof person → Slack-id resolution for critical recipients.

Incident chain (2026-07-22): the MoM approver was configured as
hello@example.com — a calendar alias with no Slack account — and a
single-source lookup (user_identities table) silently returned nothing, so
the founder's approval DM never existed. A founder-facing DM must not
depend on one table having one exact email string.

Resolution layers, in order:
1. The value IS already a Slack id (U.../W...) — use it as-is. Config can
   simply hold the id and nothing can break.
2. user_identities lookup (fast, local).
3. LIVE Slack users.lookupByEmail — ground truth from Slack itself.

Results are process-cached; failures return "" (callers must handle).
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_SLACK_ID_RE = re.compile(r"^[UW][A-Z0-9]{6,}$")
_cache: dict[str, str] = {}


async def resolve_to_slack_id(postgres, value: str) -> str:
    """Email or Slack id → Slack user id ('' when truly unresolvable)."""
    v = (value or "").strip()
    if not v:
        return ""
    if _SLACK_ID_RE.match(v):
        return v
    email = v.lower()
    if email in _cache:
        return _cache[email]

    slack_id = ""
    try:
        slack_id = await postgres.find_identity_by_email(email) or ""
    except Exception:  # noqa: BLE001
        pass

    if not slack_id:
        try:
            from agent7.tools.mcp_servers.internal_tools import _get_slack_client

            client = _get_slack_client()
            if client:
                resp = await client.users_lookupByEmail(email=email)
                if resp.get("ok"):
                    slack_id = resp.get("user", {}).get("id", "") or ""
                    if slack_id:
                        logger.info(
                            "Resolved %s via live Slack lookup -> %s "
                            "(user_identities had no row)", email, slack_id,
                        )
        except Exception:  # noqa: BLE001
            logger.debug("Slack lookupByEmail failed for %s", email, exc_info=True)

    if slack_id:
        _cache[email] = slack_id
    else:
        logger.warning("Could not resolve %r to any Slack identity", value)
    return slack_id
