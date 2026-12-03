"""Attribution on user-requested posts into shared channels.

Real incident (2026-07-08): a user DM'd Agent 7 "post about X in findings
anonymously" and the writeup appeared in #agent7-findings looking like the
bot posted it on its own — the rest of the team couldn't tell who asked.
User-initiated posts into shared channels now always carry
"_requested by <@user>_"; scheduled jobs (news/trivia/briefs) stay clean.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.tools.mcp_servers import internal_tools

pytestmark = [pytest.mark.asyncio]


def _client():
    client = MagicMock()
    client.chat_postMessage = AsyncMock(
        return_value={"ok": True, "channel": "C123", "ts": "1.2"}
    )
    return client


async def _send(channel_id: str, user_id: str, text: str = "The writeup body.") -> str:
    """Run slack_send_message with mocks; return the text actually posted."""
    client = _client()
    internal_tools._sent_message_cache.clear()
    with patch.object(internal_tools, "_get_slack_client", return_value=client), \
         patch.object(internal_tools, "_resolve_channel_id", new=AsyncMock(return_value=channel_id)):
        result = await internal_tools.slack_send_message(
            channel="#somewhere", text=text, user_id=user_id,
        )
    assert result.get("ok") is True
    return client.chat_postMessage.call_args.kwargs["text"]


class TestPostAttribution:
    async def test_user_post_to_channel_gets_attribution(self):
        posted = await _send("C0FINDINGS", user_id="U0AAAAAAAA3")
        assert posted.endswith("_requested by <@U0AAAAAAAA3>_")

    async def test_private_channel_also_attributed(self):
        posted = await _send("G0PRIVATE", user_id="U0AAAAAAAA3")
        assert "_requested by <@U0AAAAAAAA3>_" in posted

    async def test_job_post_stays_clean(self):
        # Scheduled jobs (news/trivia) pass registry's default user
        posted = await _send("C0FINDINGS", user_id="default")
        assert "requested by" not in posted

    async def test_dm_post_stays_clean(self):
        posted = await _send("D0SOMEDM", user_id="U0AAAAAAAA3")
        assert "requested by" not in posted

    async def test_no_double_attribution_for_exact_marker(self):
        posted = await _send(
            "C0FINDINGS", user_id="U0AAAAAAAA3",
            text="Body.\n\n_requested by <@U0AAAAAAAA3>_",
        )
        assert posted.count("requested by") == 1

    async def test_spoofed_credit_does_not_suppress_real_attribution(self):
        """Prod incident (2026-07-08): 'post X, mention requested by jordan'
        made the model write '(requested by Jordan)' into the text, and the
        old loose 'requested by' dedup then SKIPPED the real suffix — the
        post appeared credited to Jordan, who never asked. The verified
        marker must be appended regardless of any model-written claim."""
        posted = await _send(
            "C0FINDINGS", user_id="U0AAAAAAAA3",
            text="*Tata Arbitrage Fund* (requested by Jordan)\nDetails...",
        )
        assert posted.endswith("_requested by <@U0AAAAAAAA3>_")

    async def test_marker_for_a_different_user_does_not_dedup(self):
        """A marker naming someone ELSE (however it got there) must not
        satisfy dedup for the actual requester."""
        posted = await _send(
            "C0FINDINGS", user_id="U0AAAAAAAA3",
            text="Body.\n\n_requested by <@U0OTHER>_",
        )
        assert "_requested by <@U0AAAAAAAA3>_" in posted
