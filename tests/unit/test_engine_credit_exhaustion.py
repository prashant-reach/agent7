"""Credit-exhaustion handling in the agentic loop.

Prod incident (2026-07-08, ~9:39 IST): the OpenRouter key's $10 spend limit
ran out and every model call started failing with 403 "Key limit exceeded".
Users got the generic "Something broke on my end. Try again." for hours —
retrying could never help, and nobody was alerted. The engine must (1) tell
the user the honest reason and (2) fire the admin-alert callback.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.engine.agent import (
    _MODEL_CREDITS_EXHAUSTED_REPLY,
    Agent7Engine,
    _is_side_effecting,
)
from agent7.utils.openrouter import is_credit_exhaustion

pytestmark = [pytest.mark.asyncio]


def _tool_call_response(tool_name: str, arguments: str):
    """OpenAI-shaped completion whose message asks to call one tool."""
    tc = MagicMock()
    tc.id = "call_1"
    tc.function.name = tool_name
    tc.function.arguments = arguments
    msg = MagicMock()
    msg.content = None
    msg.tool_calls = [tc]
    choice = MagicMock()
    choice.message = msg
    choice.finish_reason = "tool_calls"
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = None
    return resp


class _ApiError(Exception):
    """Stub with the same shape openai exceptions expose (status_code)."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def _text_response(text: str):
    """OpenAI-shaped completion whose message is a finished text reply."""
    msg = MagicMock()
    msg.content = text
    msg.tool_calls = None
    choice = MagicMock()
    choice.message = msg
    choice.finish_reason = "stop"
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = None
    return resp


def _make_config(openrouter_keys=("sk-test",)) -> MagicMock:
    config = MagicMock()
    config.openrouter_keys = list(openrouter_keys)
    config.default_model = "deepseek/deepseek-v4-flash"
    config.reasoning_effort = "low"
    config.max_context_tokens = 180_000
    return config


def _make_engine() -> Agent7Engine:
    # Single key → no fallback, so credit exhaustion surfaces as before.
    return Agent7Engine(_make_config(), policy_engine=MagicMock())


class TestIsCreditExhaustion:
    def test_key_limit_403_matches(self):
        exc = _ApiError(
            "Error code: 403 - {'error': {'message': 'Key limit exceeded (total limit).'}}",
            status_code=403,
        )
        assert is_credit_exhaustion(exc) is True

    def test_insufficient_credits_402_matches(self):
        exc = _ApiError(
            "Error code: 402 - {'error': {'message': 'Insufficient credits.'}}",
            status_code=402,
        )
        assert is_credit_exhaustion(exc) is True

    def test_unrelated_403_does_not_match(self):
        assert is_credit_exhaustion(_ApiError("Forbidden: bad key", 403)) is False

    def test_server_error_does_not_match(self):
        assert is_credit_exhaustion(_ApiError("credits mentioned but 500", 500)) is False

    def test_plain_exception_does_not_match(self):
        assert is_credit_exhaustion(RuntimeError("boom")) is False


class TestLoopOnCreditExhaustion:
    async def test_honest_reply_and_admin_alert(self):
        engine = _make_engine()
        engine.client.chat.completions.create = AsyncMock(
            side_effect=_ApiError(
                "Error code: 403 - {'error': {'message': 'Key limit exceeded (total limit)'}}",
                status_code=403,
            )
        )
        alert = AsyncMock()
        engine.on_model_unavailable = alert

        result = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "hi"}],
        )

        assert result.text == _MODEL_CREDITS_EXHAUSTED_REPLY
        assert "credits" in result.text  # honest reason, not "try again"
        alert.assert_awaited_once()

    async def test_alert_failure_does_not_mask_the_reply(self):
        engine = _make_engine()
        engine.client.chat.completions.create = AsyncMock(
            side_effect=_ApiError("Key limit exceeded", status_code=403)
        )
        engine.on_model_unavailable = AsyncMock(side_effect=RuntimeError("slack down"))

        result = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "hi"}],
        )
        assert result.text == _MODEL_CREDITS_EXHAUSTED_REPLY

    async def test_generic_error_keeps_generic_reply_and_no_alert(self):
        engine = _make_engine()
        engine.client.chat.completions.create = AsyncMock(
            side_effect=RuntimeError("connection reset")
        )
        alert = AsyncMock()
        engine.on_model_unavailable = alert

        result = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "hi"}],
        )
        assert "Something broke on my end" in result.text
        alert.assert_not_awaited()


class TestEmptyReplyGuard:
    async def test_empty_model_reply_gets_fallback_text(self):
        """Prod incident (2026-07-08): a reasoning-only response left content
        empty → chat.postMessage got no text → Slack 'no_text' error → the
        user's message died silently with the 👀 reaction stuck."""
        engine = _make_engine()
        msg = MagicMock()
        msg.content = None  # everything went into the discarded reasoning field
        msg.tool_calls = None
        choice = MagicMock()
        choice.message = msg
        choice.finish_reason = "stop"
        resp = MagicMock()
        resp.choices = [choice]
        resp.usage = None
        engine.client.chat.completions.create = AsyncMock(return_value=resp)

        result = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "cool"}],
            user_id="U0AAAAAAAA1",  # a real interactive turn (not a job)
        )
        assert result.text.strip()  # never empty
        assert "train of thought" in result.text


class TestSideEffectClassifier:
    def test_writes_match(self):
        for name in ("calendar_create_event", "gmail_send_email", "gmail_reply_thread",
                     "calendar_update_event", "slack_send_message", "create_action_item",
                     "sheets_batch_update", "drive_upload_file", "slack_set_reminder"):
            assert _is_side_effecting(name), name

    def test_reads_do_not_match(self):
        for name in ("calendar_find_events", "calendar_free_busy", "gmail_fetch_emails",
                     "sheets_batch_get", "directory_list_users", "web_search",
                     "slack_search_messages", "docs_get", "drive_list_files"):
            assert not _is_side_effecting(name), name


class TestFailureAfterSideEffects:
    """Sam's incident (2026-07-08): 'Block 1.5 hours at 4 for Deck Prep'
    → iteration 1 created the calendar event, iteration 2 hit the credit
    wall, and the reply said 'Try again' — so he retried twice and got
    duplicate blocks. The failure reply must own what already happened."""

    def _engine_where_tool_succeeds_then_model_dies(self, second_error):
        engine = _make_engine()
        engine.client.chat.completions.create = AsyncMock(side_effect=[
            _tool_call_response(
                "calendar_create_event",
                '{"summary": "Deck Prep for Sajith", "duration_minutes": 90}',
            ),
            second_error,
        ])
        engine.tool_registry = MagicMock()
        engine.tool_registry.get_tool_provider = MagicMock(return_value="native")
        engine.tool_registry.execute = AsyncMock(return_value={"ok": True, "event_id": "evt_1"})
        # Policy allows the tool straight through
        from agent7.approval.policy_engine import ApprovalDecision
        engine.policy_engine.evaluate = MagicMock(return_value=ApprovalDecision.AUTO_APPROVE)
        return engine

    async def test_credit_death_after_write_discloses_the_write(self):
        engine = self._engine_where_tool_succeeds_then_model_dies(
            _ApiError("Key limit exceeded (total limit)", status_code=403)
        )
        engine.on_model_unavailable = AsyncMock()

        result = await engine.run_agentic_loop(
            system_prompt="sys",
            messages=[{"role": "user", "content": "Block 1.5 hours at 4 for Deck Prep"}],
        )
        assert "already completed" in result.text.lower()
        assert "calendar_create_event" in result.text
        assert "Deck Prep for Sajith" in result.text
        assert "duplicates" in result.text

    async def test_generic_death_after_write_does_not_say_try_again(self):
        engine = self._engine_where_tool_succeeds_then_model_dies(
            RuntimeError("connection reset")
        )
        result = await engine.run_agentic_loop(
            system_prompt="sys",
            messages=[{"role": "user", "content": "Block 1.5 hours at 4"}],
        )
        assert "Try again" not in result.text
        assert "already completed" in result.text.lower()

    async def test_failed_tool_is_not_reported_as_done(self):
        engine = self._engine_where_tool_succeeds_then_model_dies(
            _ApiError("Key limit exceeded", status_code=403)
        )
        engine.tool_registry.execute = AsyncMock(return_value={"error": "calendar api down"})
        result = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "block time"}],
        )
        # The write FAILED — reply must not claim it happened
        assert "already completed" not in result.text.lower()


class TestKeyFailover:
    """When a backup OpenRouter key is configured, a credit-exhaustion 402/403
    must fail over to it and retry — the user should never see the outage.
    _rotate_to_next_key() rebuilds self.client, so these patch the AsyncOpenAI
    constructor (not the instance) and return one shared mock client so the
    side_effect sequence spans both keys."""

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_rotates_to_backup_key_and_serves_the_reply(self, mock_openai_cls):
        shared_client = MagicMock()
        shared_client.chat.completions.create = AsyncMock(side_effect=[
            _ApiError("Insufficient credits", status_code=402),   # primary key dies
            _text_response("here you go"),                        # backup key serves it
        ])
        mock_openai_cls.return_value = shared_client

        engine = Agent7Engine(
            _make_config(openrouter_keys=("key-1", "key-2")), policy_engine=MagicMock()
        )
        alert = AsyncMock()
        engine.on_model_unavailable = alert

        result = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "hi"}],
        )

        assert result.text == "here you go"
        assert engine._key_index == 1          # switched to the backup
        # The rebuilt client was constructed against the BACKUP key, not just
        # an index bump (the shared mock hides which key served the retry).
        assert mock_openai_cls.call_args_list[1].kwargs["api_key"] == "key-2"
        alert.assert_not_awaited()             # failover worked → no outage alert
        assert shared_client.chat.completions.create.await_count == 2

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_rotation_is_sticky_next_call_goes_straight_to_backup(self, mock_openai_cls):
        shared_client = MagicMock()
        shared_client.chat.completions.create = AsyncMock(side_effect=[
            _ApiError("Insufficient credits", status_code=402),   # call 1: primary dies
            _text_response("first"),                              # call 1: backup serves
            _text_response("second"),                             # call 2: must reuse backup
        ])
        mock_openai_cls.return_value = shared_client
        engine = Agent7Engine(
            _make_config(openrouter_keys=("key-1", "key-2")), policy_engine=MagicMock()
        )

        first = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "hi"}],
        )
        rebuilds_after_first = mock_openai_cls.call_count
        second = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "again"}],
        )

        assert (first.text, second.text) == ("first", "second")
        assert engine._key_index == 1
        # Second call spent ONE create (no wasted probe of the dead primary)
        # and did NOT rebuild the client again — the backup is sticky.
        assert shared_client.chat.completions.create.await_count == 3
        assert mock_openai_cls.call_count == rebuilds_after_first

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_inline_retry_does_not_consume_a_loop_iteration(self, mock_openai_cls):
        # With max_iterations=1, the failover retry must still land the reply.
        # If the retry burned the single iteration, the loop would exit without
        # the model's answer — so a passing assert proves the inline retry.
        shared_client = MagicMock()
        shared_client.chat.completions.create = AsyncMock(side_effect=[
            _ApiError("Insufficient credits", status_code=402),
            _text_response("made it"),
        ])
        mock_openai_cls.return_value = shared_client
        engine = Agent7Engine(
            _make_config(openrouter_keys=("key-1", "key-2")), policy_engine=MagicMock()
        )

        result = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "hi"}],
            max_iterations=1,
        )

        assert result.text == "made it"

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_rotate_advances_and_rebuilds_on_the_backup(self, mock_openai_cls):
        mock_openai_cls.return_value = MagicMock()
        engine = Agent7Engine(
            _make_config(openrouter_keys=("k1", "k2")), policy_engine=MagicMock()
        )
        builds_after_init = mock_openai_cls.call_count

        assert await engine._rotate_to_next_key(attempted_index=0) is True
        assert engine._key_index == 1
        assert mock_openai_cls.call_count == builds_after_init + 1   # client rebuilt
        assert mock_openai_cls.call_args_list[-1].kwargs["api_key"] == "k2"

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_rotate_returns_false_when_already_on_last_key(self, mock_openai_cls):
        mock_openai_cls.return_value = MagicMock()
        engine = Agent7Engine(
            _make_config(openrouter_keys=("k1", "k2")), policy_engine=MagicMock()
        )
        engine._key_index = 1                                        # already on backup

        assert await engine._rotate_to_next_key(attempted_index=1) is False
        assert engine._key_index == 1

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_rotate_is_idempotent_when_a_peer_already_rotated(self, mock_openai_cls):
        # Concurrency safety: request B failed on the primary (index 0) but a
        # peer already failed over to the backup (index 1). B must retry on the
        # already-rotated client, NOT advance past the backup or report failure.
        mock_openai_cls.return_value = MagicMock()
        engine = Agent7Engine(
            _make_config(openrouter_keys=("k1", "k2")), policy_engine=MagicMock()
        )
        engine._key_index = 1
        builds_before = mock_openai_cls.call_count

        assert await engine._rotate_to_next_key(attempted_index=0) is True
        assert engine._key_index == 1                                # no skip / double-advance
        assert mock_openai_cls.call_count == builds_before           # no extra rebuild

    def test_construction_with_no_keys_fails_fast_with_clear_error(self, monkeypatch):
        # No model key configured → fail-fast at startup with a credentials
        # error (matches pre-fallback behavior; a key has always been required),
        # not a bare IndexError from the empty key list. api_key=None is the
        # SDK's canonical missing-credentials signal; drop any ambient
        # OPENAI_API_KEY so the SDK can't silently fall back to it.
        import openai as _openai
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(_openai.OpenAIError):
            Agent7Engine(_make_config(openrouter_keys=()), policy_engine=MagicMock())

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_both_keys_exhausted_falls_through_to_alert(self, mock_openai_cls):
        shared_client = MagicMock()
        shared_client.chat.completions.create = AsyncMock(
            side_effect=_ApiError("Insufficient credits", status_code=402)
        )
        mock_openai_cls.return_value = shared_client

        engine = Agent7Engine(
            _make_config(openrouter_keys=("key-1", "key-2")), policy_engine=MagicMock()
        )
        alert = AsyncMock()
        engine.on_model_unavailable = alert

        result = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "hi"}],
        )

        assert result.text == _MODEL_CREDITS_EXHAUSTED_REPLY
        assert engine._key_index == 1          # tried the backup before giving up
        alert.assert_awaited_once()
        assert shared_client.chat.completions.create.await_count == 2

    @patch("agent7.engine.agent.openai.AsyncOpenAI")
    async def test_no_failover_on_non_billing_error(self, mock_openai_cls):
        shared_client = MagicMock()
        shared_client.chat.completions.create = AsyncMock(
            side_effect=RuntimeError("connection reset")
        )
        mock_openai_cls.return_value = shared_client

        engine = Agent7Engine(
            _make_config(openrouter_keys=("key-1", "key-2")), policy_engine=MagicMock()
        )

        result = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "hi"}],
        )

        assert "Something broke on my end" in result.text
        assert engine._key_index == 0          # a non-billing error must NOT rotate
        assert shared_client.chat.completions.create.await_count == 1


class TestEmptyReplyGating:
    """An empty model reply becomes a conversational nudge ONLY for a real
    user. For jobs (user_id 'system'/'default') it stays empty so the caller
    skips/retries — else the fallback string got published as a MoM body
    (2026-07-27)."""

    async def test_interactive_user_gets_fallback_text(self):
        engine = _make_engine()
        engine.client.chat.completions.create = AsyncMock(
            return_value=_text_response(""))
        result = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "hi"}],
            user_id="U0AAAAAAAA1",
        )
        assert "train of thought" in result.text

    async def test_system_caller_gets_empty_not_fallback(self):
        engine = _make_engine()
        engine.client.chat.completions.create = AsyncMock(
            return_value=_text_response(""))
        result = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "make a MoM"}],
            user_id="system",
        )
        assert result.text == ""

    async def test_default_caller_gets_empty_not_fallback(self):
        engine = _make_engine()
        engine.client.chat.completions.create = AsyncMock(
            return_value=_text_response(""))
        result = await engine.run_agentic_loop(
            system_prompt="sys", messages=[{"role": "user", "content": "x"}],
            user_id="default",
        )
        assert result.text == ""
