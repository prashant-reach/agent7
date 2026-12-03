"""Shared OpenRouter helpers: credit-exhaustion detection + key failover.

When the primary OpenRouter key runs out of credits (HTTP 402/403), calls must
fail over to the configured backup key (AGENT7_OPENROUTER_API_KEY_2) instead of
going dark (the 2026-07-08 outage). is_credit_exhaustion() recognizes the
billing rejection in both the OpenAI-SDK shape (.status_code) and the httpx
shape (.response.status_code) used by the web-search path.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent7.utils.openrouter import is_credit_exhaustion, openrouter_chat_completion

pytestmark = [pytest.mark.asyncio]


def _ctx(client: MagicMock) -> MagicMock:
    """Wire the async-context-manager protocol onto a mock AsyncOpenAI client
    (openrouter_chat_completion builds each client inside `async with`)."""
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


class _SdkError(Exception):
    """OpenAI-SDK shape: status_code on the exception itself."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


class _HttpxError(Exception):
    """httpx.HTTPStatusError shape: status_code on .response."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status_code)


class TestIsCreditExhaustion:
    def test_sdk_shape_402_credits(self):
        assert is_credit_exhaustion(_SdkError("Insufficient credits", 402)) is True

    def test_sdk_shape_403_key_limit(self):
        assert is_credit_exhaustion(_SdkError("Key limit exceeded (total limit)", 403)) is True

    def test_httpx_shape_402_credits(self):
        assert is_credit_exhaustion(_HttpxError("402 Insufficient credits", 402)) is True

    def test_httpx_shape_403_limit(self):
        assert is_credit_exhaustion(_HttpxError("Key limit exceeded", 403)) is True

    def test_bare_402_is_exhaustion_regardless_of_message(self):
        # 402 is always billing — failover must not hinge on English wording.
        assert is_credit_exhaustion(_SdkError("", 402)) is True
        assert is_credit_exhaustion(_HttpxError("out of balance", 402)) is True

    def test_rate_limit_403_is_not_exhaustion(self):
        # A transient rate-limit 403 must NOT trigger a sticky key switch.
        assert is_credit_exhaustion(_SdkError("Rate limit exceeded", 403)) is False

    def test_non_billing_403_is_not_exhaustion(self):
        assert is_credit_exhaustion(_HttpxError("Forbidden: bad key", 403)) is False

    def test_500_with_credits_word_is_not_exhaustion(self):
        assert is_credit_exhaustion(_SdkError("credits mentioned but 500", 500)) is False

    def test_plain_exception_is_not_exhaustion(self):
        assert is_credit_exhaustion(RuntimeError("boom")) is False


class TestOpenrouterChatCompletionFailover:
    @patch("agent7.utils.openrouter.openai.AsyncOpenAI")
    async def test_single_key_success(self, mock_cls):
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value="ok")
        mock_cls.return_value = _ctx(client)

        result = await openrouter_chat_completion(keys=["k1"], model="m", messages=[])

        assert result == "ok"
        assert mock_cls.call_count == 1

    @patch("agent7.utils.openrouter.openai.AsyncOpenAI")
    async def test_fails_over_to_backup_key(self, mock_cls):
        client = MagicMock()
        client.chat.completions.create = AsyncMock(side_effect=[
            _SdkError("Insufficient credits", 402),  # k1 exhausted
            "served-by-k2",                          # k2 serves it
        ])
        mock_cls.return_value = _ctx(client)

        result = await openrouter_chat_completion(keys=["k1", "k2"], model="m", messages=[])

        assert result == "served-by-k2"
        # Second client was built against the backup key.
        assert mock_cls.call_args_list[1].kwargs["api_key"] == "k2"
        assert client.chat.completions.create.await_count == 2

    @patch("agent7.utils.openrouter.openai.AsyncOpenAI")
    async def test_both_keys_exhausted_raises_last_error(self, mock_cls):
        client = MagicMock()
        err = _SdkError("Insufficient credits", 402)
        client.chat.completions.create = AsyncMock(side_effect=err)
        mock_cls.return_value = _ctx(client)

        with pytest.raises(_SdkError):
            await openrouter_chat_completion(keys=["k1", "k2"], model="m", messages=[])

        assert client.chat.completions.create.await_count == 2

    @patch("agent7.utils.openrouter.openai.AsyncOpenAI")
    async def test_non_billing_error_does_not_fail_over(self, mock_cls):
        client = MagicMock()
        client.chat.completions.create = AsyncMock(side_effect=RuntimeError("connection reset"))
        mock_cls.return_value = _ctx(client)

        with pytest.raises(RuntimeError):
            await openrouter_chat_completion(keys=["k1", "k2"], model="m", messages=[])

        # Failed on the first key and did NOT try the backup.
        assert client.chat.completions.create.await_count == 1

    @patch("agent7.utils.openrouter.openai.AsyncOpenAI")
    async def test_empty_keys_dropped_before_use(self, mock_cls):
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value="ok")
        mock_cls.return_value = _ctx(client)

        result = await openrouter_chat_completion(keys=["", "k2"], model="m", messages=[])

        assert result == "ok"
        # Only the non-empty key was used.
        assert mock_cls.call_count == 1
        assert mock_cls.call_args_list[0].kwargs["api_key"] == "k2"

    async def test_no_keys_configured_raises(self):
        with pytest.raises(RuntimeError, match="no OpenRouter API key"):
            await openrouter_chat_completion(keys=[], model="m", messages=[])
