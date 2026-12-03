"""Retry and circuit-breaker logic for the agent engine."""

import logging

from anthropic import APIConnectionError, InternalServerError, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)


retry_on_transient = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, InternalServerError)),
    before_sleep=lambda retry_state: logger.warning(
        "Retrying after %s (attempt %d)", retry_state.outcome.exception(), retry_state.attempt_number
    ),
)


def handle_tool_failure(tool_name: str, error: Exception) -> str:
    """Return a user-friendly error message for tool failures."""
    if isinstance(error, TimeoutError):
        return f"Tool '{tool_name}' timed out. I'll try an alternative approach."
    if isinstance(error, PermissionError):
        return f"I don't have permission to use '{tool_name}'. Please check the OAuth connection."
    return f"Tool '{tool_name}' encountered an error: {error}. Let me try another way."
