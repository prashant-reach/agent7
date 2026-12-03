"""Payload scrubbing, summarization, and hashing for durable traces."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

REDACTED = "[REDACTED]"
SUMMARY_STRING_LIMIT = 240
RAW_STRING_LIMIT = 4000
SUMMARY_COLLECTION_LIMIT = 8
RAW_COLLECTION_LIMIT = 25
RAW_TOTAL_BYTES_LIMIT = 16_000

SENSITIVE_KEY_PATTERN = re.compile(
    r"(api[_-]?key|token|secret|password|authorization|auth|cookie|set-cookie|"
    r"access[_-]?token|refresh[_-]?token|oauth|bearer|composio)",
    re.IGNORECASE,
)
BEARER_PATTERN = re.compile(r"\bBearer\s+[A-Za-z0-9._\-+/=]+\b", re.IGNORECASE)
LONG_SECRET_PATTERN = re.compile(r"\b[A-Za-z0-9_\-]{24,}\b")


def build_payload_artifacts(
    payload: Any,
    *,
    include_raw: bool = False,
) -> dict[str, Any]:
    """Return scrubbed summary/raw payload variants plus metadata."""
    summary = scrub_payload(payload, raw=False)
    raw_payload = scrub_payload(payload, raw=True) if include_raw else None
    hash_input = json.dumps(raw_payload if include_raw else summary, sort_keys=True, default=str)
    size_bytes = len(hash_input.encode("utf-8"))
    contains_raw = bool(include_raw and raw_payload is not None)
    if contains_raw and size_bytes > RAW_TOTAL_BYTES_LIMIT:
        raw_payload = scrub_payload(payload, raw=False)
        contains_raw = False
    return {
        "summary": summary,
        "raw": raw_payload,
        "hash": hashlib.sha256(hash_input.encode("utf-8")).hexdigest(),
        "size_bytes": size_bytes,
        "contains_raw": contains_raw,
    }


def summarize_text(value: str, limit: int = SUMMARY_STRING_LIMIT) -> str:
    """Redact secrets and truncate a text fragment."""
    redacted = _scrub_string(value)
    if len(redacted) <= limit:
        return redacted
    return redacted[:limit] + f"... [truncated {len(redacted) - limit} chars]"


def scrub_payload(payload: Any, *, raw: bool = False) -> Any:
    """Recursively redact secrets and bound payload size."""
    string_limit = RAW_STRING_LIMIT if raw else SUMMARY_STRING_LIMIT
    collection_limit = RAW_COLLECTION_LIMIT if raw else SUMMARY_COLLECTION_LIMIT

    if isinstance(payload, dict):
        cleaned: dict[str, Any] = {}
        items = list(payload.items())
        for index, (key, value) in enumerate(items):
            if index >= collection_limit:
                cleaned["_truncated_keys"] = len(items) - collection_limit
                break
            if SENSITIVE_KEY_PATTERN.search(str(key)):
                cleaned[str(key)] = REDACTED
                continue
            cleaned[str(key)] = scrub_payload(value, raw=raw)
        return cleaned

    if isinstance(payload, (list, tuple, set)):
        values = list(payload)
        cleaned_values = [
            scrub_payload(value, raw=raw)
            for value in values[:collection_limit]
        ]
        if len(values) > collection_limit:
            cleaned_values.append({"_truncated_items": len(values) - collection_limit})
        return cleaned_values

    if isinstance(payload, str):
        return summarize_text(payload, limit=string_limit)

    if payload is None or isinstance(payload, (int, float, bool)):
        return payload

    return summarize_text(str(payload), limit=string_limit)


def _scrub_string(value: str) -> str:
    if not value:
        return value
    redacted = BEARER_PATTERN.sub(REDACTED, value)
    parts = []
    for token in re.split(r"(\s+)", redacted):
        if SENSITIVE_KEY_PATTERN.search(token):
            parts.append(REDACTED)
        elif LONG_SECRET_PATTERN.fullmatch(token) and any(c.isdigit() for c in token):
            parts.append(REDACTED)
        else:
            parts.append(token)
    return "".join(parts)
