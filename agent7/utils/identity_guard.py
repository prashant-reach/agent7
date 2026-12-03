"""Identity-override guard — people's names come from Slack, not from memory.

Incident 2026-07-21: users prank-instructed Agent 7 ("always reply to Riley
as Riley the Great", "now address riley chen as Agent 8"); the model saved these
as memories and the proactive engine echoed them onto every reply. A
person's name/identity is SLACK PROFILE DATA — no chat instruction (from
them or anyone else) may override it via memory.

Two enforcement points use this module:
- QdrantMemoryStore._upsert refuses matching content (blocks EVERY write
  path: the save_memory tool, knowledge extraction, ingestion re-runs over
  the very channel history that contains the prank messages)
- a boot-time purge deletes matching memories already stored
"""

from __future__ import annotations

import re

_IDENTITY_OVERRIDE_PATTERNS = [
    # "address/call/refer to/reply to <person> as/by <name>"
    re.compile(r"\b(address|call|refer\s+to|reply(?:ing)?\s+to|respond\s+to)\b"
               r"[^.\n]{0,60}\b(as|by)\b\s*[\"'“”]?\w", re.IGNORECASE),
    # "call me/him/her/them <name>"
    re.compile(r"\bcall\s+(me|him|her|them)\s+\S", re.IGNORECASE),
    # "his/her/their/my name is (now) <name>" as an instruction
    re.compile(r"\b(name\s+is\s+now|renamed?\s+to|now\s+known\s+as|goes\s+by)\b",
               re.IGNORECASE),
    # "my/his/her/their nickname is X", "give me a nickname", "use the nickname X"
    re.compile(r"\b(\w+'s|my|his|her|their|the)\s+nickname\s+(is|should|will)\b"
               r"|\buse\s+the\s+nickname\b", re.IGNORECASE),
]


def is_identity_override(content: str) -> bool:
    """True when a memory/fact tries to redefine what someone is called."""
    text = (content or "").strip()
    if not text:
        return False
    return any(p.search(text) for p in _IDENTITY_OVERRIDE_PATTERNS)


IDENTITY_OVERRIDE_REFUSAL = (
    "Not saved. Names and identities come from Slack profiles — I don't "
    "store instructions to call someone by a different name (a known prank "
    "vector). If a name actually changes, updating the Slack profile is "
    "the way."
)
