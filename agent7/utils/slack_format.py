"""Normalize standard-Markdown that models emit into Slack mrkdwn.

Models reliably produce GitHub-flavored Markdown — `**bold**`, `## Heading`,
`[label](url)` — none of which Slack renders. Slack shows `**Alex**`
literally (real incident 2026-07-23, the Reddit-campaign MoM). This converts
the unambiguously-wrong-for-Slack constructs; it never touches valid mrkdwn
(`*bold*`, `_italic_`, `- bullets`, `<url|label>`, ``` code ```).

Applied at the lowest send level (slack_send_message / send_proactive_dm) so
every outgoing model message is normalized in one place.
"""

from __future__ import annotations

import re

# `**bold**` / `__bold__`  ->  `*bold*`  (Slack bold is single-*)
_BOLD_DBL = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_BOLD_USCORE = re.compile(r"__(.+?)__", re.DOTALL)
# Markdown headings at line start  ->  bold line
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
# `[label](url)`  ->  `<url|label>`  (skip images `![...]`)
_LINK = re.compile(r"(?<!\!)\[([^\]]+)\]\((https?://[^)\s]+)\)")


def markdown_to_mrkdwn(text: str) -> str:
    if not text or ("*" not in text and "#" not in text and "[" not in text
                    and "_" not in text):
        return text or ""

    # Protect fenced code blocks — never rewrite their contents.
    blocks: list[str] = []

    def _stash(m: re.Match) -> str:
        blocks.append(m.group(0))
        return f"\x00{len(blocks) - 1}\x00"

    text = re.sub(r"```.*?```", _stash, text, flags=re.DOTALL)

    text = _BOLD_DBL.sub(r"*\1*", text)
    text = _BOLD_USCORE.sub(r"*\1*", text)
    text = _HEADING.sub(r"*\1*", text)
    text = _LINK.sub(r"<\2|\1>", text)

    for i, block in enumerate(blocks):
        text = text.replace(f"\x00{i}\x00", block)
    return text


def chunk_for_slack(text: str, limit: int = 3800) -> list[str]:
    """Split a long message into Slack-sized pieces on natural boundaries
    (blank lines first, then single newlines, then a hard cut) so a long
    MoM threads across messages instead of being truncated. Slack's per-
    message ceiling is ~4000 chars; 3800 leaves headroom."""
    text = (text or "").strip()
    if len(text) <= limit:
        return [text] if text else []

    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        window = remaining[:limit]
        cut = window.rfind("\n\n")
        if cut < limit // 2:
            cut = window.rfind("\n")
        if cut < limit // 2:
            cut = limit
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks
