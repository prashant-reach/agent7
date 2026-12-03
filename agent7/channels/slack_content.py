"""Make everything a person puts in a Slack message readable by the model.

Two gaps people hit (2026-09-16: "it does not understand pdf/files shared
in chat or tables and code blocks"):

- Files: a message with an attachment carried `files`, and the adapter only
  ever read `text` — so a PDF, a spreadsheet or a screenshot was invisible.
  `attachments_text` downloads each file with the bot token, extracts text
  from documents, and has a vision model transcribe images (tables in a
  screenshot, a form, a receipt).
- Blocks: Slack's rich text (code blocks, quotes, lists, tables) is flattened
  or missing in `text`. `render_blocks` turns the `blocks` payload into
  Markdown-ish text with fenced code and pipe tables.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any

import httpx

from agent7.utils.doc_extract import extract_text

logger = logging.getLogger(__name__)

MAX_FILES = 6
MAX_DOC_BYTES = 15 * 1024 * 1024
MAX_IMAGE_BYTES = 6 * 1024 * 1024
MAX_TEXT_PER_FILE = 15_000
VISION_MODEL = "anthropic/claude-sonnet-5"

_VISION_PROMPT = (
    "This image was shared in a work chat. Transcribe it faithfully so a "
    "colleague who cannot see it has everything: every piece of text, numbers, "
    "labels, and any table as a Markdown table (keep columns and rows exact). "
    "If it's a UI screenshot, say what screen it is and what's shown, including "
    "error messages verbatim. End with one line: what this image is about. "
    "No preamble."
)


# ── Blocks → text ────────────────────────────────────────────────────


def _rt_inline(elements: list[dict]) -> str:
    out: list[str] = []
    for el in elements or []:
        t = el.get("type")
        if t == "text":
            s = el.get("text", "")
            style = el.get("style") or {}
            if style.get("code"):
                s = f"`{s}`"
            if style.get("bold"):
                s = f"*{s}*"
            if style.get("strike"):
                s = f"~{s}~"
            out.append(s)
        elif t == "link":
            url, txt = el.get("url", ""), el.get("text")
            out.append(f"{txt} ({url})" if txt and txt != url else url)
        elif t == "user":
            out.append(f"<@{el.get('user_id', '')}>")
        elif t == "channel":
            out.append(f"<#{el.get('channel_id', '')}>")
        elif t == "emoji":
            out.append(f":{el.get('name', '')}:")
        elif t == "broadcast":
            out.append(f"@{el.get('range', 'here')}")
        elif "elements" in el:
            out.append(_rt_inline(el["elements"]))
        elif "text" in el:
            out.append(str(el["text"]))
    return "".join(out)


def _rich_text(block: dict) -> str:
    parts: list[str] = []
    for el in block.get("elements") or []:
        t = el.get("type")
        if t == "rich_text_section":
            parts.append(_rt_inline(el.get("elements") or []))
        elif t == "rich_text_preformatted":
            parts.append("```\n" + _rt_inline(el.get("elements") or []).strip("\n") + "\n```")
        elif t == "rich_text_quote":
            quoted = _rt_inline(el.get("elements") or [])
            parts.append("\n".join(f"> {line}" for line in quoted.splitlines() or [""]))
        elif t == "rich_text_list":
            ordered = el.get("style") == "ordered"
            indent = "  " * int(el.get("indent") or 0)
            lines = []
            for i, item in enumerate(el.get("elements") or [], start=1):
                marker = f"{i}." if ordered else "-"
                lines.append(f"{indent}{marker} {_rt_inline(item.get('elements') or [])}")
            parts.append("\n".join(lines))
    return "\n".join(p for p in parts if p)


def _cell_text(cell: Any) -> str:
    if isinstance(cell, str):
        return cell
    if not isinstance(cell, dict):
        return str(cell or "")
    if cell.get("type") == "rich_text":
        return _rich_text(cell).replace("\n", " ")
    if "text" in cell and isinstance(cell["text"], str):
        return cell["text"]
    if "elements" in cell:
        return _rt_inline(cell["elements"])
    return ""


def _table(block: dict) -> str:
    rows = block.get("rows") or []
    if not rows:
        return ""
    matrix = [[_cell_text(c).strip().replace("|", "\\|") for c in row] for row in rows]
    width = max(len(r) for r in matrix)
    matrix = [r + [""] * (width - len(r)) for r in matrix]
    head, body = matrix[0], matrix[1:]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def render_blocks(blocks: list[dict] | None) -> str:
    """Text for the model from a message's Block Kit payload ('' if nothing)."""
    out: list[str] = []
    for block in blocks or []:
        t = block.get("type")
        if t == "rich_text":
            s = _rich_text(block)
        elif t == "table":
            s = _table(block)
        elif t == "section":
            s = _cell_text(block.get("text") or {})
        elif t == "header":
            s = "# " + _cell_text(block.get("text") or {})
        elif t == "context":
            s = " ".join(_cell_text(e) for e in block.get("elements") or [])
        else:
            s = ""
        if s:
            out.append(s)
    return "\n".join(out).strip()


def message_text(event: dict) -> str:
    """Prefer the rendered blocks when they carry more than the flat text
    (tables never make it into `text`; code fences and lists do, roughly)."""
    flat = (event.get("text") or "").strip()
    rendered = render_blocks(event.get("blocks"))
    if not rendered:
        return flat
    has_structure = "```" in rendered or "\n|" in rendered or rendered.startswith("|")
    if has_structure or len(rendered) > len(flat) + 20:
        return rendered
    return flat


# ── Files → text ─────────────────────────────────────────────────────


async def _download(url: str, token: str, limit: int) -> bytes | None:
    try:
        async with httpx.AsyncClient(timeout=60, follow_redirects=True) as http:
            r = await http.get(url, headers={"Authorization": f"Bearer {token}"})
            r.raise_for_status()
            if len(r.content) > limit:
                return None
            return r.content
    except Exception as e:  # noqa: BLE001
        logger.warning("slack file download failed: %s", e)
        return None


async def describe_image(
    data: bytes, mimetype: str, keys: list[str], model: str = VISION_MODEL
) -> str:
    from agent7.utils.openrouter import openrouter_chat_completion

    b64 = base64.b64encode(data).decode()
    resp = await openrouter_chat_completion(
        keys=keys,
        model=model,
        max_tokens=1500,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _VISION_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{mimetype};base64,{b64}"}},
                ],
            }
        ],
    )
    return (resp.choices[0].message.content or "").strip()


async def attachments_text(
    files: list[dict] | None,
    token: str,
    openrouter_keys: list[str] | None = None,
    vision_model: str = VISION_MODEL,
) -> str:
    """One block per attachment, ready to append to the message text."""
    if not files:
        return ""
    blocks: list[str] = []
    for f in files[:MAX_FILES]:
        name = f.get("name") or f.get("title") or "file"
        mime = (f.get("mimetype") or "").lower()
        url = f.get("url_private_download") or f.get("url_private") or ""
        if not url:
            continue
        is_image = mime.startswith("image/")
        data = await _download(url, token, MAX_IMAGE_BYTES if is_image else MAX_DOC_BYTES)
        if data is None:
            blocks.append(
                f"[Attached file: {name} — could not be read (too large or download failed)]"
            )
            continue
        if is_image:
            if not openrouter_keys:
                blocks.append(f"[Attached image: {name} — image reading is not configured]")
                continue
            try:
                desc = await describe_image(
                    data, mime or "image/png", openrouter_keys, vision_model
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("image description failed for %s: %s", name, e)
                desc = ""
            blocks.append(f"[Attached image: {name}]\n{desc or '(could not read the image)'}")
            continue
        text = await asyncio.to_thread(extract_text, data, name, mime)
        if not text.strip():
            blocks.append(f"[Attached file: {name} ({mime or 'unknown type'}) — no readable text]")
            continue
        clipped = text.strip()
        note = ""
        if len(clipped) > MAX_TEXT_PER_FILE:
            clipped = clipped[:MAX_TEXT_PER_FILE]
            note = f"\n[… truncated; {len(text):,} characters in total]"
        blocks.append(f"[Attached file: {name}]\n{clipped}{note}")
    if len(files) > MAX_FILES:
        blocks.append(f"[{len(files) - MAX_FILES} more attachment(s) not read]")
    return "\n\n".join(blocks)
