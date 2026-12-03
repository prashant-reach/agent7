"""Extract readable text from document bytes (email attachments, Drive files).

Agent 7 could read email BODIES but not attachments (2026-07-23: "fill the
questionnaire Quinn shared" stalled because the questionnaire was a PDF).
Pure-Python parsers (pypdf, python-docx) so nothing needs system libraries.
Unknown/binary types return "" — callers report honestly rather than dump
garbage into the model.
"""

from __future__ import annotations

import csv
import io
import logging

logger = logging.getLogger(__name__)

_MAX_TEXT = 200_000  # cap fed to the model


def extract_text(data: bytes, filename: str = "", mime_type: str = "") -> str:
    name = (filename or "").lower()
    mime = (mime_type or "").lower()

    # Known-binary types have no readable text — don't dump garbage.
    if mime.startswith(("image/", "audio/", "video/")) or name.endswith(
        (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".mp4", ".mov",
         ".mp3", ".wav", ".zip", ".gz", ".tar", ".bin", ".exe")
    ):
        return ""

    try:
        if name.endswith(".pdf") or "pdf" in mime:
            return _pdf(data)
        if name.endswith(".docx") or "wordprocessingml" in mime:
            return _docx(data)
        if name.endswith((".xlsx", ".xlsm")) or "spreadsheetml" in mime:
            return _xlsx(data)
        if name.endswith((".txt", ".md", ".csv", ".tsv", ".json", ".log", ".html", ".xml")) \
                or mime.startswith("text/") or "json" in mime or "xml" in mime:
            return data.decode("utf-8", "replace")[:_MAX_TEXT]
        # Last resort: try UTF-8; if it's mostly binary, give up.
        text = data.decode("utf-8", "replace")
        printable = sum(c.isprintable() or c.isspace() for c in text[:2000])
        if text and printable / max(1, len(text[:2000])) > 0.85:
            return text[:_MAX_TEXT]
    except Exception as e:  # noqa: BLE001
        logger.warning("extract_text failed for %r (%s): %s", filename, mime, e)
    return ""


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001
            continue
    return "\n".join(parts).strip()[:_MAX_TEXT]


def _docx(data: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n".join(parts).strip()[:_MAX_TEXT]


def _xlsx(data: bytes) -> str:
    """Every sheet as a pipe table (first 300 rows each) — enough for the
    model to read numbers, not a full workbook dump."""
    import openpyxl

    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    out: list[str] = []
    for ws in wb.worksheets:
        rows = []
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i >= 300:
                rows.append("| … more rows … |")
                break
            cells = ["" if v is None else str(v).replace("|", "\\|") for v in row]
            if any(cells):
                rows.append("| " + " | ".join(cells) + " |")
        if rows:
            width = max(r.count("|") - 1 for r in rows[:1]) or 1
            body = "\n".join(rows[1:])
            out.append(f"## Sheet: {ws.title}\n{rows[0]}\n|" + "---|" * width + "\n" + body)
    return "\n\n".join(out)[:_MAX_TEXT]


def _csv_preview(data: bytes) -> str:  # kept for potential callers
    text = data.decode("utf-8", "replace")
    rows = list(csv.reader(io.StringIO(text)))
    return "\n".join(", ".join(r) for r in rows[:200])[:_MAX_TEXT]
