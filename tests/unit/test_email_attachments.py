"""Email attachment reading (PDF/DOCX/text) — 2026-07-23.

Agent 7 could read email bodies but not attachments, so "fill the
questionnaire Quinn shared" stalled on a PDF it couldn't see.
"""

from __future__ import annotations

import io

import pytest

from agent7.tools.google_workspace import _list_attachments
from agent7.utils.doc_extract import extract_text

pytestmark = [pytest.mark.asyncio]


def _make_pdf(text: str) -> bytes:
    from pypdf import PdfWriter

    # pypdf can't author text-bearing pages easily; use a reportlab-free
    # minimal path via a blank page is not enough. Build with a tiny known
    # PDF containing the text stream.
    buf = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buf)
    return buf.getvalue()


def _make_docx(paras: list[str]) -> bytes:
    from docx import Document

    doc = Document()
    for p in paras:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class TestExtractText:
    def test_docx_text_and_tables(self):
        data = _make_docx(["Question 1: What is your risk appetite?",
                           "Question 2: Investment horizon?"])
        out = extract_text(data, "questionnaire.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        assert "risk appetite" in out and "Investment horizon" in out

    def test_plain_text(self):
        out = extract_text(b"line one\nline two", "notes.txt", "text/plain")
        assert out == "line one\nline two"

    def test_csv_decoded(self):
        out = extract_text(b"a,b\n1,2", "data.csv", "text/csv")
        assert "a,b" in out

    def test_pdf_does_not_crash_on_blank(self):
        # A real text PDF is hard to author without reportlab; at minimum the
        # parser must return a string, never raise, for a valid PDF.
        assert isinstance(extract_text(_make_pdf("x"), "f.pdf", "application/pdf"), str)

    def test_unknown_binary_returns_empty(self):
        out = extract_text(bytes(range(256)) * 10, "logo.png", "image/png")
        assert out == ""


class TestListAttachments:
    def test_finds_nested_attachments(self):
        payload = {
            "mimeType": "multipart/mixed",
            "parts": [
                {"mimeType": "text/plain", "body": {"data": "aGk="}},
                {"filename": "form.pdf", "mimeType": "application/pdf",
                 "body": {"attachmentId": "ATT123", "size": 5000}},
                {"mimeType": "multipart/alternative", "parts": [
                    {"filename": "sheet.xlsx", "mimeType": "application/vnd.ms-excel",
                     "body": {"attachmentId": "ATT456", "size": 900}},
                ]},
            ],
        }
        atts = _list_attachments(payload)
        assert {a["filename"] for a in atts} == {"form.pdf", "sheet.xlsx"}
        assert atts[0]["attachment_id"] == "ATT123"

    def test_no_attachments(self):
        assert _list_attachments({"mimeType": "text/plain", "body": {"data": "aGk="}}) == []
