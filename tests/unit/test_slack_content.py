"""Slack messages the model could not read (2026-09-16: "it does not
understand pdf/files shared in chat or tables and code blocks")."""

from __future__ import annotations

import io
from unittest.mock import AsyncMock, patch

import pytest

from agent7.channels.slack_content import attachments_text, message_text, render_blocks
from agent7.utils.doc_extract import extract_text

pytestmark = [pytest.mark.asyncio]


class TestBlocks:
    def test_code_block_quote_and_list_render(self):
        blocks = [
            {
                "type": "rich_text",
                "elements": [
                    {
                        "type": "rich_text_section",
                        "elements": [{"type": "text", "text": "Run this:"}],
                    },
                    {
                        "type": "rich_text_preformatted",
                        "elements": [
                            {"type": "text", "text": "curl '"},
                            {"type": "link", "url": "https://api.x/y"},
                            {"type": "text", "text": "' -H 'Accept: json'"},
                        ],
                    },
                    {
                        "type": "rich_text_quote",
                        "elements": [{"type": "text", "text": "as Dana said"}],
                    },
                    {
                        "type": "rich_text_list",
                        "style": "ordered",
                        "elements": [
                            {
                                "type": "rich_text_section",
                                "elements": [{"type": "text", "text": "first"}],
                            },
                            {
                                "type": "rich_text_section",
                                "elements": [{"type": "text", "text": "second"}],
                            },
                        ],
                    },
                ],
            }
        ]
        out = render_blocks(blocks)
        assert "```\ncurl 'https://api.x/y' -H 'Accept: json'\n```" in out
        assert "> as Dana said" in out
        assert "1. first\n2. second" in out

    def test_table_block_becomes_pipe_table(self):
        blocks = [
            {
                "type": "table",
                "rows": [
                    [{"type": "raw_text", "text": "Item"}, {"type": "raw_text", "text": "Owner"}],
                    [
                        {"type": "raw_text", "text": "Fix holdings"},
                        {"type": "raw_text", "text": "Dana"},
                    ],
                    [
                        {
                            "type": "rich_text",
                            "elements": [
                                {
                                    "type": "rich_text_section",
                                    "elements": [{"type": "text", "text": "1D label"}],
                                }
                            ],
                        },
                        {"type": "raw_text", "text": "Riley"},
                    ],
                ],
            }
        ]
        out = render_blocks(blocks)
        assert out.splitlines()[0] == "| Item | Owner |"
        assert "| Fix holdings | Dana |" in out and "| 1D label | Riley |" in out

    def test_message_text_prefers_structured_blocks_else_flat(self):
        ev = {
            "text": "Item Owner Fix holdings Dana",
            "blocks": [
                {
                    "type": "table",
                    "rows": [
                        [{"text": "Item"}, {"text": "Owner"}],
                        [{"text": "Fix"}, {"text": "D"}],
                    ],
                }
            ],
        }
        assert message_text(ev).startswith("| Item | Owner |")
        assert (
            message_text(
                {
                    "text": "plain hello",
                    "blocks": [
                        {
                            "type": "rich_text",
                            "elements": [
                                {
                                    "type": "rich_text_section",
                                    "elements": [{"type": "text", "text": "plain hello"}],
                                }
                            ],
                        }
                    ],
                }
            )
            == "plain hello"
        )
        assert message_text({"text": "no blocks"}) == "no blocks"


class TestAttachments:
    async def test_document_text_and_image_description(self):
        files = [
            {"name": "notes.txt", "mimetype": "text/plain", "url_private_download": "https://f/1"},
            {"name": "shot.png", "mimetype": "image/png", "url_private_download": "https://f/2"},
            {
                "name": "big.pdf",
                "mimetype": "application/pdf",
                "url_private_download": "https://f/3",
            },
        ]

        async def fake_download(url, token, limit):
            return {
                "https://f/1": b"Budget: 42 lakh\nOwner: Riley",
                "https://f/2": b"\x89PNG",
                "https://f/3": None,
            }[url]

        with (
            patch("agent7.channels.slack_content._download", side_effect=fake_download),
            patch(
                "agent7.channels.slack_content.describe_image",
                AsyncMock(return_value="| Plan | Price |\n| Free | 0 |"),
            ),
        ):
            out = await attachments_text(files, "xoxb-t", ["k1"])
        assert "[Attached file: notes.txt]\nBudget: 42 lakh" in out
        assert "[Attached image: shot.png]\n| Plan | Price |" in out
        assert "big.pdf — could not be read" in out

    async def test_image_without_keys_is_noted_not_crashed(self):
        with patch("agent7.channels.slack_content._download", AsyncMock(return_value=b"\x89PNG")):
            out = await attachments_text(
                [{"name": "a.png", "mimetype": "image/png", "url_private": "https://f/a"}], "t", []
            )
        assert "image reading is not configured" in out

    async def test_no_files_is_empty(self):
        assert await attachments_text([], "t", ["k"]) == ""


class TestXlsx:
    def test_workbook_sheets_become_tables(self):
        import openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Q3"
        ws.append(["Vendor", "Amount"])
        ws.append(["Acme", 1200])
        buf = io.BytesIO()
        wb.save(buf)
        out = extract_text(buf.getvalue(), "costs.xlsx", "")
        assert "## Sheet: Q3" in out and "| Vendor | Amount |" in out and "| Acme | 1200 |" in out


class TestRepeatedToolCalls:
    def test_call_key_is_stable_and_arg_sensitive(self):
        from agent7.engine.agent import _tool_call_key

        a = _tool_call_key("slack_fetch_conversation_history", {"channel": "C1", "limit": 50})
        b = _tool_call_key("slack_fetch_conversation_history", {"limit": 50, "channel": "C1"})
        c = _tool_call_key("slack_fetch_conversation_history", {"channel": "C1", "limit": 100})
        assert a == b and a != c
