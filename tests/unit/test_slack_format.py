"""Markdown -> Slack mrkdwn normalization + long-message chunking.

Models emit GitHub Markdown (`**bold**`, `## head`, `[x](url)`) which Slack
renders literally (2026-07-23: '**Alex**' shown raw in the MoM). And a
long MoM was hard-truncated instead of threaded.
"""

from __future__ import annotations

from agent7.utils.slack_format import chunk_for_slack, markdown_to_mrkdwn


class TestMarkdownToMrkdwn:
    def test_double_asterisk_bold_becomes_single(self):
        assert markdown_to_mrkdwn("**Alex**: to think") == "*Alex*: to think"

    def test_underscore_bold_becomes_single_asterisk(self):
        assert markdown_to_mrkdwn("__Yashwanth__ shares") == "*Yashwanth* shares"

    def test_headings_become_bold_lines(self):
        assert markdown_to_mrkdwn("## Action Items") == "*Action Items*"
        assert markdown_to_mrkdwn("### Open Questions / Risks") == "*Open Questions / Risks*"

    def test_markdown_links_become_slack_links(self):
        assert (markdown_to_mrkdwn("see [the doc](https://x.com/d)")
                == "see <https://x.com/d|the doc>")

    def test_valid_mrkdwn_is_untouched(self):
        text = "*already bold* and _italic_ and <https://x.com|link>\n- bullet"
        assert markdown_to_mrkdwn(text) == text

    def test_code_blocks_are_protected(self):
        text = "before\n```\n**not bold** in code\n```\nafter **bold**"
        out = markdown_to_mrkdwn(text)
        assert "**not bold** in code" in out  # untouched inside fence
        assert "after *bold*" in out          # converted outside

    def test_plain_text_passes_through(self):
        assert markdown_to_mrkdwn("just a normal sentence.") == "just a normal sentence."


class TestChunkForSlack:
    def test_short_text_is_one_chunk(self):
        assert chunk_for_slack("hello") == ["hello"]

    def test_empty_is_no_chunks(self):
        assert chunk_for_slack("") == []

    def test_long_text_splits_on_blank_lines(self):
        section = "x" * 1500
        text = "\n\n".join([section, section, section])  # ~4500 chars
        chunks = chunk_for_slack(text, limit=3800)
        assert len(chunks) >= 2
        assert all(len(c) <= 3800 for c in chunks)
        # No content lost
        assert sum(c.count("x") for c in chunks) == 4500

    def test_hard_cut_when_no_boundary(self):
        text = "y" * 8000
        chunks = chunk_for_slack(text, limit=3800)
        assert len(chunks) == 3
        assert all(len(c) <= 3800 for c in chunks)
        assert sum(len(c) for c in chunks) == 8000
