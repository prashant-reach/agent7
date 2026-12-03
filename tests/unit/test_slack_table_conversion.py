"""Markdown pipe tables → Slack-friendly code blocks.

Slack renders `| a | b |` tables as a wall of raw pipes (real incident
2026-07-08: an AWS cost breakdown). _convert_md_tables catches tables the
model emits despite the prompt rule and renders aligned monospace instead.
"""

from __future__ import annotations

from agent7.channels.slack_adapter import SlackAdapter

conv = SlackAdapter._convert_md_tables


class TestTableConversion:
    def test_pipe_table_becomes_aligned_code_block(self):
        text = (
            "Here you go:\n"
            "| Service | Cost |\n"
            "|---|---|\n"
            "| ECS | $130.69 |\n"
            "| RDS | $87.54 |\n"
            "Done."
        )
        out = conv(text)
        assert "```" in out
        assert "|---" not in out
        assert "| ECS |" not in out  # no raw pipes left
        block = out.split("```")[1]
        lines = [ln for ln in block.strip().split("\n")]
        assert lines[0].startswith("Service")
        assert "ECS" in lines[1] and "$130.69" in lines[1]
        # columns aligned: 'Cost' column starts at same index in every row
        col = lines[0].index("Cost")
        assert lines[1][col:].startswith("$130.69")
        # surrounding prose preserved
        assert out.startswith("Here you go:")
        assert out.endswith("Done.")

    def test_bold_markers_stripped_inside_cells(self):
        out = conv("| *Service* | *Cost* |\n| ECS | $1 |")
        assert "*Service*" not in out
        assert "Service" in out

    def test_slack_links_and_plain_text_untouched(self):
        text = "See <https://x.com|the doc> for details.\nA | B in prose stays."
        assert conv(text) == text

    def test_single_pipe_line_is_not_a_table(self):
        text = "| just one weird line |"
        assert conv(text) == text

    def test_email_summary_pattern_untouched(self):
        text = "*From:* Jake  |  *Subject:* Q3 Budget Review\nSummary line."
        assert conv(text) == text
