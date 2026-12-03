"""Interactive approval UI — Slack Block Kit and WhatsApp interactive buttons."""


def build_slack_approval_blocks(
    approval_id: str, tool_name: str, description: str, details: dict
) -> list[dict]:
    """Build Slack Block Kit blocks for an approval request."""
    detail_lines = "\n".join(f"*{k}:* {v}" for k, v in details.items() if v)

    return [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f":robot_face: *Agent 7 wants to perform an action*\n\n"
                f"*Tool:* `{tool_name}`\n"
                f"*Action:* {description}\n\n"
                f"{detail_lines}",
            },
        },
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Approve"},
                    "style": "primary",
                    "action_id": "agent7_approve",
                    "value": approval_id,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Deny"},
                    "style": "danger",
                    "action_id": "agent7_deny",
                    "value": approval_id,
                },
            ],
        },
    ]
