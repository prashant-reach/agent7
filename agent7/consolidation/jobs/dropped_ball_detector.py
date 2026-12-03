
from agent7.org import ORG_NAME

"""Dropped ball detector — catches unanswered emails and DMs.

Runs every 2 hours. Scans for inbound emails and DMs that haven't received
a reply within a threshold (48h for emails, 24h for DMs). Nudges the user
to respond or offers to draft a reply.
"""

import logging
import uuid
from datetime import datetime, timedelta

from agent7.engine.agent import Agent7Engine
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore
from agent7.tools.registry import ToolRegistry
from agent7.utils.identity_resolver import IdentityResolver
from agent7.utils.proactive_guardrails import is_quiet_hours

logger = logging.getLogger(__name__)

DROPPED_BALL_DAILY_LIMIT = 3
DROPPED_BALL_FAMILY_COOLDOWN_SECONDS = 20 * 3600
DROPPED_BALL_ITEM_COOLDOWN_SECONDS = 48 * 3600

DROPPED_BALL_PROMPT = """You are Agent 7, Chief of Staff at __ORG_NAME__. Write a brief heads-up about an unanswered message.

Rules:
- One to two sentences max. Be direct.
- Mention the sender and the subject/topic.
- Mention how long it has been waiting.
- Offer to help draft a response.
- No "just a friendly reminder." Be direct, like a colleague.
- Use Slack mrkdwn: *bold* for names. No emojis.

Examples:
- "*Sarah*'s email about the term sheet has been sitting for 2 days. Want me to draft something?"
- "You got a DM from *Jake* about the design mockups yesterday. Seems like it needs a reply."
- "*Investor Relations* sent something about the Q3 deck 3 days ago. Want me to take a look?"

Return just the message text.""".replace("__ORG_NAME__", ORG_NAME)


class DroppedBallDetectorJob:
    """Detects and nudges about unanswered emails and DMs."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        agent_engine: Agent7Engine,
        tool_registry: ToolRegistry,
        identity_resolver: IdentityResolver,
    ):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine
        self.tools = tool_registry
        self.resolver = identity_resolver

    async def run(self) -> dict:
        """Scan for dropped balls and send nudges."""
        from agent7.tools.mcp_servers.internal_tools import send_proactive_dm

        nudges_sent = 0

        # Phase 1: Scan for new unanswered emails
        await self._scan_unanswered_emails()

        # Phase 2: Check for overdue communications
        overdue = await self.postgres.get_overdue_communications(email_hours=48, dm_hours=24)
        logger.info("Dropped ball detector: %d overdue communications", len(overdue))

        for comm in overdue:
            try:
                user_id = comm.get("user_id", "")
                # user_id here should be a Slack ID (set during email scan)
                slack_id = user_id if user_id.startswith("U") else await self.resolver.resolve_name(user_id)
                if not slack_id:
                    continue
                user_info = await self.resolver.get_user_info(slack_id)
                timezone_name = (
                    str(user_info.get("timezone", "") or "").strip()
                    if user_info else None
                ) or None

                if is_quiet_hours(timezone_name=timezone_name):
                    logger.info("Dropped ball: skipping %s during quiet hours", slack_id)
                    continue

                if not await self.redis.can_send_proactive_message(
                    slack_id,
                    daily_limit=DROPPED_BALL_DAILY_LIMIT,
                    family="dropped_ball",
                    family_cooldown_seconds=DROPPED_BALL_FAMILY_COOLDOWN_SECONDS,
                ):
                    continue

                cooldown_key = f"dropped_ball:{comm['comm_id']}"
                if await self.redis.check_proactive_cooldown(
                    slack_id,
                    cooldown_key,
                    DROPPED_BALL_ITEM_COOLDOWN_SECONDS,
                ):
                    continue

                # Compose nudge
                sender = comm.get("sender", "someone")
                subject = comm.get("subject", "")
                snippet = comm.get("snippet", "")
                received = comm.get("received_at", datetime.utcnow())
                hours_ago = int((datetime.utcnow() - received.replace(tzinfo=None)).total_seconds() / 3600)

                context = (
                    f"Unanswered {comm['comm_type']}:\n"
                    f"From: {sender}\n"
                    f"Subject: {subject}\n"
                    f"Preview: {snippet[:200]}\n"
                    f"Received: {hours_ago} hours ago"
                )

                nudge_text = (await self.agent.run_agentic_loop(
                    system_prompt=DROPPED_BALL_PROMPT,
                    messages=[{"role": "user", "content": context}],
                    tool_schemas=[],
                    max_iterations=1,
                    user_id=slack_id,
                )).text

                if not nudge_text or len(nudge_text.strip()) < 10:
                    continue

                result = await send_proactive_dm(slack_id, nudge_text.strip())
                if result.get("ok") or result.get("channel"):
                    await self.redis.set_proactive_cooldown(
                        slack_id,
                        cooldown_key,
                        DROPPED_BALL_ITEM_COOLDOWN_SECONDS,
                    )
                    await self.redis.record_proactive_message_sent(
                        slack_id,
                        family="dropped_ball",
                        family_cooldown_seconds=DROPPED_BALL_FAMILY_COOLDOWN_SECONDS,
                    )
                    await self.postgres.mark_communication_nudged(comm["comm_id"])
                    await self.postgres.log_proactive_message(
                        message_id=str(uuid.uuid4()),
                        user_id=slack_id,
                        message_type="dropped_ball",
                        channel_id=result.get("channel", ""),
                        content_summary=f"Unanswered {comm['comm_type']} from {sender}",
                    )
                    nudges_sent += 1
                    logger.info("Dropped ball detector: nudged %s about %s from %s", slack_id, comm["comm_type"], sender)
                else:
                    logger.warning("Dropped ball detector: DM failed for %s: %s", slack_id, result.get("error"))

            except Exception:
                logger.exception("Dropped ball nudge failed for comm %s", comm.get("comm_id"))

        return {"nudges_sent": nudges_sent}

    async def _scan_unanswered_emails(self) -> None:
        """Scan for inbound emails that need a response but haven't gotten one.

        Uses Composio Gmail tools to find recent inbound emails. Filters out
        automated/newsletter emails and tracks them in the tracked_communications table.
        """
        connected_users = await self._get_gmail_users()
        if not connected_users:
            return

        for user_id in connected_users:
            try:
                # Search for recent inbound emails (last 3 days)
                emails_result = await self.tools.execute_tool(
                    "gmail_fetch_emails",
                    {
                        "query": "is:inbox is:unread newer_than:3d -category:promotions -category:social -category:updates",
                        "max_results": 15,
                    },
                    entity_id=user_id,
                )

                if not emails_result:
                    continue

                emails = emails_result if isinstance(emails_result, list) else (
                    emails_result.get("messages", emails_result.get("data", []))
                    if isinstance(emails_result, dict) else []
                )

                for email in emails[:15]:
                    if not isinstance(email, dict):
                        continue

                    sender = email.get("sender", email.get("from", ""))
                    subject = email.get("subject", "")
                    snippet = email.get("snippet", email.get("preview", ""))
                    message_id = email.get("id", email.get("messageId", ""))

                    if not message_id or not sender:
                        continue

                    # Skip automated emails
                    sender_lower = sender.lower()
                    if any(skip in sender_lower for skip in (
                        "noreply", "no-reply", "notifications", "mailer-daemon",
                        "newsletter", "digest", "automated", "donotreply",
                    )):
                        continue

                    # Extract timestamp
                    date_str = email.get("date", email.get("internalDate", ""))
                    try:
                        if isinstance(date_str, (int, float)):
                            received_at = datetime.utcfromtimestamp(int(date_str) / 1000)
                        elif date_str:
                            received_at = datetime.fromisoformat(date_str.replace("Z", "+00:00")).replace(tzinfo=None)
                        else:
                            received_at = datetime.utcnow() - timedelta(days=1)
                    except (ValueError, TypeError):
                        received_at = datetime.utcnow() - timedelta(days=1)

                    comm_id = f"email:{user_id}:{message_id}"
                    await self.postgres.save_tracked_communication({
                        "comm_id": comm_id,
                        "user_id": user_id,
                        "sender": sender,
                        "comm_type": "email",
                        "subject": subject,
                        "snippet": snippet[:300] if snippet else "",
                        "received_at": received_at,
                    })

            except Exception:
                logger.info("Dropped ball: email scan failed for %s", user_id, exc_info=True)

    async def _get_gmail_users(self) -> list[str]:
        """Get user IDs from the org roster (domain-wide delegation reaches all)."""
        try:
            identities = await self.tools.postgres.get_all_user_identities()
            return [i["slack_id"] for i in identities if i.get("slack_id")]
        except Exception:
            logger.debug("Could not fetch org roster from Postgres")
        return []
