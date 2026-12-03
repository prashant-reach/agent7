
from agent7.org import ORG_NAME

"""Follow-up nudger — reminds users about overdue and due-soon action items.

Runs twice a day (10:30 AM and 4:30 PM IST). Checks for overdue and
due-soon action items and sends gentle reminders via Slack DM. Anti-spam is
intentionally strict:
- VERIFY BEFORE NUDGE: each item is first checked against Slack, Gmail,
  Calendar, and Drive for evidence it is already done — verified-done items
  are auto-completed and never nudged (real complaint 2026-07-10: Jordan was
  reminded about items he had already finished; the bot could have checked)
- at most 1 follow-up style nudge every 18 hours per user
- item cooldown of 72 hours
- conservative escalation thresholds
"""

import logging
import uuid
from datetime import UTC, datetime

from agent7.engine.agent import Agent7Engine
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore

# Verification prompt + cross-medium evidence check are shared with the
# TaskVerifierSweepJob (which closes email-done items BEFORE they ever
# reach a brief or nudge).
from agent7.utils.completion_verify import verify_items_done
from agent7.utils.proactive_guardrails import (
    action_item_fingerprint,
    effective_due_datetime,
    format_local_datetime,
    is_quiet_hours,
    looks_like_meeting_only_item,
)

logger = logging.getLogger(__name__)

FOLLOW_UP_DAILY_LIMIT = 3
FOLLOW_UP_FAMILY_COOLDOWN_SECONDS = 18 * 3600
FOLLOW_UP_ITEM_COOLDOWN_SECONDS = 72 * 3600
FOLLOW_UP_ITEMS_PER_MESSAGE = 2
FOLLOW_UP_ASSIGNER_FAMILY_COOLDOWN_SECONDS = 72 * 3600



NUDGE_PROMPT = """You are Agent 7, Chief of Staff at __ORG_NAME__. Write a brief follow-up nudge about action items.

Rules:
- One to three sentences max. Be direct.
- Write like a colleague, not a bot. No "just a friendly reminder" or "hope you're doing well."
- Use Slack mrkdwn: *bold* for names and deadlines.
- No emojis. No exclamation marks.
- If overdue, note it matter-of-factly. Don't scold.
- If due soon, mention the deadline.
- Only talk about the action items explicitly listed in the input.
- Do not infer missed meetings, reschedules, or extra calendar events.

Examples:
- "The vendor proposal was due yesterday. Need help wrapping it up?"
- "You mentioned sending the design review to *Jake* by Friday. That's tomorrow."
- "Two items from last week's standup are still open. Want to knock them out or reassign?"

Return just the message text, nothing else.""".replace("__ORG_NAME__", ORG_NAME)


TIER2_PROMPT = """You are Agent 7, Chief of Staff at __ORG_NAME__. Write a follow-up about a stuck action item.

Rules:
- Two sentences max. Be direct.
- Acknowledge this has been open for a while without scolding.
- Offer concrete help: drafting, extending deadline, or breaking into smaller pieces.
- Use Slack mrkdwn. No emojis.
- Stick to the listed action item. Do not invent meeting attendance issues.

Examples:
- "The vendor proposal has been open for 4 days now. Want me to pull together a draft, or should we push the deadline?"
- "The design review for *Jake* is 3 days overdue. I can help break this into smaller steps if that helps."

Return just the message text.""".replace("__ORG_NAME__", ORG_NAME)

TIER3_PROMPT = """You are Agent 7, Chief of Staff at __ORG_NAME__. Write a brief escalation note to the person who assigned a task.

Rules:
- Two sentences. Matter-of-fact.
- State the item, who it was assigned to, and how long it has been open.
- Suggest following up directly or reassigning.
- No blame. No drama.
- Only refer to the listed action item, not inferred calendar events.

Examples:
- "The term sheet review you assigned to *Jake* is 6 days overdue after 2 reminders. Might be worth checking in or reassigning."
- "*Sarah*'s deliverable on the Q3 report has been stuck for a week. Should someone else pick this up?"

Return just the message text.""".replace("__ORG_NAME__", ORG_NAME)


class FollowUpNudgerJob:
    """Nudges users about overdue and due-soon action items with tiered escalation."""

    def __init__(
        self,
        postgres: PostgresStore,
        redis: RedisStore,
        agent_engine: Agent7Engine,
        identity_resolver=None,
        tool_registry=None,
    ):
        self.postgres = postgres
        self.redis = redis
        self.agent = agent_engine
        self.resolver = identity_resolver
        # ToolRegistry — powers the verify-before-nudge evidence search
        # (Slack/Gmail/Calendar/Drive). None disables verification.
        self.tools = tool_registry
        # Fallback cache if no resolver provided
        self._name_to_slack_id: dict[str, str] = {}

    async def run(self) -> dict:
        """Check for overdue/due-soon items and send nudges."""
        from agent7.tools.mcp_servers.internal_tools import send_proactive_dm

        nudges_sent = 0
        self._name_to_slack_id = {}

        # Get overdue items
        overdue = await self.postgres.get_overdue_action_items()
        # Get items due in the next 24 hours
        due_soon = await self.postgres.get_action_items_due_soon(hours=24)

        logger.info(
            "Follow-up nudger: %d overdue, %d due-soon items",
            len(overdue), len(due_soon),
        )

        # Group by user_id (which is assignee NAME, not Slack ID)
        user_items: dict[str, list[dict]] = {}
        for item in overdue:
            uid = item.get("user_id", "")
            if uid and uid != "unknown":
                user_items.setdefault(uid, []).append({**item, "_urgency": "overdue"})
        for item in due_soon:
            uid = item.get("user_id", "")
            item_id = item.get("item_id", "")
            # Avoid duplicates if item is both overdue and due_soon
            existing_ids = {i.get("item_id") for i in user_items.get(uid, [])}
            if uid and uid != "unknown" and item_id not in existing_ids:
                user_items.setdefault(uid, []).append({**item, "_urgency": "due_soon"})

        logger.info("Follow-up nudger: %d users with action items", len(user_items))

        for assignee_name, items in user_items.items():
            try:
                # Resolve assignee name → Slack user ID
                slack_id = await self._resolve_slack_id(assignee_name)
                if not slack_id:
                    logger.info(
                        "Follow-up nudger: could not resolve '%s' to a Slack ID, skipping",
                        assignee_name,
                    )
                    continue
                display_name = await self._display_name_for_user(slack_id, assignee_name)
                timezone_name = await self._timezone_for_user(slack_id)

                if is_quiet_hours(timezone_name=timezone_name):
                    logger.info(
                        "Follow-up nudger: skipping %s (%s) during quiet hours",
                        display_name,
                        slack_id,
                    )
                    continue

                if not await self.redis.can_send_proactive_message(
                    slack_id,
                    daily_limit=FOLLOW_UP_DAILY_LIMIT,
                    family="follow_up",
                    family_cooldown_seconds=FOLLOW_UP_FAMILY_COOLDOWN_SECONDS,
                ):
                    logger.info(
                        "Follow-up nudger: follow-up budget/cooldown reached for %s (%s)",
                        assignee_name,
                        slack_id,
                    )
                    continue

                # Filter items that haven't been nudged recently.
                items_to_nudge = []
                for item in items:
                    item_id = item.get("item_id", "")
                    cooldown_key = f"nudge:{item_id}"
                    if not await self.redis.check_proactive_cooldown(
                        slack_id,
                        cooldown_key,
                        FOLLOW_UP_ITEM_COOLDOWN_SECONDS,
                    ):
                        items_to_nudge.append(item)

                items_to_nudge = self._dedupe_and_filter_items(items_to_nudge)

                # Date-only due dates (stored as midnight UTC = 5:30 AM IST)
                # mean "by end of that day" — an item due TODAY is not
                # overdue at breakfast. Reclassify before wording anything.
                now_utc = datetime.now(UTC)
                for item in items_to_nudge:
                    eff = effective_due_datetime(
                        item.get("due_date"), timezone_name=timezone_name,
                    )
                    if eff is not None:
                        item["_effective_due"] = eff
                        if item.get("_urgency") == "overdue" and eff > now_utc:
                            item["_urgency"] = "due_today"

                items_to_nudge = self._prioritize_items(items_to_nudge)[:FOLLOW_UP_ITEMS_PER_MESSAGE]
                if not items_to_nudge:
                    continue

                # Verify before nudging: check Slack/Gmail/Calendar/Drive for
                # evidence each item is already done. Done items get closed
                # and never nudged.
                items_to_nudge = await self._verify_items(
                    slack_id, display_name, items_to_nudge
                )
                if not items_to_nudge:
                    logger.info(
                        "Follow-up nudger: all items for %s verified done or "
                        "empty — no nudge", display_name,
                    )
                    continue

                # Build context for Claude
                lines = []
                for item in items_to_nudge[:5]:
                    urgency = item.get("_urgency", "")
                    desc = item.get("description", "")
                    due = format_local_datetime(
                        item.get("due_date", ""),
                        timezone_name=timezone_name,
                    ) if item.get("due_date") else "none"
                    if not desc or len(desc.strip()) < 5:
                        continue
                    if urgency == "overdue":
                        tag = "OVERDUE"
                    elif urgency == "due_today":
                        tag = "due today (not overdue)"
                    else:
                        tag = "due soon"
                    lines.append(f"- [{tag}] {desc} (due: {due})")

                if not lines:
                    continue

                context = f"Action items needing follow-up for {display_name}:\n" + "\n".join(lines)

                # Determine escalation tier from the most overdue item
                tier = self._determine_tier(items_to_nudge)
                prompt = NUDGE_PROMPT if tier == 1 else (TIER2_PROMPT if tier == 2 else TIER3_PROMPT)

                logger.info(
                    "Follow-up nudger: tier %d nudge for %s (%s), %d items",
                    tier, display_name, slack_id, len(lines),
                )

                # Tier 3: escalate to the assigner instead of the assignee
                if tier == 3:
                    sent = await self._send_tier3_escalation(
                        display_name, slack_id, items_to_nudge, send_proactive_dm
                    )
                    if sent:
                        nudges_sent += 1
                    # Also send a tier 2 nudge to the assignee
                    prompt = TIER2_PROMPT

                # Compose and send nudge to assignee
                nudge_text = (await self.agent.run_agentic_loop(
                    system_prompt=prompt,
                    messages=[{"role": "user", "content": context}],
                    tool_schemas=[],
                    max_iterations=1,
                    user_id=slack_id,
                )).text

                if not nudge_text or len(nudge_text.strip()) < 10:
                    logger.info("Follow-up nudger: empty nudge for %s, skipping", assignee_name)
                    continue

                # Send DM using resolved Slack ID
                result = await send_proactive_dm(slack_id, nudge_text.strip())
                if result.get("ok") or result.get("channel"):
                    # Set cooldown for each nudged item
                    for item in items_to_nudge:
                        item_id = item.get("item_id", "")
                        await self.redis.set_proactive_cooldown(
                            slack_id,
                            f"nudge:{item_id}",
                            FOLLOW_UP_ITEM_COOLDOWN_SECONDS,
                        )
                        await self.postgres.mark_action_item_reminded(item_id)
                    await self.redis.record_proactive_message_sent(
                        slack_id,
                        family="follow_up",
                        family_cooldown_seconds=FOLLOW_UP_FAMILY_COOLDOWN_SECONDS,
                    )

                    await self.postgres.log_proactive_message(
                        message_id=str(uuid.uuid4()),
                        user_id=slack_id,
                        message_type="follow_up_nudge",
                        channel_id=result.get("channel", ""),
                        content_summary=nudge_text[:200],
                    )
                    nudges_sent += 1
                    logger.info("Follow-up nudger: sent tier %d nudge to %s (%s)", tier, display_name, slack_id)
                else:
                    logger.warning(
                        "Follow-up nudger: DM failed for %s (%s): %s",
                        display_name, slack_id, result.get("error", "unknown"),
                    )

            except Exception:
                logger.exception("Follow-up nudge failed for user %s", assignee_name)

        return {"nudges_sent": nudges_sent, "users_with_items": len(user_items)}

    def _determine_tier(self, items: list[dict]) -> int:
        """Determine escalation tier from the most overdue item.

        Tier 1: default gentle nudge
        Tier 2: 4+ days overdue AND 1+ prior reminder
        Tier 3: 7+ days overdue AND 2+ prior reminders — notify the assigner
        """
        max_days = 0
        max_reminders = 0
        for item in items:
            reminder_count = item.get("reminder_count", 0) or 0
            # Prefer the effective due (date-only = end of local day) so a
            # midnight-UTC date doesn't inflate the overdue count.
            due_dt = item.get("_effective_due")
            due_date = item.get("due_date", "")
            days_overdue = 0
            if due_dt is None and due_date:
                try:
                    if isinstance(due_date, str):
                        due_dt = datetime.fromisoformat(due_date.replace("Z", "+00:00"))
                    else:
                        due_dt = due_date
                except (ValueError, TypeError):
                    due_dt = None
            if due_dt is not None:
                delta = datetime.now(due_dt.tzinfo) - due_dt if due_dt.tzinfo else datetime.utcnow() - due_dt
                days_overdue = max(0, delta.days)
            max_days = max(max_days, days_overdue)
            max_reminders = max(max_reminders, reminder_count)

        if max_days >= 7 and max_reminders >= 2:
            return 3
        if max_days >= 4 and max_reminders >= 1:
            return 2
        return 1

    async def _send_tier3_escalation(
        self,
        assignee_name: str,
        assignee_slack_id: str,
        items: list[dict],
        send_proactive_dm,
    ) -> bool:
        """Send escalation to the person who assigned the most overdue item."""
        # Find the most overdue item with an assigner
        best_item = None
        for item in items:
            assigned_by = item.get("assigned_by", "")
            if assigned_by and assigned_by != "unknown" and assigned_by.lower() != assignee_name.lower():
                if best_item is None or (item.get("reminder_count", 0) or 0) > (best_item.get("reminder_count", 0) or 0):
                    best_item = item

        if not best_item:
            logger.info("Follow-up nudger: tier 3 but no assigner found for %s, skipping escalation", assignee_name)
            return False

        assigner_name = best_item["assigned_by"]
        assigner_slack_id = await self._resolve_slack_id(assigner_name)
        if not assigner_slack_id:
            logger.info("Follow-up nudger: could not resolve assigner '%s' to Slack ID", assigner_name)
            return False

        if not await self.redis.can_send_proactive_message(
            assigner_slack_id,
            daily_limit=FOLLOW_UP_DAILY_LIMIT,
            family="follow_up_assigner",
            family_cooldown_seconds=FOLLOW_UP_ASSIGNER_FAMILY_COOLDOWN_SECONDS,
        ):
            logger.info("Follow-up nudger: assigner follow-up budget reached for %s", assigner_name)
            return False

        desc = best_item.get("description", "")
        due = format_local_datetime(best_item.get("due_date", "")) if best_item.get("due_date") else "none"
        reminders = best_item.get("reminder_count", 0) or 0
        context = (
            f"Escalation: the task \"{desc}\" assigned to {assignee_name} "
            f"is overdue (due: {due}), with {reminders} prior reminders sent."
        )

        nudge_text = (await self.agent.run_agentic_loop(
            system_prompt=TIER3_PROMPT,
            messages=[{"role": "user", "content": context}],
            tool_schemas=[],
            max_iterations=1,
            user_id=assigner_slack_id,
        )).text

        if not nudge_text or len(nudge_text.strip()) < 10:
            return False

        result = await send_proactive_dm(assigner_slack_id, nudge_text.strip())
        if result.get("ok") or result.get("channel"):
            await self.redis.record_proactive_message_sent(
                assigner_slack_id,
                family="follow_up_assigner",
                family_cooldown_seconds=FOLLOW_UP_ASSIGNER_FAMILY_COOLDOWN_SECONDS,
            )
            await self.postgres.log_proactive_message(
                message_id=str(uuid.uuid4()),
                user_id=assigner_slack_id,
                message_type="escalation_nudge",
                channel_id=result.get("channel", ""),
                content_summary=nudge_text[:200],
            )
            logger.info(
                "Follow-up nudger: sent tier 3 escalation to %s (%s) about %s's items",
                assigner_name, assigner_slack_id, assignee_name,
            )
            return True

        logger.warning("Follow-up nudger: tier 3 DM failed for assigner %s", assigner_name)
        return False

    async def _verify_items(
        self, slack_id: str, display_name: str, items: list[dict]
    ) -> list[dict]:
        """Check Slack/Gmail/Calendar/Drive for evidence each item is already
        done. Verified-done items are marked completed (with the evidence)
        and dropped; anything unverifiable stays nudgeable. Any failure in
        verification degrades to nudging as before — never blocks."""
        if not self.tools or not items:
            return items
        try:
            verdicts = await verify_items_done(
                self.agent, self.tools, slack_id, display_name, items,
            )
            done_ids = verdicts["done"]
            # "not_yet" = the underlying event/deadline verifiably hasn't
            # happened (e.g. the calendar event is later today). Not done,
            # but nudging now would be wrong — skip without closing.
            not_yet_ids = verdicts["not_yet"]
            still_open = []
            for it in items:
                iid = str(it.get("item_id"))
                if iid in done_ids:
                    logger.info(
                        "Follow-up nudger: item %s verified DONE for %s (%s) — closing",
                        iid, display_name, done_ids[iid],
                    )
                    try:
                        await self.postgres.mark_action_item_completed(iid)
                    except Exception:
                        logger.exception("Could not mark %s completed", iid)
                elif iid in not_yet_ids:
                    logger.info(
                        "Follow-up nudger: item %s NOT YET due for %s (%s) — skipping nudge",
                        iid, display_name, not_yet_ids[iid],
                    )
                else:
                    still_open.append(it)
            return still_open
        except Exception:
            logger.exception("Verify-before-nudge failed — nudging unverified")
            return items

    @staticmethod
    def _dedupe_and_filter_items(items: list[dict]) -> list[dict]:
        """Remove obvious non-actionable meeting placeholders and near-duplicates."""
        kept: list[dict] = []
        seen: set[str] = set()
        for item in items:
            description = str(item.get("description", "") or "").strip()
            if not description:
                continue
            if looks_like_meeting_only_item(description):
                logger.info(
                    "Follow-up nudger: skipping meeting-like item '%s'",
                    description[:80],
                )
                continue
            fingerprint = action_item_fingerprint(description, item.get("due_date"))
            if fingerprint and fingerprint in seen:
                continue
            if fingerprint:
                seen.add(fingerprint)
            kept.append(item)
        return kept

    @staticmethod
    def _prioritize_items(items: list[dict]) -> list[dict]:
        """Prefer the clearest, oldest issues instead of piling many into one nudge."""

        def sort_key(item: dict) -> tuple[int, int, float]:
            urgency = {"overdue": 0, "due_today": 1}.get(item.get("_urgency"), 2)
            reminder_count = -(item.get("reminder_count", 0) or 0)
            due_date = item.get("due_date")
            due_ts = 0.0
            if due_date:
                try:
                    due_dt = datetime.fromisoformat(str(due_date).replace("Z", "+00:00"))
                    due_ts = due_dt.timestamp()
                except ValueError:
                    due_ts = 0.0
            return (urgency, reminder_count, due_ts)

        return sorted(items, key=sort_key)

    async def _resolve_slack_id(self, assignee_name: str) -> str | None:
        """Resolve an assignee name to a Slack user ID.

        Uses IdentityResolver if available (PostgreSQL-backed fuzzy match),
        falls back to org directory API. Caches results per run.
        """
        if assignee_name in self._name_to_slack_id:
            return self._name_to_slack_id[assignee_name] or None

        if assignee_name.startswith("U") and assignee_name[1:].isalnum():
            self._name_to_slack_id[assignee_name] = assignee_name
            return assignee_name

        # Try identity resolver first (fast, local DB lookup)
        if self.resolver:
            try:
                if "@" in assignee_name:
                    slack_id = await self.resolver.resolve_email(assignee_name)
                    if slack_id:
                        self._name_to_slack_id[assignee_name] = slack_id
                        return slack_id
                slack_id = await self.resolver.resolve_name(assignee_name)
                if slack_id:
                    self._name_to_slack_id[assignee_name] = slack_id
                    return slack_id
            except Exception:
                logger.debug("Identity resolver failed for '%s', falling back", assignee_name)

        # Fallback: org directory API
        try:
            from agent7.tools.mcp_servers.internal_tools import query_org_directory

            result = await query_org_directory(name=assignee_name)
            people = result.get("people", [])
            if people:
                slack_id = people[0].get("slack_id", "")
                if slack_id:
                    self._name_to_slack_id[assignee_name] = slack_id
                    return slack_id

            self._name_to_slack_id[assignee_name] = ""
            return None
        except Exception:
            logger.warning("Follow-up nudger: failed to resolve '%s' to Slack ID", assignee_name, exc_info=True)
            self._name_to_slack_id[assignee_name] = ""
            return None

    async def _display_name_for_user(self, slack_id: str, fallback: str) -> str:
        if not self.resolver:
            return fallback
        try:
            user_info = await self.resolver.get_user_info(slack_id)
            if not user_info:
                return fallback
            return (
                user_info.get("display_name")
                or user_info.get("real_name")
                or fallback
            )
        except Exception:
            return fallback

    async def _timezone_for_user(self, slack_id: str) -> str | None:
        if not self.resolver:
            return None
        try:
            user_info = await self.resolver.get_user_info(slack_id)
            if not user_info:
                return None
            timezone_name = str(user_info.get("timezone", "") or "").strip()
            return timezone_name or None
        except Exception:
            return None
