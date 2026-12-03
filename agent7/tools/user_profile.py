"""Per-person details Agent 7 uses on their behalf — name, phone, addresses,
company billing info, and anything else a form keeps asking for.

Three ways a detail gets in: the person tells Agent 7 in chat
(``save_my_details``), fills the one-screen Slack form (``details_form``),
or the browser agent learns it mid-task (``remember_detail``). Every browser
task gets the requester's profile injected so orders, bookings and forms are
filled without asking twice. Details stay plain data (not secrets): the
browser model must be able to type them. Logins live in the vault instead.

An ``org`` profile holds shared company facts (registered address, GSTIN,
billing email) that every person's profile inherits.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

ORG_SCOPE = "org"

# Canonical keys, in the order forms usually want them. Free-form keys are
# accepted too ("shirt_size", "frequent_flyer_no"); these just get labels.
PROFILE_FIELDS: dict[str, str] = {
    "full_name": "Full name",
    "phone": "Mobile number",
    "email": "Email",
    "personal_email": "Personal email",
    "date_of_birth": "Date of birth",
    "gender": "Gender (as forms ask)",
    "home_address": "Home / delivery address (with PIN code)",
    "office_address": "Office address (with PIN code)",
    "city": "City",
    "company": "Company name",
    "company_address": "Company registered address",
    "gstin": "Company GSTIN",
    "billing_email": "Billing email",
    "id_proof_type": "ID proof type (e.g. Aadhaar, Passport)",
    "id_proof_last4": "ID proof — last 4 digits only",
    "preferences": "Preferences (diet, seat, sizes …)",
}

# What the Slack form shows (Slack caps a modal at 100 blocks; keep it short).
FORM_FIELDS = [
    "full_name", "phone", "email", "date_of_birth", "home_address",
    "office_address", "company", "gstin", "preferences",
]

# Never store these — cards, CVVs, full government ids, passwords.
_BLOCKED_KEY = re.compile(
    r"(card|cvv|cvc|pin\b|password|passwd|otp|aadha?ar_?(number|no|full)|passport_?(number|no)|pan_?(number|no)\b)",
    re.I,
)
_BLOCKED_VALUE = re.compile(r"\b(?:\d[ -]?){13,19}\b")  # card-number shaped


def normalize_key(key: str) -> str:
    k = re.sub(r"[^a-z0-9]+", "_", (key or "").strip().lower()).strip("_")
    aliases = {
        "name": "full_name", "mobile": "phone", "mobile_number": "phone",
        "phone_number": "phone", "contact": "phone", "address": "home_address",
        "delivery_address": "home_address", "shipping_address": "home_address",
        "work_address": "office_address", "dob": "date_of_birth",
        "birthday": "date_of_birth", "gst": "gstin", "gst_number": "gstin",
        "company_name": "company", "email_id": "email", "email_address": "email",
    }
    return aliases.get(k, k)


def clean_details(details: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    """Normalize keys, drop empties, refuse card/secret-shaped entries.
    Returns (kept, refused_keys)."""
    kept: dict[str, str] = {}
    refused: list[str] = []
    for raw_k, raw_v in (details or {}).items():
        k = normalize_key(str(raw_k))
        v = str(raw_v or "").strip()
        if not k:
            continue
        if not v:
            kept[k] = ""  # explicit clear
            continue
        if _BLOCKED_KEY.search(k) or (_BLOCKED_VALUE.search(v) and "address" not in k):
            refused.append(k)
            continue
        kept[k] = v[:500]
    return kept, refused


def label_for(key: str) -> str:
    return PROFILE_FIELDS.get(key) or key.replace("_", " ").capitalize()


def format_profile(profile: dict[str, str]) -> str:
    if not profile:
        return "(no details saved)"
    ordered = [k for k in PROFILE_FIELDS if k in profile] + sorted(
        k for k in profile if k not in PROFILE_FIELDS
    )
    return "\n".join(f"- {label_for(k)}: {profile[k]}" for k in ordered if profile.get(k))


class UserProfileStore:
    """Merged view: org defaults < identity (Slack name/email) < saved details."""

    def __init__(self, postgres: Any):
        self.postgres = postgres

    async def get(self, slack_id: str, *, merged: bool = True) -> dict[str, str]:
        own = await self.postgres.get_user_details(slack_id) or {}
        if not merged or slack_id == ORG_SCOPE:
            return dict(own)
        out: dict[str, str] = {}
        org = await self.postgres.get_user_details(ORG_SCOPE) or {}
        # Org facts inherit under company_* / gstin / billing_email keys only.
        for k, v in org.items():
            if k.startswith("company") or k in ("gstin", "billing_email", "office_address"):
                out[k] = v
        try:
            ident = await self.postgres.get_user_identity(slack_id) or {}
        except Exception:  # noqa: BLE001
            ident = {}
        if ident.get("real_name"):
            out["full_name"] = ident["real_name"]
        if ident.get("email"):
            out["email"] = ident["email"]
        if ident.get("title"):
            out["job_title"] = ident["title"]
        out.update({k: v for k, v in own.items() if v})
        return out

    async def save(
        self, slack_id: str, details: dict[str, Any]
    ) -> tuple[dict[str, str], list[str]]:
        kept, refused = clean_details(details)
        if kept:
            await self.postgres.upsert_user_details(slack_id, kept)
        return kept, refused

    async def forget(self, slack_id: str, keys: list[str]) -> list[str]:
        norm = [normalize_key(k) for k in keys if k]
        if norm:
            await self.postgres.delete_user_details_fields(slack_id, norm)
        return norm

    async def for_task(self, slack_id: str) -> str:
        """Block appended to a browser task so forms get filled without asking."""
        prof = await self.get(slack_id)
        if not prof:
            return ""
        return (
            "Requester's saved details — use these to fill any form, order, "
            "booking or account field that asks for them; do NOT ask the human "
            "for anything listed here:\n" + format_profile(prof)
        )


async def send_details_form(user_id: str, note: str = "") -> None:
    """DM a button that opens the details modal (handled in slack_adapter)."""
    from agent7.tools.mcp_servers.internal_tools import _get_slack_client

    client = _get_slack_client()
    if client is None:
        raise RuntimeError("Slack client not configured")
    dm = await client.conversations_open(users=[user_id])
    intro = (
        "*Your details for Agent 7*\nName, phone, addresses, company billing info — "
        "used to fill forms, orders and bookings so you're not asked every time. "
        "Never card numbers or passwords."
    )
    if note:
        intro = f"{note}\n\n{intro}"
    await client.chat_postMessage(
        channel=dm["channel"]["id"],
        text="Agent 7: fill in your details (one-screen form).",
        blocks=[
            {"type": "section", "text": {"type": "mrkdwn", "text": intro}},
            {
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "style": "primary",
                        "text": {"type": "plain_text", "text": "Fill in my details"},
                        "action_id": "agent7_edit_profile",
                        "value": user_id,
                    }
                ],
            },
        ],
    )


def build_details_modal(current: dict[str, str]) -> dict:
    """Slack modal view prefilled with what's already saved."""
    blocks: list[dict] = [
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        "Used to fill forms, orders and bookings on your behalf. "
                        "Leave blank what you don't want stored."
                    ),
                }
            ],
        }
    ]
    for key in FORM_FIELDS:
        element: dict = {"type": "plain_text_input", "action_id": "v"}
        if key.endswith("address") or key == "preferences":
            element["multiline"] = True
        if current.get(key):
            element["initial_value"] = current[key][:3000]
        blocks.append(
            {
                "type": "input",
                "block_id": key,
                "optional": True,
                "label": {"type": "plain_text", "text": label_for(key)[:75]},
                "element": element,
            }
        )
    return {
        "type": "modal",
        "callback_id": "agent7_profile_modal",
        "title": {"type": "plain_text", "text": "My details"},
        "submit": {"type": "plain_text", "text": "Save"},
        "close": {"type": "plain_text", "text": "Cancel"},
        "blocks": blocks,
    }


def register_user_profile_tools(registry: Any, store: UserProfileStore) -> None:
    async def save_my_details(user_id: str, details: dict, scope: str = "me") -> str:
        target = ORG_SCOPE if (scope or "").lower() == ORG_SCOPE else user_id
        kept, refused = await store.save(target, details or {})
        parts = []
        if kept:
            who = "the company" if target == ORG_SCOPE else "you"
            parts.append(
                f"Saved for {who}: " + ", ".join(label_for(k) for k in kept if kept[k])
            )
        if refused:
            parts.append(
                "Not stored (never kept): " + ", ".join(refused)
                + " — card numbers, full ID numbers and passwords aren't saved; "
                "logins go in the vault via the secure form."
            )
        return "\n".join(parts) or "Nothing to save."

    async def get_my_details(user_id: str, scope: str = "me") -> str:
        target = ORG_SCOPE if (scope or "").lower() == ORG_SCOPE else user_id
        prof = await store.get(target)
        if not prof:
            return (
                "No details saved yet. Ask them for what's needed, or send the "
                "one-screen form with details_form."
            )
        return format_profile(prof)

    async def forget_my_details(user_id: str, keys: list, scope: str = "me") -> str:
        target = ORG_SCOPE if (scope or "").lower() == ORG_SCOPE else user_id
        gone = await store.forget(target, [str(k) for k in (keys or [])])
        return "Removed: " + ", ".join(label_for(k) for k in gone) if gone else "Nothing removed."

    async def details_form(user_id: str) -> str:
        try:
            await send_details_form(user_id)
        except Exception as e:  # noqa: BLE001
            return f"Couldn't send the form: {e}"
        return "Sent them the details form in DM. Tell them to tap *Fill in my details*."

    registry.register_custom_tool(
        name="save_my_details",
        description=(
            "Save personal details the requester shares so Agent 7 can use them later "
            "(forms, orders, bookings, sign-ups): full_name, phone, email, date_of_birth, "
            "home_address, office_address, city, company, gstin, billing_email, "
            "preferences, or any custom key like shirt_size. Call it whenever someone "
            "states such a detail ('my number is…', 'deliver to…'). scope='org' saves "
            "company-wide facts (registered address, GSTIN) everyone inherits. Never "
            "pass card numbers, full ID numbers or passwords."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "details": {
                    "type": "object",
                    "description": (
                        'Key → value map, e.g. {"phone": "+91 98…", "home_address": "…"}.'
                    ),
                    "additionalProperties": {"type": "string"},
                },
                "scope": {
                    "type": "string",
                    "enum": ["me", "org"],
                    "description": "'me' (default) or 'org' for company-wide facts.",
                },
            },
            "required": ["details"],
        },
        handler=save_my_details,
    )
    registry.register_custom_tool(
        name="get_my_details",
        description=(
            "The requester's saved details (name, phone, addresses, company info) merged "
            "with company defaults. Use before composing anything that needs their "
            "contact/delivery/billing info instead of asking them."
        ),
        input_schema={
            "type": "object",
            "properties": {"scope": {"type": "string", "enum": ["me", "org"]}},
            "required": [],
        },
        handler=get_my_details,
    )
    registry.register_custom_tool(
        name="forget_my_details",
        description="Remove saved detail keys for the requester (or scope='org').",
        input_schema={
            "type": "object",
            "properties": {
                "keys": {"type": "array", "items": {"type": "string"}},
                "scope": {"type": "string", "enum": ["me", "org"]},
            },
            "required": ["keys"],
        },
        handler=forget_my_details,
    )
    registry.register_custom_tool(
        name="details_form",
        description=(
            "DM the requester a one-screen Slack form to fill in / update their details "
            "(name, phone, addresses, company, GSTIN, preferences). Use when they want "
            "to set things up or several details are missing."
        ),
        input_schema={"type": "object", "properties": {}, "required": []},
        handler=details_form,
    )
