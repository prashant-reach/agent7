"""Consolidated tech-spend visibility across every provider the company pays.

One tool the agent can call to answer "what are we spending on tech":
- AWS        — Cost Explorer (already wired via aws_cost_report; summarized
               here too so one call gives the whole picture)
- Anthropic  — org Cost API, needs an ADMIN key from the API org
               (AGENT7_ANTHROPIC_ADMIN_KEY)
- OpenRouter — credits/usage API; reports the bot's own operational account
               and optionally a second billing account
               (AGENT7_OPENROUTER_BILLING_KEY)
- Gemini     — AI Studio prepaid has NO spend API; reported from configured
               subscriptions/top-ups only
- Flat subscriptions (Claude Code seats etc.) — configured JSON, since
               claude.ai subscriptions have no billing API
               (AGENT7_SUBSCRIPTIONS: [{"name", "usd_per_month", "notes"}])

Providers without credentials configured report as "not_configured" rather
than erroring — the tool always returns whatever picture it CAN see.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC
from typing import Any

import httpx

logger = logging.getLogger(__name__)


async def _anthropic_cost(admin_key: str, days: int) -> dict:
    if not admin_key:
        return {"status": "not_configured",
                "how": "Create an Admin API key in the Anthropic console (org settings) and set AGENT7_ANTHROPIC_ADMIN_KEY."}
    from datetime import datetime, timedelta

    end = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=days)
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                "https://api.anthropic.com/v1/organizations/cost_report",
                headers={"x-api-key": admin_key, "anthropic-version": "2023-06-01"},
                params={"starting_at": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "ending_at": end.strftime("%Y-%m-%dT%H:%M:%SZ")},
            )
            resp.raise_for_status()
            data = resp.json()
        total = 0.0
        for bucket in data.get("data", []):
            for result in bucket.get("results", []):
                try:
                    total += float(result.get("amount", 0))
                except (TypeError, ValueError):
                    pass
        return {"status": "ok", "window_days": days, "api_cost_usd": round(total, 2)}
    except Exception as e:  # noqa: BLE001
        return {"status": "error", "error": str(e)[:200]}


async def _openrouter_credits(key: str, label: str) -> dict:
    if not key:
        return {"status": "not_configured", "account": label}
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            resp = await client.get("https://openrouter.ai/api/v1/credits",
                                    headers={"Authorization": f"Bearer {key}"})
            resp.raise_for_status()
            d = resp.json()["data"]
        return {
            "status": "ok", "account": label,
            "credits_purchased_usd": round(d.get("total_credits", 0), 2),
            "used_usd": round(d.get("total_usage", 0), 2),
            "remaining_usd": round(d.get("total_credits", 0) - d.get("total_usage", 0), 2),
        }
    except Exception as e:  # noqa: BLE001
        return {"status": "error", "account": label, "error": str(e)[:200]}


def register_tech_spend_tool(registry: Any, config: Any) -> None:
    async def tech_spend_report(days: int = 30) -> str:
        days_n = max(1, min(int(days), 90))

        def _aws() -> dict:
            try:
                from datetime import date, timedelta

                import boto3

                end = date.today()
                start = end - timedelta(days=days_n)
                ce = boto3.client("ce", region_name="us-east-1")
                resp = ce.get_cost_and_usage(
                    TimePeriod={"Start": start.isoformat(), "End": end.isoformat()},
                    Granularity="MONTHLY", Metrics=["UnblendedCost"],
                    Filter={"Not": {"Dimensions": {"Key": "RECORD_TYPE",
                                                    "Values": ["Credit", "Refund"]}}},
                )
                gross = sum(float(p["Total"]["UnblendedCost"]["Amount"])
                            for p in resp.get("ResultsByTime", []))
                return {"status": "ok", "gross_usage_usd": round(gross, 2),
                        "note": "fully covered by AWS credits currently; see aws_cost_report for per-service detail"}
            except Exception as e:  # noqa: BLE001
                return {"status": "error", "error": str(e)[:150]}

        admin_key = ""
        if getattr(config, "anthropic_admin_key", None):
            admin_key = config.anthropic_admin_key.get_secret_value()
        billing_or_key = ""
        if getattr(config, "openrouter_billing_key", None):
            billing_or_key = config.openrouter_billing_key.get_secret_value()
        bot_or_key = config.deepseek_api_key.get_secret_value()

        aws_part, anthropic_part, or_bot, or_billing = await asyncio.gather(
            asyncio.to_thread(_aws),
            _anthropic_cost(admin_key, days_n),
            _openrouter_credits(bot_or_key, "agent7 operational (OpenRouter)"),
            _openrouter_credits(billing_or_key, "dana.park@ billing (OpenRouter)")
            if billing_or_key and billing_or_key != bot_or_key
            else asyncio.sleep(0, result={"status": "same_as_operational_or_not_configured"}),
        )

        subscriptions: list[dict] = []
        subs_raw = getattr(config, "subscriptions", "") or ""
        if subs_raw.strip():
            try:
                subscriptions = json.loads(subs_raw)
            except ValueError:
                subscriptions = [{"error": "AGENT7_SUBSCRIPTIONS is not valid JSON"}]
        subs_total = sum(
            float(s.get("usd_per_month", 0)) for s in subscriptions if isinstance(s, dict)
        )

        return str({
            "window_days": days_n,
            "aws": aws_part,
            "anthropic_api": anthropic_part,
            "openrouter": [or_bot, or_billing],
            "gemini": {
                "status": "no_spend_api",
                "note": "AI Studio prepaid credits have no billing API — spend is "
                        "top-ups only. Credits DEPLETED as of 2026-07-08 (embeddings "
                        "degraded) — top up at ai.studio/projects.",
            },
            "flat_subscriptions": {
                "items": subscriptions,
                "total_usd_per_month": round(subs_total, 2),
                "note": "claude.ai subscriptions have no billing API; configured via AGENT7_SUBSCRIPTIONS",
            },
        })

    registry.register_custom_tool(
        name="tech_spend_report",
        description=(
            "Consolidated tech spend across every provider: AWS gross usage, "
            "Anthropic API cost, OpenRouter credits/usage (both accounts), "
            "Gemini status, and flat subscriptions (Claude Code seats). THE "
            "source for 'what are we spending on tech / AI' questions. "
            "Providers without credentials configured report not_configured."
        ),
        input_schema={
            "type": "object",
            "properties": {"days": {"type": "integer", "description": "Window in days (default 30, max 90)"}},
            "required": [],
        },
        handler=tech_spend_report,
    )
    logger.info("Registered tech_spend_report tool")
