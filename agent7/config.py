"""Configuration loaded from environment variables with Pydantic Settings.

Supports two modes:
- Local: reads from .env file with AGENT7_ prefix
- Railway/PaaS: falls back to auto-injected DATABASE_URL, REDIS_URL, PORT
"""

from __future__ import annotations

import os

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings


def _normalize_database_url(url: str) -> str:
    """Ensure the database URL uses the asyncpg driver scheme.

    Railway/Render/Heroku inject DATABASE_URL as ``postgresql://...``.
    asyncpg requires ``postgresql+asyncpg://...``.
    """
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+asyncpg://", 1)
    return url


class Agent7Config(BaseSettings):
    """All configuration for Agent 7, loaded from env vars prefixed with AGENT7_.

    On platforms like Railway, DATABASE_URL and REDIS_URL are auto-injected
    without the AGENT7_ prefix. The model_validator below picks those up as
    fallbacks so you don't need to duplicate them.
    """

    # Claude API — no longer used anywhere (verified: no call site reads this;
    # only anthropic exception classes are imported for retry logic). Kept as
    # an optional setting for future model routing; empty is fine.
    anthropic_api_key: SecretStr = SecretStr("")

    # DeepSeek (via OpenRouter) — powers the main tool-calling agentic loop
    # (engine/agent.py) and, with the :online suffix, the web_search tool.
    deepseek_api_key: SecretStr = SecretStr("")
    # Second OpenRouter key used as a credit-exhaustion fallback: if the
    # primary key above hits its spend limit / runs out of credits (HTTP
    # 402/403), every OpenRouter call fails over to this one. Empty = no
    # fallback (single-key behavior). See utils/openrouter.py.
    openrouter_api_key_2: SecretStr = SecretStr("")

    # Slack
    slack_bot_token: SecretStr
    slack_app_token: SecretStr
    slack_signing_secret: SecretStr

    # Twilio (WhatsApp)
    twilio_account_sid: SecretStr = SecretStr("")
    twilio_auth_token: SecretStr = SecretStr("")
    twilio_phone_number: str = ""

    # Web search rides the OpenRouter key (deepseek_api_key above) via the
    # :online plugin — see agent7/tools/web_search.py. No separate key.

    # OpenAI — no longer used for embeddings (see gemini_api_key below); left
    # in place only in case something else still references it.
    openai_api_key: SecretStr = SecretStr("")

    # Gemini API (Google AI Studio, not Vertex AI — a plain API key, no GCP
    # project/service-account setup) — used for embeddings (memory storage
    # and retrieval), replacing OpenAI after its embeddings quota ran out.
    gemini_api_key: SecretStr = SecretStr("")

    # Granola (Meeting Notes)
    granola_api_key: SecretStr = SecretStr("")

    # tl;dv (meeting recorder) — API key for polling recorded meetings and
    # transcripts (pay.tldv.io). Polling, not webhooks: agent7 has no public
    # endpoint. Empty disables the tl;dv sync job.
    tldv_api_key: SecretStr = SecretStr("")

    # Google Workspace — service account credentials, as JSON content (not a
    # file path). Passing the JSON directly means this works the same way
    # whether it comes from a local .env value or an AWS Secrets Manager
    # value injected into the container — no file needs to exist on disk.
    # google_admin_email is a Workspace super-admin address the service
    # account impersonates for org-wide Directory reads (the employee roster);
    # it must be one of the accounts the service account is authorized to
    # impersonate via domain-wide delegation.
    google_service_account_json: SecretStr = SecretStr("")
    google_admin_email: str = ""

    # Agent 7's own Workspace mailbox (e.g. agent7@example.com). When set,
    # the email-triage job polls this inbox and triages threads Agent 7 is
    # tagged on. Empty disables inbound email triage.
    agent7_email: str = ""

    # Dedicated Slack channel that receives a condensed MoM after every
    # meeting (e.g. "#meeting-notes"). Empty disables channel posting.
    mom_slack_channel: str = ""

    # When set, every channel MoM is queued and DM'd to this person for
    # approval ("post it" / "drop it") instead of being posted directly.
    mom_approver_email: str = ""

    # Auto-invite: silently add this address to every workspace meeting
    # (any organizer) so the founder has calendar visibility. Meetings whose
    # ONLY in-domain participant is in the comma-separated exempt list are
    # left alone. Empty disables the job.
    auto_invite_email: str = ""
    auto_invite_solo_exempt: str = ""

    # Monday-morning founder scorecard DM goes to this address's Slack.
    scorecard_recipient_email: str = ""

    # --- Browser agent (autonomy plan, Phase 1) ---
    # Real Chromium in-process (Browser Use), persistent profile on EFS so
    # logins survive deploys; a vision model via OpenRouter drives it.
    browser_enabled: bool = True
    browser_model: str = "anthropic/claude-sonnet-5"
    browser_profile_dir: str = "/data/browser/profile"
    browser_headless: bool = True
    # Headless Chromium announces itself as "HeadlessChrome"; several sites
    # (EaseMyTrip: 502 on every request) refuse that UA outright while serving
    # a normal desktop Chrome fine. Present the same Chrome build, non-headless.
    browser_user_agent: str = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/151.0.0.0 Safari/537.36"
    )
    browser_max_steps: int = 60
    browser_task_timeout: int = 900  # seconds
    browser_vault_secret: str = "agent7/browser/logins"

    # The org's email domain — used to tell internal from external
    # participants (external-thread tracking, meeting prep).
    # Set this to your domain to enable those features.
    org_email_domain: str = ""

    # Team trivia is a PRIVATE, motivational 1:1 DM to each person about
    # their own week — never a public channel post. Off by default.
    trivia_enabled: bool = False

    # Channel for major AI/world/economic/funding news. Empty disables it.
    news_slack_channel: str = ""

    # Daily engineering changelog (10 AM IST). Empty channel disables it.
    # Repos: "*" = every non-archived repo in the org with recent pushes
    # (discovered live — Alex widened this from a fixed 5-repo list,
    # 2026-07-22); or a comma-separated list to restrict.
    changelog_slack_channel: str = ""
    changelog_repos: str = "*"

    # Optional GitHub read-only token + org for PR/commit trivia. Empty
    # disables the GitHub angle (the rest of trivia still works).
    github_token: SecretStr = SecretStr("")
    github_org: str = ""

    # Qdrant — self-hosted vector search replacing mem0's semantic search
    # (see agent7/stores/qdrant_store.py). Local default matches the docker
    # network name used in local dev; production points at the deployed
    # Qdrant instance.
    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: SecretStr = SecretStr("")

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # PostgreSQL
    database_url: str = "postgresql+asyncpg://agent7:agent7dev@localhost:5433/agent7"

    # AWS
    aws_region: str = "us-east-1"
    s3_archive_bucket: str = "agent7-memory-archive"

    # Agent behavior — all three are DeepSeek model IDs via OpenRouter now
    # (Anthropic is no longer used anywhere in the agent's own model calls).
    # default_model is what engine/agent.py's main agentic loop
    # unconditionally uses today. complex_model is set to DeepSeek V4 Pro for
    # when complexity-based routing is wired in (see engine/router.py's
    # ModelRouter — its select_model() works and is DeepSeek-backed, but
    # nothing calls it yet, so setting complex_model alone does NOT make
    # complex requests use it). fast_model backs the non-tool-calling
    # classification call sites (router.py, feedback_processor.py,
    # knowledge_extractor.py, slack_adapter.py).
    # Primary is Tencent Hy3's free promo (free ~2 weeks from 2026-07-08;
    # $0/$0, 262k ctx, full tools support). Free variants are per-day
    # rate-limited by OpenRouter, so model_fallbacks chains DeepSeek behind
    # it — a rate-limit, outage, or the promo ending falls through
    # automatically with no code change. Paid hy3 ($0.20/$0.80 per M) is
    # PRICIER than deepseek-v4-flash ($0.09/$0.18), so when the promo ends
    # make deepseek primary again rather than paying for hy3.
    default_model: str = "tencent/hy3:free"
    # Comma-separated OpenRouter fallback chain, tried in order when the
    # primary errors or is rate-limited (OpenRouter `models` routing).
    model_fallbacks: str = "deepseek/deepseek-v4-flash"
    complex_model: str = "deepseek/deepseek-v4-pro"
    # fast_model stays on paid DeepSeek deliberately: it backs tiny, frequent
    # classifier calls (relevance, feedback) that would otherwise eat the
    # free-tier daily quota the main loop needs.
    fast_model: str = "deepseek/deepseek-v4-flash"
    # DeepSeek V4 is a reasoning model; its thinking trace dominates latency.
    # "low" keeps responses snappy (sub-3s target) with light planning; use
    # "medium"/"high" for more deliberation, or "off" to disable reasoning.
    reasoning_effort: str = "low"
    # --- Tech-spend visibility (tools/spend_tools.py) ---
    # Anthropic org ADMIN key (console → org settings → Admin keys) — unlocks
    # the org cost report for the API account on billing@example.com.
    anthropic_admin_key: SecretStr = SecretStr("")
    # OpenRouter key from the BILLING account (dana.park@) if different from
    # the bot's operational key.
    openrouter_billing_key: SecretStr = SecretStr("")
    # Flat subscriptions with no billing API (Claude Code seats etc.):
    # JSON list of {"name", "usd_per_month", "notes"}.
    subscriptions: str = ""
    # Protected Drive folders — JSON mapping folder id -> {"name", "allowed":
    # [emails]}. Files under these folders are readable through Agent 7 ONLY
    # by the named users, and are excluded from org-memory ingestion (which
    # would otherwise leak them to everyone via memory search). Empty = off.
    # See tools/drive_privileges.py.
    protected_folders: str = ""
    max_context_tokens: int = 180_000
    approval_timeout_seconds: int = 300
    rate_limit_per_minute: int = 20
    debug_enabled: bool = True
    debug_admin_slack_user_ids: list[str] = []
    debug_success_sample_rate: float = 0.10
    debug_trace_retention_days: int = 14
    debug_capture_raw_failures: bool = True

    model_config = {"env_prefix": "AGENT7_", "env_file": ".env", "extra": "ignore"}

    @model_validator(mode="after")
    def _apply_paas_fallbacks(self) -> Agent7Config:
        """Pick up platform-injected DATABASE_URL / REDIS_URL when AGENT7_ vars are absent."""
        # Railway, Render, Heroku inject DATABASE_URL without prefix
        paas_db = os.environ.get("DATABASE_URL", "")
        if paas_db and self.database_url == "postgresql+asyncpg://agent7:agent7dev@localhost:5433/agent7":
            self.database_url = _normalize_database_url(paas_db)

        paas_redis = os.environ.get("REDIS_URL", "")
        if paas_redis and self.redis_url == "redis://localhost:6379/0":
            self.redis_url = paas_redis

        # Always normalize the database URL (in case user set AGENT7_DATABASE_URL with wrong scheme)
        self.database_url = _normalize_database_url(self.database_url)

        admin_ids = os.environ.get("AGENT7_DEBUG_ADMIN_SLACK_USER_IDS", "").strip()
        if admin_ids and not self.debug_admin_slack_user_ids:
            self.debug_admin_slack_user_ids = [
                item.strip() for item in admin_ids.split(",") if item.strip()
            ]

        self.debug_success_sample_rate = max(0.0, min(1.0, float(self.debug_success_sample_rate)))
        self.debug_trace_retention_days = max(1, int(self.debug_trace_retention_days))

        return self

    @property
    def openrouter_keys(self) -> list[str]:
        """Ordered OpenRouter API keys — primary first, then the
        credit-exhaustion fallback. Empty entries dropped, duplicates collapsed
        (a copy-pasted identical key_2 would otherwise waste a failover retry on
        the already-exhausted key). Every OpenRouter call site fails over across
        these in order when a key's credits/spend limit are exhausted (see
        utils/openrouter.py)."""
        keys = [
            self.deepseek_api_key.get_secret_value(),
            self.openrouter_api_key_2.get_secret_value(),
        ]
        return list(dict.fromkeys(k for k in keys if k))
