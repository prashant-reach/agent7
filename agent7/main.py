"""Agent 7 — FastAPI application entry point.

Initializes all components, starts the Slack adapter, and exposes
health check + WhatsApp webhook endpoints.

Memory: Qdrant (vector) + PostgreSQL (org model, metadata, jobs)
Engine: DeepSeek (via OpenRouter) agentic tool-calling loop
Tools: native Google Workspace (service account + domain-wide delegation),
       native web search, and internal Slack/directory tools
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from agent7.approval.policy_engine import PolicyEngine
from agent7.channels.email_adapter import EmailAdapter
from agent7.channels.message_bus import MessageBus
from agent7.channels.onboarding import OnboardingManager
from agent7.channels.slack_adapter import SlackAdapter
from agent7.channels.whatsapp_adapter import WhatsAppAdapter
from agent7.config import Agent7Config
from agent7.consolidation.jobs.action_item_extractor import ActionItemExtractorJob
from agent7.consolidation.jobs.calendar_sync import CalendarSyncJob
from agent7.consolidation.jobs.completion_detector import CompletionDetectorJob
from agent7.consolidation.jobs.confidence_recalculation import ConfidenceRecalculationJob
from agent7.consolidation.jobs.debug_trace_cleanup import DebugTraceCleanupJob
from agent7.consolidation.jobs.decay_sweep import DecaySweepJob
from agent7.consolidation.jobs.decision_log import DecisionLogJob
from agent7.consolidation.jobs.document_sync import DocumentSyncJob
from agent7.consolidation.jobs.dropped_ball_detector import DroppedBallDetectorJob
from agent7.consolidation.jobs.email_triage import EmailTriageJob
from agent7.consolidation.jobs.episode_extraction import EpisodeExtractionJob
from agent7.consolidation.jobs.episodic_to_semantic import EpisodicToSemanticJob
from agent7.consolidation.jobs.follow_up_nudger import FollowUpNudgerJob
from agent7.consolidation.jobs.gmail_sync import GmailSyncJob
from agent7.consolidation.jobs.granola_sync import GranolaSyncJob
from agent7.consolidation.jobs.knowledge_extraction import KnowledgeExtractionJob
from agent7.consolidation.jobs.meet_transcript_sync import MeetTranscriptSyncJob
from agent7.consolidation.jobs.meeting_prep import MeetingPrepJob
from agent7.consolidation.jobs.meta_memory_review import MetaMemoryReviewJob
from agent7.consolidation.jobs.morning_briefing import MorningBriefingJob
from agent7.consolidation.jobs.news_monitor import NewsMonitorJob
from agent7.consolidation.jobs.org_model_update import OrgModelUpdateJob
from agent7.consolidation.jobs.pattern_mining import PatternMiningJob
from agent7.consolidation.jobs.post_meeting_followup import PostMeetingFollowupJob
from agent7.consolidation.jobs.predictive_refresh import PredictiveRefreshJob
from agent7.consolidation.jobs.stale_thread_watcher import StaleThreadWatcherJob
from agent7.consolidation.jobs.team_trivia import TeamTriviaJob
from agent7.consolidation.jobs.weekly_digest import WeeklyDigestJob
from agent7.consolidation.scheduler import ConsolidationScheduler
from agent7.engine.agent import Agent7Engine
from agent7.engines.feedback_processor import FeedbackProcessor
from agent7.engines.knowledge_extractor import KnowledgeExtractor
from agent7.engines.proactive_engine import ProactiveEngine
from agent7.engines.user_learning import UserLearningEngine
from agent7.handler import Agent7RequestHandler
from agent7.ingestion.pipeline import IngestionPipeline
from agent7.observability.logging import configure_logging
from agent7.org import AGENT_NAME, install_branding
from agent7.observability.query import DebugQueryService
from agent7.observability.trace import TraceRecorder
from agent7.retrieval.retriever import MemoryRetriever
from agent7.stores.archive_store import ArchiveStore
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.qdrant_memory_store import QdrantMemoryStore
from agent7.stores.qdrant_store import QdrantStore
from agent7.stores.redis_store import RedisStore
from agent7.tools.github_stats import GitHubStats
from agent7.tools.google_workspace import GoogleWorkspaceClient
from agent7.tools.registry import ToolRegistry
from agent7.tools.web_search import WebSearchClient
from agent7.utils.embeddings import EmbeddingService
from agent7.utils.identity_resolver import IdentityResolver

logger = logging.getLogger(__name__)

# Global references for cleanup
_stores: dict = {}
_slack_adapter: SlackAdapter | None = None
_consolidation: ConsolidationScheduler | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle — initialize stores, start Slack, schedule jobs."""
    global _stores, _slack_adapter, _consolidation

    configure_logging()
    logger.info("Starting Agent 7...")
    install_branding()  # no-op unless AGENT7_AGENT_NAME renames the persona

    config = Agent7Config()

    # Export Slack bot token to os.environ so internal_tools.py can read it.
    # Pydantic Settings loads .env into its own fields but doesn't set os.environ.
    _slack_token = config.slack_bot_token.get_secret_value()
    os.environ["AGENT7_SLACK_BOT_TOKEN"] = _slack_token
    logger.info("Exported AGENT7_SLACK_BOT_TOKEN to os.environ (%s...)", _slack_token[:15])

    # Export Granola API key the same way
    _granola_key = config.granola_api_key.get_secret_value()
    if _granola_key:
        os.environ["AGENT7_GRANOLA_API_KEY"] = _granola_key
        logger.info("Exported AGENT7_GRANOLA_API_KEY to os.environ")

    # --- Initialize core stores ---
    redis = RedisStore(config.redis_url)
    postgres = PostgresStore(config.database_url)
    await postgres.connect()
    await postgres.ensure_schema()

    qdrant_store = QdrantStore(
        url=config.qdrant_url,
        api_key=config.qdrant_api_key.get_secret_value() or None,
    )
    # Bounded retry, not an ongoing health-check/reconnect loop: covers the
    # common cold-start race (Qdrant sidecar not yet accepting connections
    # when agent7 starts) without turning this into a background process.
    for attempt, backoff_seconds in enumerate((2, 4, 8), start=1):
        try:
            await qdrant_store.ensure_collections()
            break
        except Exception:
            if attempt == 3:
                logger.exception(
                    "Qdrant still unreachable after startup retries — memory "
                    "storage and retrieval will not work until it recovers. "
                    "Continuing startup in a degraded (no-memory) state, "
                    "matching how retrieval-phase failures degrade elsewhere."
                )
            else:
                logger.warning(
                    "Qdrant unreachable at startup (attempt %d/3), retrying in %ds",
                    attempt,
                    backoff_seconds,
                )
                await asyncio.sleep(backoff_seconds)

    _stores = {"redis": redis, "postgres": postgres, "qdrant": qdrant_store}
    logger.info("Memory backend: Qdrant (semantic search) + Postgres (temporal)")

    # --- Initialize identity resolver (name ↔ Slack ID mapping) ---
    identity_resolver = IdentityResolver(postgres, redis)
    synced = await identity_resolver.sync_from_slack()
    logger.info("Identity resolver: synced %d users from Slack at startup", synced)

    # --- Initialize services ---
    embeddings = EmbeddingService(config.gemini_api_key.get_secret_value(), cache=redis)

    # The one and only memory store: Qdrant (vectors, semantic search) +
    # Postgres (dedup index, temporal). mem0 is fully removed.
    memory_store = QdrantMemoryStore(qdrant_store, embeddings, postgres)

    # Boot purge: delete identity-override prank memories ("call Riley
    # 'Riley the Great'") stored before the write-path guard existed. The guard
    # in QdrantMemoryStore._upsert keeps new ones out.
    from agent7.utils.identity_guard import is_identity_override

    try:
        _purged = await memory_store.purge_matching(is_identity_override)
        if _purged:
            logger.info(
                "Purged %d identity-override memories: %s", len(_purged), "; ".join(_purged[:5])
            )
    except Exception:
        logger.exception("Identity-override memory purge failed")

    policy_engine = PolicyEngine("config/approval_policies.yaml")
    trace_recorder = TraceRecorder(
        postgres=postgres,
        enabled=config.debug_enabled,
        success_sample_rate=config.debug_success_sample_rate,
        capture_raw_failures=config.debug_capture_raw_failures,
    )
    debug_query = DebugQueryService(postgres)
    agent_engine = Agent7Engine(config, policy_engine, trace_recorder=trace_recorder)

    # When the model API dies for BILLING reasons (OpenRouter key limit /
    # credits exhausted — the 2026-07-08 outage), DM the workspace admin
    # once instead of letting every user hit a generic error until a human
    # notices. Cooldown-gated so a storm of failing requests sends ONE ping.
    async def _alert_admin_model_down(detail: str) -> None:
        try:
            if await redis.cache_get("model_credit_alert_sent"):
                return
            await redis.cache_set("model_credit_alert_sent", "1", ttl=6 * 3600)
            admin_email = (config.google_admin_email or "").lower()
            admin_slack = (
                await postgres.find_identity_by_email(admin_email) if admin_email else None
            )
            if not admin_slack:
                logger.error("Model credits exhausted and no admin Slack identity to alert")
                return
            from agent7.tools.mcp_servers.internal_tools import send_proactive_dm

            await send_proactive_dm(
                admin_slack,
                ":rotating_light: *My model API credits are exhausted* — every request is "
                "failing right now.\n"
                f"Provider error: `{detail[:300]}`\n"
                "Fix: top up credits / raise the key limit at "
                "<https://openrouter.ai/settings/keys|OpenRouter → Keys>. "
                "I'll recover automatically on the next message — no redeploy needed.",
            )
            logger.warning("Sent model-credits-exhausted alert to admin %s", admin_slack)
        except Exception:
            logger.exception("Failed to alert admin about model credit exhaustion")

    agent_engine.on_model_unavailable = _alert_admin_model_down

    # Native Google Workspace access via a domain-wide-delegated service
    # account — impersonates any employee on demand (org-wide Gmail/Calendar/
    # Drive/Sheets/Docs/Directory), no per-user OAuth. Empty/invalid JSON
    # leaves the client unavailable; tools then return a clear error at call
    # time rather than crashing startup.
    google_sa_json = config.google_service_account_json.get_secret_value()
    google_service_account_info = None
    if google_sa_json:
        try:
            google_service_account_info = json.loads(google_sa_json)
        except ValueError:
            logger.warning(
                "AGENT7_GOOGLE_SERVICE_ACCOUNT_JSON is not valid JSON — "
                "Google Workspace tools and Drive sync will be disabled this run"
            )

    google_client = GoogleWorkspaceClient(
        google_service_account_info or {},
        admin_email=config.google_admin_email,
        agent_email=config.agent7_email,
    )
    # Web search rides the existing OpenRouter key via the :online plugin —
    # no separate search account/key needed.
    web_search_client = WebSearchClient(config.openrouter_keys, cache=redis)
    from agent7.tools.drive_privileges import DrivePrivilegeGuard

    privilege_guard = DrivePrivilegeGuard(config.protected_folders)
    # One GitHubStats instance shared by the agent's github_* tools and the
    # trivia job.
    github_stats = GitHubStats(
        config.github_token.get_secret_value(),
        org=config.github_org,
    )
    tool_registry = ToolRegistry(
        google_client,
        web_search_client,
        postgres,
        privilege_guard=privilege_guard,
        github_stats=github_stats,
    )
    # Consolidated tech-spend tool needs config (provider keys) — registered
    # here rather than inside initialize() so the registry stays config-free.
    from agent7.tools.spend_tools import register_tech_spend_tool

    register_tech_spend_tool(tool_registry, config)
    # Store-management tools (memories / decisions / action-item updates)
    # need the memory store — registered here, like the spend tool, so the
    # registry itself stays dependency-light.
    from agent7.tools.memory_tools import register_memory_tools

    register_memory_tools(tool_registry, memory_store, postgres)
    # MoM approval loop — "post it"/"drop it" in the approver's DM.
    from agent7.tools.mom_approval import register_mom_approval_tools

    register_mom_approval_tools(
        tool_registry,
        redis,
        postgres,
        config.mom_approver_email,
    )
    # Browser agent (autonomy plan Phase 1): a real Chromium Agent 7 can
    # drive to finish goals on websites, with human handoff via Slack.
    # Personal details (name/phone/addresses/company) used on each person's
    # behalf — chat tools + Slack form; injected into every browser task.
    from agent7.tools.user_profile import UserProfileStore, register_user_profile_tools

    profile_store = UserProfileStore(postgres)
    register_user_profile_tools(tool_registry, profile_store)
    # "acme hq" / landmark / Maps link → full address (+ remembered).
    from agent7.tools.address_resolver import AddressResolver, register_address_tools

    register_address_tools(
        tool_registry, AddressResolver(web_search=web_search_client), profile_store
    )

    browser_runner = None
    browser_vault = None
    if config.browser_enabled:
        from agent7.consolidation.jobs.browser_watch import register_browser_watch_tools
        from agent7.tools.browser_agent import BrowserGoalRunner, register_browser_tools
        from agent7.tools.browser_vault import BrowserVault

        browser_vault = BrowserVault(config.browser_vault_secret)
        browser_runner = BrowserGoalRunner(
            config,
            redis,
            postgres,
            browser_vault,
            agent_engine=agent_engine,
            profiles=profile_store,
        )
        register_browser_tools(tool_registry, browser_runner, postgres)
        register_browser_watch_tools(tool_registry, postgres)

        # Boot self-check (background): prove this container can launch
        # Chromium against the persistent profile, so a broken image or
        # mount shows up in the boot log — not in a user's first task.
        async def _browser_self_check() -> None:
            try:
                from playwright.async_api import async_playwright

                from agent7.tools.browser_agent import clear_stale_profile_locks

                os.makedirs(config.browser_profile_dir, exist_ok=True)
                clear_stale_profile_locks(config.browser_profile_dir)
                async with async_playwright() as p:
                    ctx = await p.chromium.launch_persistent_context(
                        config.browser_profile_dir,
                        headless=True,
                        args=["--disable-dev-shm-usage", "--no-sandbox"],
                    )
                    page = await ctx.new_page()
                    await page.goto("about:blank")
                    version = ctx.browser.version if ctx.browser else "?"
                    await ctx.close()
                logger.info(
                    "Browser self-check OK (Chromium %s, profile %s)",
                    version,
                    config.browser_profile_dir,
                )
            except Exception:
                logger.exception("Browser self-check FAILED — browser tasks will not work")

        asyncio.create_task(_browser_self_check())
    await tool_registry.initialize()
    agent_engine.tool_registry = tool_registry

    retriever = MemoryRetriever.create(
        qdrant_store,
        postgres,
        embeddings,
        trace_recorder=trace_recorder,
    )

    feedback_processor = FeedbackProcessor(config.openrouter_keys, config.fast_model, embeddings)
    knowledge_extractor = KnowledgeExtractor(
        config.openrouter_keys,
        config.default_model,
        embeddings,
        postgres,
        memory_store=memory_store,
    )
    proactive_engine = ProactiveEngine(redis, postgres, memory_store=memory_store)
    user_learning = UserLearningEngine(postgres, redis, memory_store=memory_store)

    handler = Agent7RequestHandler(
        config=config,
        agent_engine=agent_engine,
        redis=redis,
        postgres=postgres,
        embeddings=embeddings,
        retriever=retriever,
        feedback_processor=feedback_processor,
        knowledge_extractor=knowledge_extractor,
        proactive_engine=proactive_engine,
        user_learning=user_learning,
        tool_registry=tool_registry,
        memory_store=memory_store,
        trace_recorder=trace_recorder,
    )

    message_bus = MessageBus(handler, redis)

    # Wire human approval flow into tool execution
    tool_registry.set_approval_handler(message_bus.request_approval)

    # Inbound email triage — routes threads sent to agent7@… through the same
    # pipeline as Slack (see the email_triage job registered below).
    email_adapter = EmailAdapter(
        google_client=google_client,
        message_bus=message_bus,
        postgres=postgres,
        agent_email=config.agent7_email,
    )

    # Store on app state for route access
    app.state.message_bus = message_bus
    app.state.config = config

    # --- Initialize onboarding manager ---
    onboarding = OnboardingManager(redis=redis)
    app.state.onboarding = onboarding
    app.state.tool_registry = tool_registry

    # --- Initialize ingestion pipeline ---
    ingestion_pipeline = IngestionPipeline(
        None,
        postgres,
        embeddings,
        memory_store=memory_store,
    )

    # --- Start Slack adapter ---
    _slack_adapter = SlackAdapter(
        bot_token=config.slack_bot_token.get_secret_value(),
        app_token=config.slack_app_token.get_secret_value(),
        message_bus=message_bus,
        onboarding=onboarding,
        ingestion_pipeline=ingestion_pipeline,
        redis=redis,
        openrouter_keys=config.openrouter_keys,
        fast_model=config.fast_model,
        trace_recorder=trace_recorder,
        debug_query_service=debug_query,
    )
    asyncio.create_task(_slack_adapter.start())

    # --- Start WhatsApp adapter (if configured) ---
    if config.twilio_account_sid.get_secret_value():
        whatsapp = WhatsAppAdapter(
            account_sid=config.twilio_account_sid.get_secret_value(),
            auth_token=config.twilio_auth_token.get_secret_value(),
            phone_number=config.twilio_phone_number,
            message_bus=message_bus,
        )
        app.include_router(whatsapp.router)

    # --- Start consolidation scheduler (background memory jobs) ---
    archive = ArchiveStore(config.s3_archive_bucket, config.aws_region)
    await archive.validate()
    _consolidation = ConsolidationScheduler(redis, postgres, trace_recorder=trace_recorder)

    # Every 5 min — extract episodic memories from closed sessions
    episode_extraction = EpisodeExtractionJob(
        redis, postgres, knowledge_extractor, memory_store=memory_store
    )
    _consolidation.register_job(
        "episode_extraction", "*/5 * * * *", episode_extraction.run, timeout_seconds=120
    )

    debug_trace_cleanup = DebugTraceCleanupJob(
        postgres=postgres,
        retention_days=config.debug_trace_retention_days,
    )
    _consolidation.register_job(
        "debug_trace_cleanup", "0 1 * * *", debug_trace_cleanup.run, timeout_seconds=120
    )

    # Every 15 min — reinforce semantic facts from recurring episode topics
    knowledge_extraction_job = KnowledgeExtractionJob(
        postgres, knowledge_extractor, memory_store=memory_store
    )
    _consolidation.register_job(
        "knowledge_extraction", "*/15 * * * *", knowledge_extraction_job.run, timeout_seconds=180
    )

    # Daily 2 AM — recalculate all semantic fact confidence scores
    confidence_recalc = ConfidenceRecalculationJob(postgres, memory_store=memory_store)
    _consolidation.register_job(
        "confidence_recalculation", "0 2 * * *", confidence_recalc.run, timeout_seconds=300
    )

    # Daily 3 AM — apply Ebbinghaus decay, GC dead memories to S3.
    # Deliberately NOT passed the mem0-compatible memory_store: its own
    # "if self.mem0.is_available: pass" branch assumed mem0's TTL/expiration
    # handled episodic cleanup automatically — with a real Mem0Store that
    # branch is a correct no-op, but with memory_store it would silently
    # skip the job's actual (already-built) native Qdrant sweep below.
    decay_sweep = DecaySweepJob(postgres, archive, qdrant=qdrant_store)
    _consolidation.register_job("decay_sweep", "0 3 * * *", decay_sweep.run, timeout_seconds=300)

    # Daily 4 AM — mine temporal and co-occurrence patterns
    pattern_mining = PatternMiningJob(postgres)
    _consolidation.register_job(
        "pattern_mining", "0 4 * * *", pattern_mining.run, timeout_seconds=300
    )

    # Weekly Sun 5 AM — promote recurring observations to semantic facts
    episodic_to_semantic = EpisodicToSemanticJob(postgres, embeddings, memory_store=memory_store)
    _consolidation.register_job(
        "episodic_to_semantic", "0 5 * * 0", episodic_to_semantic.run, timeout_seconds=600
    )

    # Weekly Sun 6 AM — update knowledge gaps, uncertainties, failure patterns
    meta_review = MetaMemoryReviewJob(postgres, memory_store=memory_store)
    _consolidation.register_job(
        "meta_memory_review", "0 6 * * 0", meta_review.run, timeout_seconds=300
    )

    # Weekly Mon 7 AM — refresh predictions, pre-compute triggers
    predictive_refresh = PredictiveRefreshJob(postgres, redis)
    _consolidation.register_job(
        "predictive_refresh", "0 7 * * 1", predictive_refresh.run, timeout_seconds=300
    )

    # Weekly Sun 1 AM — update team structures, expertise mapping
    org_update = OrgModelUpdateJob(postgres, memory_store=memory_store)
    _consolidation.register_job(
        "org_model_update", "0 1 * * 0", org_update.run, timeout_seconds=300
    )

    # Every 6 hours — sync documents from Drive, Slack history, Notion, Confluence.
    # google_service_account_info was loaded above (used for the native
    # Google Workspace client too).
    doc_sync = DocumentSyncJob(
        pipeline=ingestion_pipeline,
        postgres=postgres,
        redis=redis,
        slack_bot_token=config.slack_bot_token.get_secret_value(),
        google_service_account_info=google_service_account_info,
        privilege_guard=privilege_guard,
    )
    _consolidation.register_job("document_sync", "0 */6 * * *", doc_sync.run, timeout_seconds=600)

    # --- Proactive Chief of Staff Jobs ---

    # Every 30 min — ingest Granola meeting notes, extract action items
    granola_sync = GranolaSyncJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        memory_store=memory_store,
    )
    _consolidation.register_job(
        "granola_sync", "*/30 * * * *", granola_sync.run, timeout_seconds=300
    )

    # Browser watches ("tell me when the price drops") — every 15 min; the
    # Saved details reach every prompt ("use them; never ask for these").
    handler.profile_store = profile_store
    # Slack adapter also needs the vault for the login-capture modal.
    if browser_runner is not None:
        from agent7.consolidation.jobs.browser_watch import BrowserWatchJob

        _slack_adapter.browser_vault = browser_vault
        _slack_adapter.profile_store = profile_store
        browser_watch = BrowserWatchJob(postgres, redis, agent_engine, browser_runner)
        _consolidation.register_job(
            "browser_watch", "*/15 * * * *", browser_watch.run, timeout_seconds=900
        )

    # Every 10 min — tl;dv recordings → MoM in #meeting-notes + org context
    from agent7.consolidation.jobs.tldv_sync import TldvSyncJob
    from agent7.tools.tldv_client import TldvClient

    tldv_sync = TldvSyncJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        tldv_client=TldvClient(config.tldv_api_key.get_secret_value()),
        memory_store=memory_store,
        mom_slack_channel=config.mom_slack_channel,
        mom_approver_email=config.mom_approver_email,
    )
    _consolidation.register_job("tldv_sync", "*/10 * * * *", tldv_sync.run, timeout_seconds=300)

    # 3x daily (8:00/13:00/18:00 IST) — cross-medium sweep that closes
    # action items completed over email/calendar/drive/slack; first pass
    # runs before the 9:00 nudger and 9:30 brief so neither sees done work.
    from agent7.consolidation.jobs.task_verifier import TaskVerifierSweepJob

    task_verifier = TaskVerifierSweepJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        tool_registry=tool_registry,
        identity_resolver=identity_resolver,
    )
    _consolidation.register_job(
        "task_verifier_sweep",
        "30 2,7,12 * * *",
        task_verifier.run,
        timeout_seconds=600,
    )

    # Monday 9:00 IST — one DM to the founder with the company pulse
    # (shipped / decisions / follow-through / meetings / spend / week ahead).
    # NOTE: APScheduler day_of_week 0=Monday.
    from agent7.consolidation.jobs.founder_scorecard import FounderScorecardJob

    founder_scorecard = FounderScorecardJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        tool_registry=tool_registry,
        github_stats=github_stats,
        tldv_client=tldv_sync.tldv,
        recipient_email=config.scorecard_recipient_email,
    )
    _consolidation.register_job(
        "founder_scorecard",
        "30 3 * * 0",
        founder_scorecard.run,
        timeout_seconds=300,
    )

    # Weekday 10:15 IST — external-thread tracker: who owes whom a reply
    # with people OUTSIDE the company (waiting-on-us nudges, gone-quiet bumps).
    from agent7.consolidation.jobs.external_threads import ExternalThreadsJob

    external_threads = ExternalThreadsJob(
        postgres=postgres,
        redis=redis,
        google_client=google_client,
        domain=config.org_email_domain,
        bot_email=config.agent7_email,
    )
    _consolidation.register_job(
        "external_threads",
        "45 4 * * 0-4",
        external_threads.run,
        timeout_seconds=600,
    )

    # Every 30 min — add the founder's address to every real meeting invite
    # (except solo-exempt participants' external calls).
    from agent7.consolidation.jobs.calendar_auto_invite import CalendarAutoInviteJob

    calendar_auto_invite = CalendarAutoInviteJob(
        postgres=postgres,
        redis=redis,
        google_client=google_client,
        invite_email=config.auto_invite_email,
        solo_exempt=config.auto_invite_solo_exempt,
        bot_email=config.agent7_email,
    )
    _consolidation.register_job(
        "calendar_auto_invite",
        "*/30 * * * *",
        calendar_auto_invite.run,
        timeout_seconds=300,
    )

    # Every 30 min — sync Google Meet transcripts from Drive
    meet_transcript_sync = MeetTranscriptSyncJob(
        postgres=postgres,
        redis=redis,
        tool_registry=tool_registry,
        agent_engine=agent_engine,
        memory_store=memory_store,
    )
    _consolidation.register_job(
        "meet_transcript_sync", "*/30 * * * *", meet_transcript_sync.run, timeout_seconds=300
    )

    # Every 2h — sync Gmail for all connected users
    gmail_sync = GmailSyncJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        tool_registry=tool_registry,
        memory_store=memory_store,
    )
    _consolidation.register_job("gmail_sync", "0 */2 * * *", gmail_sync.run, timeout_seconds=300)

    # Every 30 min — sync Google Calendar for all connected users (frequent to catch event changes)
    calendar_sync = CalendarSyncJob(
        postgres=postgres,
        redis=redis,
        tool_registry=tool_registry,
        memory_store=memory_store,
    )
    _consolidation.register_job(
        "calendar_sync", "*/30 * * * *", calendar_sync.run, timeout_seconds=300
    )

    # Every 10 min — extract action items from recent episodic memories
    action_item_extractor = ActionItemExtractorJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
    )
    _consolidation.register_job(
        "action_item_extractor", "*/10 * * * *", action_item_extractor.run, timeout_seconds=120
    )

    # Every 3 min — triage new email in Agent 7's own inbox (agent7@…). No-op
    # unless AGENT7_AGENT7_EMAIL is set and the Google client is available.
    email_triage = EmailTriageJob(
        google_client=google_client,
        adapter=email_adapter,
        redis=redis,
        agent_email=config.agent7_email,
    )
    _consolidation.register_job(
        "email_triage", "*/3 * * * *", email_triage.run, timeout_seconds=180
    )

    # Mon–Fri 9:30 AM IST (4:00 UTC) — daily brief DM: today's meetings,
    # important unread email, this week's goals, follow-through. Weekdays only.
    # NOTE: APScheduler from_crontab indexes day-of-week 0=Mon..6=Sun (NOT the
    # standard cron 0=Sun), so "0-4" is Mon–Fri.
    morning_briefing = MorningBriefingJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        tool_registry=tool_registry,
        memory_store=memory_store,
    )
    _consolidation.register_job(
        "morning_briefing", "0 4 * * 0-4", morning_briefing.run, timeout_seconds=300
    )

    # Team trivia — Wed & Fri 11:30 AM IST (6:00 UTC). No-op unless a channel
    # is configured. GitHub angle only if a token is set (github_stats was
    # constructed with the tool registry above).
    # NOTE: from_crontab day-of-week is 0=Mon, so "2,4" = Wed & Fri.
    team_trivia = TeamTriviaJob(
        postgres=postgres,
        agent_engine=agent_engine,
        tool_registry=tool_registry,
        redis=redis,
        enabled=config.trivia_enabled,
        github_stats=github_stats,
    )
    _consolidation.register_job("team_trivia", "0 6 * * 2,4", team_trivia.run, timeout_seconds=180)

    # News monitor — every 3 hours, 8 AM–8 PM IST. Posts only genuinely major
    # AI/economy/funding events. No-op unless a channel is configured.
    news_monitor = NewsMonitorJob(
        web_search=web_search_client,
        agent_engine=agent_engine,
        tool_registry=tool_registry,
        redis=redis,
        channel=config.news_slack_channel,
    )
    _consolidation.register_job(
        "news_monitor", "0 3,6,9,12,15 * * *", news_monitor.run, timeout_seconds=240
    )

    # Daily engineering changelog — 10 AM IST (4:30 UTC). Per-repo 24h PR
    # digest to #engineering. No-op unless a channel is configured.
    from agent7.consolidation.jobs.changelog import ChangelogJob

    changelog = ChangelogJob(
        github=github_stats,
        agent_engine=agent_engine,
        tool_registry=tool_registry,
        channel=config.changelog_slack_channel,
        repos=[r.strip() for r in config.changelog_repos.split(",") if r.strip()],
    )
    _consolidation.register_job("changelog", "30 4 * * *", changelog.run, timeout_seconds=300)

    # Every 2h — nudge about overdue/due-soon action items (with tiered escalation)
    # Twice a day (10:30 AM and 4:30 PM IST) — reminders shouldn't hound
    # people, and every item is verified against Slack/Gmail/Calendar/Drive
    # before anyone gets pinged.
    follow_up_nudger = FollowUpNudgerJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        identity_resolver=identity_resolver,
        tool_registry=tool_registry,
    )
    # 9:00 AM run is deliberately BEFORE the 9:30 brief: verification closes
    # already-done items so the brief's follow-through section never lists
    # finished work.
    _consolidation.register_job(
        "follow_up_nudger", "30 3,11 * * *", follow_up_nudger.run, timeout_seconds=420
    )

    # Every 5 min — send meeting prep DM 15 min before meetings
    meeting_prep = MeetingPrepJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        tool_registry=tool_registry,
        memory_store=memory_store,
    )
    _consolidation.register_job(
        "meeting_prep", "*/5 * * * *", meeting_prep.run, timeout_seconds=120
    )

    # Fridays 5 PM IST (11:30 UTC) — weekly digest DM
    weekly_digest = WeeklyDigestJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        tool_registry=tool_registry,
        memory_store=memory_store,
    )
    _consolidation.register_job(
        "weekly_digest", "30 11 * * 5", weekly_digest.run, timeout_seconds=300
    )

    # Every 4h — nudge stale Slack threads with unanswered questions
    stale_thread_watcher = StaleThreadWatcherJob(
        postgres=postgres,
        redis=redis,
    )
    _consolidation.register_job(
        "stale_thread_watcher", "0 */4 * * *", stale_thread_watcher.run, timeout_seconds=180
    )

    # --- Super Employee Jobs ---

    # Every hour — re-sync Slack workspace users into identity resolver
    async def _identity_sync():
        count = await identity_resolver.sync_from_slack()
        return {"users_synced": count}

    _consolidation.register_job("identity_sync", "0 * * * *", _identity_sync, timeout_seconds=120)

    # Every 10 min — auto-detect completed action items from conversations
    completion_detector = CompletionDetectorJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        identity_resolver=identity_resolver,
    )
    _consolidation.register_job(
        "completion_detector", "*/10 * * * *", completion_detector.run, timeout_seconds=180
    )

    # Every 2h — detect unanswered emails and DMs, nudge owners
    dropped_ball_detector = DroppedBallDetectorJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        tool_registry=tool_registry,
        identity_resolver=identity_resolver,
    )
    _consolidation.register_job(
        "dropped_ball_detector", "0 */2 * * *", dropped_ball_detector.run, timeout_seconds=300
    )

    # Every 10 min — post-meeting follow-through (action item capture check)
    post_meeting_followup = PostMeetingFollowupJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        tool_registry=tool_registry,
        identity_resolver=identity_resolver,
        mom_slack_channel=config.mom_slack_channel,
        tldv_client=tldv_sync.tldv,
        mom_approver_email=config.mom_approver_email,
    )
    _consolidation.register_job(
        "post_meeting_followup", "*/10 * * * *", post_meeting_followup.run, timeout_seconds=120
    )

    # Every 2h — extract and log organizational decisions
    decision_log = DecisionLogJob(
        postgres=postgres,
        redis=redis,
        agent_engine=agent_engine,
        memory_store=memory_store,
    )
    _consolidation.register_job(
        "decision_log", "0 */2 * * *", decision_log.run, timeout_seconds=300
    )

    _consolidation.start()

    logger.info("Agent 7 is ready!")
    yield

    # --- Cleanup ---
    logger.info("Shutting down Agent 7...")
    if _consolidation:
        _consolidation.stop()
    if _slack_adapter:
        await _slack_adapter.stop()
    closers = [redis.close(), qdrant_store.close(), postgres.close()]
    results = await asyncio.gather(*closers, return_exceptions=True)
    for result in results:
        if isinstance(result, Exception):
            logger.exception("Error during shutdown cleanup", exc_info=result)


# --- FastAPI App ---

app = FastAPI(
    title=AGENT_NAME,
    description="Internal org super-agent with self-learning memory",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "agent": AGENT_NAME, "version": "0.1.0"}


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    from prometheus_client import generate_latest

    return generate_latest()


@app.get("/connect/{user_id}")
async def get_connection_status(user_id: str):
    """Google Workspace is available org-wide via domain-wide delegation —
    there is no per-user connection to report anymore."""
    return {
        "user_id": user_id,
        "google_workspace": "available",
        "note": "Company-wide integration; no per-user connect step.",
    }


@app.get("/apps")
async def list_all_apps():
    """List the native tools Agent 7 has registered."""
    registry: ToolRegistry = app.state.tool_registry
    tools = registry.list_available_tools()
    return {"total": len(tools), "tools": tools}
