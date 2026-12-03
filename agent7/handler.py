"""Agent7RequestHandler — the 7-phase request lifecycle orchestrator.

Phases:
1. INGEST — capture in sensory buffer, run NER + sentiment
2. RETRIEVE — multi-strategy memory retrieval with RRF fusion
3. ASSEMBLE — fill attention slots, build personalized system prompt
4. EXECUTE — call Claude with enriched context + tools
5. FEEDBACK — detect explicit/implicit feedback signals
6. UPDATE — update working memory, schedule consolidation
7. PROACTIVE — check for proactive suggestions
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

from agent7.channels.models import AgentResponse, UnifiedMessage
from agent7.config import Agent7Config
from agent7.engine.agent import Agent7Engine
from agent7.engines.feedback_processor import FeedbackProcessor
from agent7.engines.knowledge_extractor import KnowledgeExtractor
from agent7.engines.proactive_engine import ProactiveEngine
from agent7.engines.user_learning import UserLearningEngine
from agent7.models.sensory import ChannelType, SensoryFrame
from agent7.models.working import AttentionSlot, WorkingMemoryState
from agent7.observability.context import (
    bind_component,
    bind_trace_context,
    clear_trace_context,
    get_trace_context,
)
from agent7.observability.metrics import response_latency
from agent7.org import ORG_NAME
from agent7.retrieval.retriever import MemoryRetriever
from agent7.stores.postgres_store import PostgresStore
from agent7.stores.redis_store import RedisStore
from agent7.tools.registry import ToolRegistry
from agent7.utils.embeddings import EmbeddingService
from agent7.utils.ner import extract_entities, extract_topics
from agent7.utils.proactive_guardrails import looks_like_meeting_only_item

logger = logging.getLogger(__name__)

CONVERSATION_CONTEXT_COOLDOWN_SECONDS = 300

# First-person reasoning / narration that must never surface as a goal's
# "next step" in the App Home command center.
_REASONING_PREFIXES = (
    "let me", "i'll", "i will", "i need to", "i'm going to", "i am going to",
    "the doc", "first,", "next,", "now i", "i should", "i have", "i've",
)


def _is_clean_next_step(text: str) -> bool:
    """A good next step is a short, outward task — not Agent 7 thinking aloud."""
    t = (text or "").strip().lower()
    if not t or len(t) > 120:
        return False
    return not t.startswith(_REASONING_PREFIXES)


async def _noop_list() -> list:
    """An awaitable that yields an empty list — lets asyncio.gather keep a
    fixed shape when an optional context builder is skipped."""
    return []


# A message that is ONLY a greeting — nothing else to act on. These take the
# fast path: a quick, varied hello with no memory retrieval, no tools, no
# heavy pipeline (which otherwise adds seconds of lag to a trivial "hey").
# People greet all sorts of ways — "hey man", "yo bro", "good morning team",
# "haii", "namaste ji", "hi 👋". A greeting is one or two greeting WORDS,
# optionally followed by a couple of filler words (who it's aimed at), an
# emoji, and punctuation — and nothing else. Fully anchored, so "hey man can
# you check email" never matches and flows to the model. Farewells (bye,
# good night, cya) are deliberately NOT here — they deserve a contextual
# send-off from the model, not a "what do you need?".
_GREETING_WORD = (
    # english, with lazy elongations/typos
    r"(?:hey+o*|hi+|hai+|hello+|helo+|hellow|hullo|ello+|yo+|oi+|oye+|ahoy|"
    r"sup+|wass?up+|wazz?up|whazz?up|whadd?up|wsup|wsg|what'?s\s+(?:up|good|new)|"
    r"hiya|heya+|heyya|howdy|greetings|salutations|"
    # times of day (incl. lazy forms)
    r"gm|g'?day|good\s+(?:morning|afternoon|evening|day)|mornin'?g?|"
    r"afternoon|evenin'?g?|"
    # hindi / indian + a few common international
    r"namaste+|namaskar(?:am)?|salaam|salam|adaab|sat\s+sri\s+akal|"
    r"vanakkam|kem\s+cho|ram\s+ram|jai\s+shree?\s+(?:ram|krishna)|"
    r"hola|bonjour|ciao|aloha|salut|hallo|konnichiwa|ohayo|annyeong|"
    r"as-?salamu?\s+alaikum)"
)
# "how are you"-class openers — these get a reply that ANSWERS (from
# _GREETINGS_HOWRU) instead of a bare "Hey."
_HOWRU_PHRASE = (
    r"(?:how\s+(?:are|r)\s+(?:you|u|ya)(?:\s+(?:doing|doin'?|going|today))?|"
    r"how\s+(?:you|u)\s+(?:doing|doin'?|been)|how\s+have\s+you\s+been|"
    r"how'?s\s+it\s+going|how\s+goes\s+it|how'?s\s+(?:everything|life|things)|"
    r"how\s+do\s+you\s+do|hru|you\s+good|all\s+good|"
    r"kaise\s+ho|kaisa\s+hai|kya\s+haal\s+(?:hai|chal)|kya\s+scene\s+hai|"
    r"sab\s+(?:theek|badhiya|changa))"
)
_GREETING_FILLER = (
    r"(?:man|men|bro|bruh|brother|bhai(?:ya)?|dost|dude|buddy|bud|mate|"
    r"boss|ji|sir|madam|ma'?am|yaar|yar|pal|friend|fam|peeps|"
    r"there|all|team|folks|guys|everyone|everybody|again|"
    r"a7|agent\s*7?|bot)"
)
_TRAILER = (
    r"(?:\s*:[a-z0-9_+-]+:){0,3}"  # slack emojis like :wave:
    r"[^\w]*$"  # trailing punctuation / unicode emoji / whitespace
)
_GREETING_RE = re.compile(
    rf"^[^\w]*{_GREETING_WORD}"
    rf"(?:[\s,!.-]+(?:{_GREETING_WORD}|{_GREETING_FILLER})){{0,3}}"
    rf"{_TRAILER}",
    re.IGNORECASE,
)
# optional greeting/filler words ("hey bro ..."), then the how-are-you
# phrase, then filler
_HOWRU_RE = re.compile(
    rf"^[^\w]*(?:(?:{_GREETING_WORD}|{_GREETING_FILLER})[\s,!.-]+){{0,3}}{_HOWRU_PHRASE}"
    rf"(?:[\s,!.-]+{_GREETING_FILLER}){{0,2}}"
    rf"{_TRAILER}",
    re.IGNORECASE,
)

# Local greeting pools — instant, varied, no model call. Time-appropriate
# pools are combined with the anytime pool at pick time.
_GREETINGS_MORNING = [
    "Morning. What do you need?",
    "Morning. What's first today?",
    "Morning — what are we doing?",
    "Hey, morning. What's up?",
]
_GREETINGS_AFTERNOON = [
    "Afternoon. What do you need?",
    "Hey. What's going on?",
    "Afternoon — what can I get done for you?",
]
_GREETINGS_EVENING = [
    "Evening. What do you need?",
    "Hey. Still at it? What's up?",
    "Evening — what are we doing?",
]
_GREETINGS_ANYTIME = [
    "Hey. What do you need?",
    "What's up?",
    "Yo. What are we doing?",
    "Hey, what's going on?",
    "What can I get done for you?",
    "Hey there. What do you need?",
]
# For "how are you"-class openers — the reply must actually answer.
_GREETINGS_HOWRU = [
    "All good — what do you need?",
    "Doing well. What's up?",
    "All good on my end. What are we doing?",
    "Can't complain. What can I get done for you?",
    "Good! What's going on?",
]

# Appended to the system prompt for the EMAIL channel — overrides the base
# prompt's Slack-mrkdwn formatting rules and adds the email-specific
# behaviors (threading etiquette, scheduling coordination protocol).
_EMAIL_CHANNEL_GUIDANCE = """
## You are replying to an EMAIL (not Slack)

Formatting — this overrides the Slack formatting rules above:
- Write like a person writes email. Short paragraphs, plain text.
- NO Slack mrkdwn. No *asterisk bold*, no _underscores_, no <url|text> links.
- Plain URLs are fine. Simple dashes for lists.
- No "Hi <name>," openers unless the situation genuinely calls for one, and
  no signatures beyond "— Agent 7". Never invent a legal-style footer.
- Keep it tight: an email that could be three sentences should be three
  sentences.

Threading etiquette:
- Your ENTIRE output is sent VERBATIM as the email, and external people on
  the thread read every word. There is no scratchpad and no private channel
  inside the email. NEVER include:
  - narration ("Found his open windows. Here's my reply to the thread:")
  - status reports ("Done. Booked on both ends as far as I'm able: ...")
  - calendar mechanics ("I can't write directly to an external account, so...")
  - questions to the requester ("Want me to book once she picks a slot?")
  A real failure to never repeat: an external contact received an email
  that OPENED with Agent 7's internal notes and CLOSED with a question meant
  for the requester. Mortifying. The email must read as ONLY the letter a
  human assistant would send.
- Anything meant for the REQUESTER (status, questions, caveats) goes in a
  separate Slack DM to them via slack_send_message — never in the email.
  If you have nothing tool-worthy to tell them, say nothing; they can see
  the thread.
- Never ask "want me to send it?", never describe the email as a draft,
  never print Subject:/To: lines as content. Just write the reply body.
- You are replying on an existing thread. Do not restate the subject or
  quote the whole history back. Just continue the conversation.
- Don't reveal one person's private details (calendar specifics, other
  commitments) beyond what the coordination needs — share free/busy slots,
  not event contents.

Who receives your reply (this is the email mechanics of the "Who to talk
to" judgment in your main instructions — apply that instinct here):
- By default your reply goes to EVERYONE on the thread (reply-all).
- To write to only specific people, put this EXACTLY as your first line:
  [To: person@company.com]
  (comma-separate multiple addresses; the line is stripped before sending).
  Use this for a two-way question that only concerns one person — don't make
  the whole thread watch a back-and-forth.
- To start a SEPARATE conversation with someone not on this thread, call
  gmail_send_email — it sends immediately from your own address (agent7@).
- There is no draft step. Either send with the tool or write your reply on
  the thread. Never preview, narrate, or print a "draft" of an email.

Scheduling coordination (when someone loops you in to find a time):
1. Look up the organizer's real availability with calendar tools
   (calendar_free_busy / calendar_find_events) — never guess.
2. Propose 2-3 concrete slots in IST in your reply to all parties.
   In the proposal turn you ONLY propose. Do NOT create any calendar event
   yet — booking before the other party confirms sends everyone a premature
   invite that may then have to be moved or cancelled.
3. Only when a party replies confirming a specific slot, create the event
   with calendar_create_event — include ALL participants as attendees so
   invites go out, and write a short agenda (2-4 bullets from the thread
   context) into the event description. A Google Meet link is attached
   automatically. Then confirm on the thread in one line.
4. If an event for this meeting already exists at a different time than the
   confirmed slot, MOVE it with calendar_update_event to the confirmed time.
   Don't ask which time wins — the explicit confirmation wins.
5. If the confirmed slot has since been taken, say so and propose fresh
   alternatives. Never double-book.
6. Track the state from the thread itself: if you already proposed slots
   earlier in this thread, don't re-propose — react to their answer.
"""

CORRECTION_PATTERN = re.compile(
    r"\b(actually|that's wrong|that is wrong|not quite|correction|instead|rather than)\b",
    re.IGNORECASE,
)
DECISION_PATTERN = re.compile(
    r"\b(decided|decision|approved|finalized|finalised|we'll go with|we will go with|ship it|let's use)\b",
    re.IGNORECASE,
)
ACTION_PATTERN = re.compile(
    r"\b(i'll|i will|can you|please|need to|follow up|send|deliver|remind|todo|to-do|action item)\b",
    re.IGNORECASE,
)
SCHEDULING_PATTERN = re.compile(
    r"\b(schedule|reschedule|calendar|meeting|tomorrow|monday|tuesday|wednesday|thursday|friday|next week|at \d{1,2}(:\d{2})?)\b",
    re.IGNORECASE,
)
PREFERENCE_PATTERN = re.compile(
    r"\b(i prefer|prefer that|my preference|please remember|for future|don't use|do not use|always use)\b",
    re.IGNORECASE,
)
GOAL_PATTERN = re.compile(
    r"\b(help me|track|keep me on top of|make sure|close|land|ship|prepare me for|prep me for|own)\b",
    re.IGNORECASE,
)
CHANGE_PATTERN = re.compile(
    r"\b(what changed|what did i miss|catch me up|since yesterday|since last|status update|progress on|update on|what's the latest)\b",
    re.IGNORECASE,
)
DRAFT_PATTERN = re.compile(
    r"\b(draft|write|compose|email|message|announcement|agenda|follow-up|follow up|note|update)\b",
    re.IGNORECASE,
)
COMPLETION_PATTERN = re.compile(
    r"\b(done|completed|finished|sent it|shipped|closed out|wrapped up|resolved|taken care of)\b",
    re.IGNORECASE,
)


class Agent7RequestHandler:
    """Orchestrates the full 7-phase request lifecycle."""

    # Hard ceiling on memory-backed retrieval phases. Real incident
    # (2026-07-02): mem0 rate-limiting stalled a single request's memory
    # retrieval for 50+ seconds straight, well past what a Slack user will
    # wait for a reply, with no exception ever raised to trigger the existing
    # try/except fallback (each individual mem0 call failed and returned
    # gracefully, but the surrounding retry/fan-out logic kept the whole
    # phase running far longer than any single call's own timeout). This is
    # a deliberately blunt backstop, independent of root-causing mem0's
    # behavior — the bot must always reply within a bounded time even if the
    # memory backend is degraded or rate-limited, degrading to "no memory
    # context" rather than "no reply at all."
    _RETRIEVAL_TIMEOUT_SECONDS = 8.0

    # A pending_action confirmation must arrive within this many turns of
    # being drafted (see run_agentic_loop's REQUIRES_APPROVAL branch). Without
    # this, an unrelated affirmative reply many turns later ("yeah", in
    # casual conversation) could still confirm and execute a long-stale
    # draft for the same user — the cross-user hijack is already blocked
    # separately by the user_id check, this guards the same-user case.
    _MAX_PENDING_ACTION_TURN_GAP = 2

    def __init__(
        self,
        config: Agent7Config,
        agent_engine: Agent7Engine,
        redis: RedisStore,
        postgres: PostgresStore,
        embeddings: EmbeddingService,
        retriever: MemoryRetriever,
        feedback_processor: FeedbackProcessor,
        knowledge_extractor: KnowledgeExtractor,
        proactive_engine: ProactiveEngine,
        user_learning: UserLearningEngine,
        tool_registry: ToolRegistry,
        memory_store=None,
        trace_recorder=None,
    ):
        self.config = config
        self.agent = agent_engine
        self.redis = redis
        self.postgres = postgres
        self.embeddings = embeddings
        self.retriever = retriever
        self.feedback = feedback_processor
        self.knowledge_extractor = knowledge_extractor
        self.proactive = proactive_engine
        self.user_learning = user_learning
        self.tools = tool_registry
        self.memory = memory_store
        self.trace = trace_recorder
        # Strong references for fire-and-forget post-response phases (see
        # _run_post_response_phases) — asyncio only holds a weak reference to
        # a task via create_task(), so without this the task can be garbage
        # collected mid-execution.
        self._background_tasks: set[asyncio.Task] = set()

    async def handle(self, message: UnifiedMessage) -> AgentResponse:
        """Process a message through all 7 phases.

        Wraps the entire pipeline in error handling so that Slack/WhatsApp
        adapters always get a valid AgentResponse, never an unhandled exception.
        """
        request_id = message.metadata.get("request_id") or str(uuid.uuid4())
        message.metadata["request_id"] = request_id
        session_id = message.thread_id or request_id
        trace_context = get_trace_context()
        owns_trace = False

        if trace_context is None and self.trace:
            trace_context = await self.trace.start_run(
                run_type="request",
                request_id=request_id,
                session_id=session_id,
                user_id=message.user_id,
                channel=message.channel.value,
                thread_id=message.thread_id or "",
                model=self.config.default_model,
            )
            if trace_context:
                bind_trace_context(trace_context)
                owns_trace = True

        started = time.perf_counter()
        try:
            bind_component("handler")
            response = await self._handle_inner(message)
            response.metadata.setdefault("request_id", request_id)
            response.metadata.setdefault("trace_status", "success")
            response_latency.labels(model=self.config.default_model).observe(
                time.perf_counter() - started
            )
            if owns_trace and trace_context and self.trace:
                await self.trace.finish_run(
                    run_id=trace_context.run_id,
                    run_type=trace_context.run_type,
                    sampled_detail=trace_context.sampled_detail,
                    status=response.metadata.get("trace_status", "success"),
                    response_preview=response.text,
                    model=self.config.default_model,
                    error_code=response.metadata.get("error_code", ""),
                    error_summary=response.metadata.get("error_summary", ""),
                )
            return response
        except Exception as e:
            logger.exception("Handler pipeline failed for user %s", message.user_id)
            error_msg = self._friendly_error_message(e)
            response_latency.labels(model=self.config.default_model).observe(
                time.perf_counter() - started
            )
            if trace_context and self.trace:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="EXECUTE",
                    event_type="handler.failed",
                    status="failed",
                    payload={
                        "request_id": request_id,
                        "session_id": session_id,
                        "error": str(e),
                    },
                    sampled_detail=True,
                    capture_raw=True,
                )
                if owns_trace:
                    await self.trace.fail_run(
                        run_id=trace_context.run_id,
                        run_type=trace_context.run_type,
                        sampled_detail=True,
                        error_code="handler_exception",
                        error_summary=str(e),
                        response_preview=error_msg,
                        model=self.config.default_model,
                    )
            return AgentResponse(
                text=error_msg,
                thread_id=message.thread_id,
                metadata={
                    "request_id": request_id,
                    "trace_status": "failed",
                    "error_code": "handler_exception",
                    "error_summary": str(e),
                },
            )
        finally:
            if owns_trace:
                clear_trace_context()

    async def _maybe_fast_greeting(self, message: UnifiedMessage) -> AgentResponse | None:
        """A bare greeting gets an INSTANT reply from a local varied pool —
        no model call, no retrieval, no tools. The model round-trip alone is
        ~4s, which is absurd for "hey"; a rotating local set is <1ms and, by
        design, never the same line twice in a row. Returns None for anything
        with real content so it flows through the full pipeline.

        Slack DM/channel messages usually arrive with prior conversation
        history prepended ahead of the user's actual text (see
        slack_adapter.py's _fetch_thread_context/_fetch_channel_context,
        which end their block with a blank-line separator) — same situation
        as _looks_like_confirmation. Without taking the tail after the last
        blank line, a bare "hi" from anyone with DM history would never
        fast-path and would eat a full pipeline + model round-trip."""
        text = (message.text or "").strip().rsplit("\n\n", 1)[-1].strip()
        if not text or len(text) > 40:
            return None
        if _HOWRU_RE.match(text):
            # "how are you"-class: the reply must actually answer the question
            choices = list(_GREETINGS_HOWRU)
        elif _GREETING_RE.match(text):
            from datetime import datetime, timedelta, timezone

            hour = datetime.now(timezone(timedelta(hours=5, minutes=30))).hour
            if 4 <= hour < 12:
                pool = _GREETINGS_MORNING
            elif 12 <= hour < 17:
                pool = _GREETINGS_AFTERNOON
            elif 17 <= hour < 22:
                pool = _GREETINGS_EVENING
            else:
                pool = _GREETINGS_ANYTIME
            choices = pool + _GREETINGS_ANYTIME
        else:
            return None

        import random

        # Avoid repeating the exact line we last sent this user (best-effort).
        last = ""
        try:
            last = await self.redis.cache_get(f"last_greeting:{message.user_id}") or ""
        except Exception:
            pass
        candidates = [g for g in choices if g != last] or choices
        reply = random.choice(candidates)
        try:
            await self.redis.cache_set(f"last_greeting:{message.user_id}", reply, ttl=3600)
        except Exception:
            pass
        return AgentResponse(text=reply, metadata={"fast_path": "greeting"})

    async def _handle_inner(self, message: UnifiedMessage) -> AgentResponse:
        """Inner handler — the actual 7-phase pipeline."""
        request_id = message.metadata.get("request_id") or str(uuid.uuid4())
        session_id = message.thread_id or request_id
        trace_context = get_trace_context()
        bind_component("handler")

        async def trace_event(
            *,
            phase: str,
            event_type: str,
            status: str = "ok",
            payload: dict | None = None,
            duration_ms: int | None = None,
            capture_raw: bool = False,
            force_detail: bool = False,
        ) -> None:
            if trace_context and self.trace:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase=phase,
                    event_type=event_type,
                    status=status,
                    payload=payload or {},
                    duration_ms=duration_ms,
                    sampled_detail=trace_context.sampled_detail or force_detail,
                    capture_raw=capture_raw,
                )

        # --- Fast path: a bare greeting skips the whole pipeline ---
        fast = await self._maybe_fast_greeting(message)
        if fast is not None:
            return fast

        # --- Phase 1: INGEST ---
        ingest_started = time.perf_counter()
        await trace_event(
            phase="INGEST",
            event_type="phase.started",
            payload={"request_id": request_id, "session_id": session_id},
        )
        sensory_frame = SensoryFrame(
            request_id=request_id,
            session_id=session_id,
            user_id=message.user_id,
            channel=message.channel,
            raw_message=message.text,
        )
        await self.redis.store_sensory_frame(sensory_frame)
        await trace_event(
            phase="INGEST",
            event_type="phase.completed",
            payload={
                "session_id": session_id,
                "channel": message.channel.value,
                "text_preview": message.text[:240],
            },
            duration_ms=int((time.perf_counter() - ingest_started) * 1000),
        )

        # --- Phase 2: RETRIEVE ---
        retrieve_started = time.perf_counter()
        await trace_event(phase="RETRIEVE", event_type="phase.started")
        try:
            await self.redis.track_session_activity(session_id, message.user_id)
        except Exception:
            logger.debug("Failed to track session activity for %s", session_id, exc_info=True)

        session_state = await self.redis.get_working_memory(session_id)
        if not session_state:
            session_state = WorkingMemoryState(
                session_id=session_id,
                user_id=message.user_id,
            )

        # A prior turn may have drafted a REQUIRES_APPROVAL tool call and
        # asked the user to confirm in plain language (see run_agentic_loop's
        # REQUIRES_APPROVAL branch in agent.py). Popped unconditionally so a
        # non-confirming reply doesn't leave a stale action armed for a later,
        # unrelated message to accidentally trigger.
        pending_action = session_state.scratchpad.pop("pending_approval", None)
        is_stale = pending_action is not None and (
            session_state.turn_count - pending_action.get("drafted_at_turn", 0)
            > self._MAX_PENDING_ACTION_TURN_GAP
        )
        if (
            pending_action
            and not is_stale
            and pending_action.get("user_id") == message.user_id
            and self._looks_like_confirmation(message.text)
        ):
            # session_id is the Slack thread — shared by every participant in
            # a group DM/channel, so the user_id check above (not just the
            # confirmation-phrase match) is required to stop another thread
            # member from confirming and executing someone else's drafted
            # action. Additionally lock per-session before executing: two
            # near-simultaneous confirming messages (a Slack retry, or an
            # impatient double-send) would otherwise both read this same
            # pending_action before either write-back lands, and both
            # execute it.
            lock_name = f"pending_approval:{session_id}"
            lock_token = str(uuid.uuid4())
            if await self.redis.acquire_lock(lock_name, lock_token, timeout=30):
                try:
                    # Re-check against Redis under the lock — a concurrent
                    # confirming request may have already consumed this exact
                    # action between our read above and acquiring the lock.
                    fresh_state = await self.redis.get_working_memory(session_id)
                    still_pending = (
                        fresh_state.scratchpad.get("pending_approval") if fresh_state else None
                    )
                    if still_pending == pending_action:
                        # Persist the pop immediately (not via the deferred
                        # background phases) so a racing request's re-check
                        # above sees it already cleared, not stale.
                        await self.redis.save_working_memory(session_state)
                        return await self._execute_pending_action(
                            pending_action, message, session_state, session_id, trace_event
                        )
                finally:
                    await self.redis.release_lock(lock_name, lock_token)
            # Lock unavailable, or a concurrent request already executed this
            # action under the lock — don't execute it again. Falls through
            # to the normal pipeline below, which just treats the message as
            # an ordinary reply.

        try:
            persisted_goal = await self.postgres.get_goal_thread(session_id)
            if persisted_goal and persisted_goal.get("status") != "completed":
                session_state.current_goal = (
                    persisted_goal.get("title")
                    or session_state.current_goal
                )
                session_state.scratchpad["goal_status"] = persisted_goal.get("status", "active")
                if persisted_goal.get("next_step"):
                    session_state.scratchpad["goal_next_step"] = persisted_goal.get("next_step")
        except Exception:
            logger.debug("Goal thread lookup failed", exc_info=True)

        # NER: extract entities and topics from the message
        sensory_frame.extracted_entities = extract_entities(message.text)
        session_state.active_entities = sensory_frame.extracted_entities
        session_state.active_topics = extract_topics(message.text)
        session_state.current_message = message.text
        session_state.scratchpad["conversation_scope"] = self._resolve_conversation_scope(message)
        session_state.scratchpad["channel_id"] = message.channel_id
        session_state.scratchpad["channel_type"] = (
            (message.raw_event or {}).get("channel_type", "") or session_state.scratchpad.get("channel_type", "")
        )
        self._maybe_capture_goal(message.text, session_state)

        # Memory retrieval, cross-session context, and proactive pre-context
        # are all read-only against session_state fields already populated
        # above (active_entities/topics, session_id) — none of them depend
        # on each other's results, so they run concurrently instead of
        # sequentially. Real incident (2026-07-03): under a sustained mem0
        # rate-limit outage, running these one after another meant a single
        # reply could pay the full 8s timeout ceiling up to 3 times over
        # (24s+) before the model was even called. Each call keeps its own
        # independent timeout (a slow/hanging one doesn't cost the others
        # their result), but the wall-clock cost is now max(), not sum().
        async def _timed_retrieve():
            try:
                return await asyncio.wait_for(
                    self.retriever.retrieve(
                        query=message.text,
                        session_context=session_state,
                        max_results=15,
                    ),
                    timeout=self._RETRIEVAL_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                logger.warning(
                    "Memory retrieval exceeded %.0fs, continuing without context",
                    self._RETRIEVAL_TIMEOUT_SECONDS,
                )
                return []
            except Exception as exc:
                logger.warning("Memory retrieval failed, continuing without context")
                await trace_event(
                    phase="RETRIEVE",
                    event_type="retrieval.fallback",
                    status="failed",
                    payload={"reason": str(exc)},
                    force_detail=True,
                )
                return []

        async def _timed_recent_context():
            try:
                return await asyncio.wait_for(
                    self._fetch_recent_conversation_context(
                        message.user_id, message.text, current_session_id=session_state.session_id
                    ),
                    timeout=self._RETRIEVAL_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                logger.warning(
                    "Recent conversation context fetch exceeded %.0fs, continuing without it",
                    self._RETRIEVAL_TIMEOUT_SECONDS,
                )
                return []
            except Exception:
                logger.debug("Recent conversation context fetch failed, continuing")
                return []

        async def _timed_pre_context():
            try:
                return await asyncio.wait_for(
                    self.proactive.generate_pre_context(
                        user_id=message.user_id, session_context=session_state
                    ),
                    timeout=self._RETRIEVAL_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                logger.warning(
                    "Proactive context exceeded %.0fs, continuing without it",
                    self._RETRIEVAL_TIMEOUT_SECONDS,
                )
                return []
            except Exception:
                logger.debug("Proactive context failed, continuing without it")
                return []

        retrieved_memories, recent_context, proactive_context = await asyncio.gather(
            _timed_retrieve(), _timed_recent_context(), _timed_pre_context()
        )
        if recent_context:
            retrieved_memories = self._merge_unique(retrieved_memories, recent_context)
        await trace_event(
            phase="RETRIEVE",
            event_type="phase.completed",
            payload={
                "memory_count": len(retrieved_memories),
                "memory_ids": [mem.memory_id for mem in retrieved_memories[:15]],
                "topics": session_state.active_topics[:5],
            },
            duration_ms=int((time.perf_counter() - retrieve_started) * 1000),
        )

        # --- Phase 3: ASSEMBLE ---
        assemble_started = time.perf_counter()
        await trace_event(phase="ASSEMBLE", event_type="phase.started")
        attention_slots = [
            AttentionSlot(
                slot_index=i,
                source_layer=mem.memory_type,
                source_id=mem.memory_id,
                content_summary=mem.content[:300],
                relevance_score=mem.score,
                when=str(
                    (mem.metadata or {}).get("created_at")
                    or (mem.metadata or {}).get("timestamp")
                    or ""
                )[:10],
            )
            for i, mem in enumerate(retrieved_memories[:7])
            if mem.memory_type != "knowledge_gaps"
        ]
        session_state.attention_slots = attention_slots

        # Load user profile
        user_profile = await self.user_learning.get_or_create_profile(message.user_id)

        operating_manual: list[str] = []
        profile_store = getattr(self, "profile_store", None)
        if profile_store is not None:
            try:
                from agent7.tools.user_profile import format_profile

                details = await profile_store.get(message.user_id)
                if details:
                    operating_manual.append(
                        "Saved details (use them; never ask for these): "
                        + format_profile(details).replace("\n- ", "; ").lstrip("- ")
                    )
            except Exception:
                logger.debug("saved-details lookup failed", exc_info=True)
        if hasattr(self.user_learning, "build_operating_manual"):
            try:
                operating_manual = await self.user_learning.build_operating_manual(
                    message.user_id,
                    user_profile,
                )
            except Exception:
                logger.debug("User operating manual generation failed", exc_info=True)

        # These four context builders are independent — run them concurrently
        # instead of one-await-after-another to shave the ASSEMBLE latency.
        async def _safe(coro, label):
            try:
                return await coro
            except Exception:
                logger.debug("%s failed", label, exc_info=True)
                return []

        wants_change = self._looks_like_change_query(message.text)
        (
            follow_through_context,
            coordination_context,
            goal_context,
            change_context,
        ) = await asyncio.gather(
            _safe(self._build_follow_through_context(message.user_id), "Follow-through context"),
            _safe(self._build_coordination_context(message.user_id, session_state), "Coordination context"),
            _safe(self._build_goal_context(message.user_id, session_state), "Goal context"),
            _safe(self._build_change_context(message.user_id, session_state), "Change context")
            if wants_change else _noop_list(),
        )

        draft_guidance = self._build_draft_guidance(
            message.text,
            user_profile.communication_style.value,
            bool(session_state.current_goal),
        )

        # proactive_context was already fetched concurrently with memory
        # retrieval above (see _timed_pre_context).

        # Load native tool schemas for the model API
        tool_schemas = self.tools.get_all_tool_schemas()
        connected_toolkits = self.tools.get_connected_toolkits(message.user_id)

        system_prompt = self._build_system_prompt(
            attention_slots, user_profile, session_state, proactive_context,
            actual_tools=tool_schemas,
            connected_toolkits=connected_toolkits,
            operating_manual=operating_manual,
            follow_through_context=follow_through_context,
            coordination_context=coordination_context,
            goal_context=goal_context,
            change_context=change_context,
            draft_guidance=draft_guidance,
            channel=message.channel.value,
        )

        # Build conversation messages
        conversation_messages = self._build_messages(
            session_state, self._current_user_content(message)
        )
        await trace_event(
            phase="ASSEMBLE",
            event_type="phase.completed",
            payload={
                "attention_slots": len(attention_slots),
                "memory_ids": [slot.source_id for slot in attention_slots[:10]],
                "tool_count": len(tool_schemas),
                "connected_toolkits": sorted(list(connected_toolkits))[:10],
                "proactive_context_count": len(proactive_context),
                "has_goal_context": bool(goal_context),
                "has_change_context": bool(change_context),
                "has_draft_guidance": bool(draft_guidance),
            },
            duration_ms=int((time.perf_counter() - assemble_started) * 1000),
        )

        # --- Phase 4: EXECUTE ---
        # Agentic loop: Claude API calls with tool_use, executed via Composio.
        execute_started = time.perf_counter()
        await trace_event(
            phase="EXECUTE",
            event_type="phase.started",
            payload={
                "tool_count": len(tool_schemas),
                "conversation_messages": len(conversation_messages),
            },
        )
        loop_result = await self.agent.run_agentic_loop(
            system_prompt=system_prompt,
            messages=conversation_messages,
            tool_schemas=tool_schemas,
            # Real tasks (fill a questionnaire, coordinate a thread) need many
            # tool rounds; 10 was too tight and dead-ended with "hit my
            # iteration limit" (2026-07-23).
            max_iterations=60,
            user_id=message.user_id,
        )
        self._record_pending_action(session_state, loop_result.pending_action)

        response_text = self._clean_response(loop_result.text)
        await trace_event(
            phase="EXECUTE",
            event_type="phase.completed",
            payload={"response_preview": response_text[:320]},
            duration_ms=int((time.perf_counter() - execute_started) * 1000),
        )

        # --- Phases 5, 6, 6.5, 6.7: backgrounded ---
        # None of FEEDBACK/UPDATE/action-items/memory-persistence affect what
        # gets returned to the user — they're pure write-side-effects (real
        # incident, 2026-07-03: this write burst, one Postgres insert per
        # phase, triggered an Aurora Serverless scale-up mid-request, adding
        # ~27s to that request's reply). Firing them as a background task
        # means the user gets their answer the moment the model finishes,
        # not after this write-heavy tail also completes.
        #
        # Known tradeoff, accepted: session_state mutations here (turn_count,
        # recent_turns, last_activity, current_goal) save to Redis
        # asynchronously after the reply is already sent. If the same user
        # sends another message before this task finishes, that new request
        # could read session_state before this turn's update lands. Judged
        # low-likelihood in practice (a human normally waits for a reply
        # before sending the next message) against a real, guaranteed
        # latency cost on every single message.
        self._spawn_post_response_phases(
            session_id=session_id,
            message=message,
            session_state=session_state,
            response_text=response_text,
            attention_slots=attention_slots,
            trace_event=trace_event,
        )

        # --- Phase 7: PROACTIVE (removed 2026-09-15) ---
        # This phase used to append the top "proactive suggestion" — a raw
        # stored memory rendered as "About X: ..." — to the END of every
        # reply. It fired on unrelated messages ("what are you ordering?" got
        # a pre-seed CCPS-issuance fact) and leaked personal/business facts
        # into shared channels, because the gate was just a semantic-search
        # score > 0.7 that loosely-related memories clear constantly.
        # Removed entirely: the relevant memory context already reaches the
        # model via retrieval/attention slots, so it can mention anything
        # genuinely relevant IN its actual answer — a mechanical trailer of a
        # raw fact was never the right surface. Nothing else consumed the
        # suggestions (only a trace count), and generating them added a whole
        # memory-search round to every reply's latency.
        proactive_suggestions: list = []

        return AgentResponse(
            text=response_text,
            thread_id=message.thread_id,
            proactive_suggestions=proactive_suggestions,
            memories_used=[s.source_id for s in attention_slots],
            metadata={
                "request_id": request_id,
                "trace_status": "success",
            },
        )

    _CONFIRMATION_PHRASES = frozenset({
        "send", "send it", "yes", "yes send it", "go ahead", "do it",
        "confirmed", "confirm", "approve", "approved", "yep", "yeah",
        "yes please", "go for it", "do it please", "ok send it", "okay send it",
    })

    @classmethod
    def _looks_like_confirmation(cls, text: str) -> bool:
        """Conservative match against a fixed phrase set — biased toward
        false negatives (falling through to the normal pipeline, where the
        model re-asks) over false positives (executing a stale drafted
        action the user didn't actually mean to confirm).

        Slack DM/channel messages usually arrive with prior conversation
        history prepended ahead of the user's actual text (see
        slack_adapter.py's _fetch_thread_context/_fetch_channel_context,
        which always end their block with a blank-line separator before the
        real message) — without stripping that, a bare "send" would never
        match once wrapped in "[Thread context...]...\\n\\nsend". Matching
        against the text after the last blank-line separator handles both
        the context-prepended and plain cases identically.
        """
        tail = text.rsplit("\n\n", 1)[-1]
        normalized = tail.strip().lower().rstrip(".!")
        return normalized in cls._CONFIRMATION_PHRASES

    # Cap on how much of a confirmed tool's result gets folded into the
    # continuation system prompt — the full result already went to the model
    # once when it was drafted; this just needs enough for it to reference
    # ("the event was created at ...") not the complete raw payload.
    _CONTINUATION_RESULT_CHARS = 4000

    @staticmethod
    def _record_pending_action(session_state: WorkingMemoryState, pending_action: dict | None) -> None:
        """Stamp and persist a freshly-drafted pending_action into scratchpad
        (or leave scratchpad untouched if there isn't one) — shared by the
        normal EXECUTE phase and _execute_pending_action's continuation call,
        both of which can produce a new REQUIRES_APPROVAL draft."""
        if pending_action:
            session_state.scratchpad["pending_approval"] = {
                **pending_action,
                "drafted_at_turn": session_state.turn_count,
            }

    async def _execute_pending_action(
        self,
        pending_action: dict,
        message: UnifiedMessage,
        session_state: WorkingMemoryState,
        session_id: str,
        trace_event,
    ) -> AgentResponse:
        """Runs a tool call the model drafted and asked the user to confirm
        last turn (see run_agentic_loop's REQUIRES_APPROVAL branch in
        agent.py). The user's confirmation IS the approval, so this calls
        ToolRegistry.execute directly rather than going back through
        PolicyEngine, and skips straight to a reply instead of the full
        retrieval/assemble/EXECUTE pipeline.

        On success, feeds the result back into a fresh run_agentic_loop call
        so the model can continue whatever plan it had beyond the confirmed
        action (e.g. "create the event, then notify these people") — real
        incident: without this, a confirmed action's follow-up steps were
        silently dropped, since the model never saw the execution result and
        got no further turn to act on it. Any new REQUIRES_APPROVAL action
        the continuation drafts reuses this same confirm-flow, no separate
        recursion handling needed. On failure, skip the continuation
        entirely — nothing sensible to "continue" from a broken action, and
        it keeps the error path simple."""
        tool_name = pending_action.get("tool_name", "")
        tool_input = pending_action.get("tool_input", {})
        try:
            result = await self.tools.execute(tool_name, tool_input, user_id=message.user_id)
        except Exception as e:
            logger.exception("Confirmed pending action %s failed for user %s", tool_name, message.user_id)
            response_text = f"Something went wrong running that: {e}"
            self._spawn_post_response_phases(
                session_id=session_id,
                message=message,
                session_state=session_state,
                response_text=response_text,
                attention_slots=[],
                trace_event=trace_event,
            )
            return AgentResponse(
                text=response_text,
                thread_id=message.thread_id,
                metadata={"trace_status": "success"},
            )

        try:
            response_text = await self._continue_after_confirmed_action(
                tool_name=tool_name,
                result=result,
                message=message,
                session_state=session_state,
            )
        except Exception:
            # The tool call above already succeeded — a failure in the
            # continuation (e.g. the follow-up model call, or fetching the
            # user profile) must not be reported as if the confirmed action
            # itself failed. Fall back to the raw result, matching this
            # method's pre-continuation behavior.
            logger.exception(
                "Continuation after confirmed action %s failed for user %s", tool_name, message.user_id
            )
            response_text = str(result)

        self._spawn_post_response_phases(
            session_id=session_id,
            message=message,
            session_state=session_state,
            response_text=response_text,
            attention_slots=[],
            trace_event=trace_event,
        )

        return AgentResponse(
            text=response_text,
            thread_id=message.thread_id,
            metadata={"trace_status": "success"},
        )

    async def _continue_after_confirmed_action(
        self,
        *,
        tool_name: str,
        result,
        message: UnifiedMessage,
        session_state: WorkingMemoryState,
    ) -> str:
        """Give the model one more turn after a confirmed action executes,
        so it can act on the result (e.g. send the notifications it had
        planned) instead of the turn just ending on the raw tool result.
        Deliberately skips the full retrieval/assemble pipeline (memory
        search, proactive context, operating manual) that the normal EXECUTE
        phase does — the immediate tool result is what matters here, not
        historical context, and this keeps the confirm-turn fast."""
        truncated_result = str(result)
        if len(truncated_result) > self._CONTINUATION_RESULT_CHARS:
            truncated_result = truncated_result[: self._CONTINUATION_RESULT_CHARS] + "... [truncated]"

        user_profile = await self.user_learning.get_or_create_profile(message.user_id)
        tool_schemas = self.tools.get_all_tool_schemas()
        connected_toolkits = self.tools.get_connected_toolkits(message.user_id)
        system_prompt = self._build_system_prompt(
            attention_slots=[],
            user_profile=user_profile,
            session_state=session_state,
            actual_tools=tool_schemas,
            connected_toolkits=connected_toolkits,
            channel=message.channel.value,
        )
        system_prompt += (
            "\n\n## Just-confirmed action\n"
            f'The user just confirmed "{tool_name}" and it executed successfully. '
            f"Result: {truncated_result}\n"
            "If your original plan included further steps after this (e.g. "
            "notifying other people), go ahead and do them now — call whatever "
            "tools are appropriate. Otherwise, just briefly confirm completion."
        )
        conversation_messages = self._build_messages(
            session_state, self._current_user_content(message)
        )

        loop_result = await self.agent.run_agentic_loop(
            system_prompt=system_prompt,
            messages=conversation_messages,
            tool_schemas=tool_schemas,
            # Real tasks (fill a questionnaire, coordinate a thread) need many
            # tool rounds; 10 was too tight and dead-ended with "hit my
            # iteration limit" (2026-07-23).
            max_iterations=60,
            user_id=message.user_id,
        )
        self._record_pending_action(session_state, loop_result.pending_action)
        if loop_result.pending_action:
            # Persist synchronously, not via the deferred background phases —
            # same reasoning as the main confirm path (see _handle_inner): an
            # immediate follow-up confirmation must see this pending_action,
            # not a stale pre-continuation snapshot of session_state.
            await self.redis.save_working_memory(session_state)
        return self._clean_response(loop_result.text)

    def _spawn_post_response_phases(
        self,
        *,
        session_id: str,
        message: UnifiedMessage,
        session_state: WorkingMemoryState,
        response_text: str,
        attention_slots: list[AttentionSlot],
        trace_event,
    ) -> None:
        """Fire _run_post_response_phases as a tracked background task —
        shared by the normal EXECUTE phase and _execute_pending_action's
        confirmed-action shortcut, which both need the same FEEDBACK/UPDATE/
        action-items/memory-persistence tail without blocking their reply."""
        task = asyncio.create_task(
            self._run_post_response_phases(
                session_id=session_id,
                message=message,
                session_state=session_state,
                response_text=response_text,
                attention_slots=attention_slots,
                trace_event=trace_event,
            )
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._on_background_task_done)

    def _on_background_task_done(self, task: asyncio.Task) -> None:
        """Discard the finished task and surface any exception that slipped
        past _run_post_response_phases's own internal try/except blocks —
        otherwise asyncio would only log it at garbage-collection time via
        its default "Task exception was never retrieved" handler."""
        self._background_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("Post-response background phases failed", exc_info=exc)

    async def _run_post_response_phases(
        self,
        *,
        session_id: str,
        message: UnifiedMessage,
        session_state: WorkingMemoryState,
        response_text: str,
        attention_slots: list[AttentionSlot],
        trace_event,
    ) -> None:
        """Phases 5 (FEEDBACK), 6 (UPDATE), 6.5 (action items), 6.7 (memory
        persistence) — run as a background task after the reply is already
        returned to the user. See the call site in _handle_inner for why."""
        # --- Phase 5: FEEDBACK ---
        feedback_started = time.perf_counter()
        await trace_event(phase="FEEDBACK", event_type="phase.started")
        feedback_count = 0
        try:
            if session_state.turn_count > 0 and session_state.recent_turns:
                prev_response = session_state.recent_turns[-1].get("assistant", "")
                feedback_signals = await self.feedback.process_turn(
                    session_id=session_id,
                    user_id=message.user_id,
                    turn_index=session_state.turn_count,
                    user_message=message.text,
                    agent_response=response_text,
                    previous_agent_response=prev_response,
                )
                feedback_count = len(feedback_signals)
                for signal in feedback_signals:
                    await self.postgres.save_feedback(signal)
        except Exception:
            logger.warning("Feedback processing failed, continuing", exc_info=True)
        await trace_event(
            phase="FEEDBACK",
            event_type="phase.completed",
            payload={"signals_detected": feedback_count},
            duration_ms=int((time.perf_counter() - feedback_started) * 1000),
        )

        # --- Phase 6: UPDATE ---
        update_started = time.perf_counter()
        await trace_event(phase="UPDATE", event_type="phase.started")
        session_state.turn_count += 1
        session_state.recent_turns.append({
            "user": message.text,
            "assistant": response_text,
            "timestamp": datetime.utcnow().isoformat(),
        })

        # Trim to last 10 turns — summarize what's being dropped first so it
        # isn't silently lost from the conversation the model sees.
        if len(session_state.recent_turns) > 10:
            dropped_turns = session_state.recent_turns[:-10]
            session_state.recent_turns = session_state.recent_turns[-10:]
            self._archive_dropped_turns(session_state, dropped_turns)

        # Mark accessed memories
        for slot in attention_slots:
            if slot.source_layer == "episodic":
                try:
                    await self.postgres.mark_episode_accessed(slot.source_id)
                except Exception:
                    logger.debug("Failed to mark episode %s accessed", slot.source_id)

        session_state.last_activity = datetime.utcnow()
        await self.redis.save_working_memory(session_state)

        # Update user profile with session stats (non-blocking)
        try:
            await self.user_learning.update_from_session(message.user_id, session_state)
        except Exception:
            logger.warning("User learning update failed for %s", message.user_id, exc_info=True)

        # --- Phase 6.5: EXTRACT ACTION ITEMS (lightweight, in-band) ---
        action_items = []
        try:
            action_items = self._quick_extract_action_items(
                message.text,
                response_text,
                message.user_id,
                session_state.session_id,
                message.channel_id,
            )
            for item in action_items:
                await self.postgres.save_action_item(item)
        except Exception:
            logger.debug("Quick action item extraction failed, skipping")

        completed_items = 0
        try:
            completed_items = await self._close_completed_items_from_message(
                message.user_id,
                message.text,
                session_state,
            )
        except Exception:
            logger.debug("Completion update failed", exc_info=True)

        try:
            await self._sync_goal_thread(
                message=message,
                session_state=session_state,
                response_text=response_text,
                action_items=action_items,
                completed_items=completed_items,
            )
        except Exception:
            logger.debug("Goal sync failed", exc_info=True)
        else:
            if session_state.current_goal:
                await self.redis.save_working_memory(session_state)

        # --- Phase 6.7: IMMEDIATE MEMORY PERSISTENCE ---
        # Store this turn in the memory store right away so context flows across sessions.
        # Privacy: 1:1 DMs are user-scoped. Group DMs and channels are org-scoped.
        persisted_context = False
        try:
            persisted_context = await self._persist_turn_to_memory(
                message, response_text, session_state
            )
        except Exception:
            logger.debug("Immediate memory persistence failed, non-critical")
        await trace_event(
            phase="UPDATE",
            event_type="phase.completed",
            payload={
                "turn_count": session_state.turn_count,
                "action_items_detected": len(action_items),
                "action_items_completed": completed_items,
                "persisted_cross_session_context": persisted_context,
            },
            duration_ms=int((time.perf_counter() - update_started) * 1000),
        )

    async def _persist_turn_to_memory(
        self, message: UnifiedMessage, response_text: str, session_state: WorkingMemoryState
    ) -> bool:
        """Upsert a debounced cross-session summary for the active conversation."""
        if not self.memory or not self.memory.is_available:
            return False

        cooldown_key = f"conversation_context_write:{session_state.session_id}"
        if await self.redis.cache_get(cooldown_key):
            return False

        high_signal = self._is_high_signal_turn(message.text, response_text)
        if not high_signal and session_state.turn_count < 3:
            return False

        summary = self._build_conversation_context_summary(session_state)
        if not summary:
            return False

        scope = session_state.scratchpad.get("conversation_scope", "user")
        channel_type = session_state.scratchpad.get("channel_type", "")
        metadata = {
            "source": "conversation",
            "channel_id": message.channel_id,
            "channel_type": channel_type,
            "session_id": session_state.session_id,
            "speaker_user_id": message.user_id,
            "topics": (session_state.active_topics or [])[:5],
            "turn_count": session_state.turn_count,
            "high_signal": high_signal,
            "current_goal": session_state.current_goal or "",
        }
        external_key = f"conversation:{scope}:{session_state.session_id}"

        if scope == "org":
            await self.memory.upsert_source_memory(
                external_key=external_key,
                scope="org",
                content=summary,
                memory_type="conversation_context",
                metadata=metadata,
                includes="Capture decisions, action items, scheduling changes, and durable shared context",
                excludes="Ignore greetings, acknowledgments, and filler",
                write_policy="best_effort",
            )
        else:
            await self.memory.upsert_source_memory(
                external_key=external_key,
                scope="user",
                user_id=message.user_id,
                content=summary,
                memory_type="conversation_context",
                metadata=metadata,
                includes="Capture decisions, action items, scheduling changes, and durable cross-session context",
                excludes="Ignore greetings, acknowledgments, and filler",
                write_policy="best_effort",
            )

        await self.redis.cache_set(
            cooldown_key,
            {"updated_at": datetime.utcnow().isoformat()},
            ttl=CONVERSATION_CONTEXT_COOLDOWN_SECONDS,
        )
        return True

    async def _fetch_recent_conversation_context(
        self, user_id: str, query: str, current_session_id: str | None = None
    ) -> list:
        """Fetch recent conversation memories from the memory store across all sessions.

        Searches both user-private memories AND org-shared memories so that
        context from group DMs, channels, and the user's own DMs is available.
        Deduplicates against what the main retriever already found.
        """
        if not self.memory or not self.memory.is_available:
            return []

        from agent7.models.retrieval import RetrievedMemory

        results_by_id: dict[str, RetrievedMemory] = {}

        # 1. Search user's own conversation memories (from their 1:1 DMs)
        try:
            user_memories = await self.memory.search_user_memory(
                user_id=user_id,
                query=query,
                memory_type="conversation_context",
                limit=5,
                threshold=0.2,
                include_org=False,
            )
            for mem in user_memories or []:
                metadata = mem.get("metadata", {}) or {}
                if current_session_id and metadata.get("session_id") == current_session_id:
                    continue
                content = mem.get("memory", mem.get("content", ""))
                if content:
                    result = RetrievedMemory(
                        memory_id=mem.get("id", ""),
                        memory_type="conversation_context",
                        content=f"[From your earlier conversation] {content[:400]}",
                        score=mem.get("score", 0.5),
                        strategy="cross_session",
                        metadata=metadata,
                    )
                    results_by_id[result.memory_id] = result
        except Exception:
            logger.debug("User conversation context search failed")

        # 2. Search org-shared conversation memories (from group DMs / channels)
        try:
            org_memories = await self.memory.search_org_memory(
                query=query,
                memory_type="conversation_context",
                limit=5,
                threshold=0.2,
            )
            for mem in org_memories or []:
                metadata = mem.get("metadata", {}) or {}
                if current_session_id and metadata.get("session_id") == current_session_id:
                    continue
                content = mem.get("memory", mem.get("content", ""))
                if content:
                    result = RetrievedMemory(
                        memory_id=mem.get("id", ""),
                        memory_type="conversation_context",
                        content=f"[From a shared conversation] {content[:400]}",
                        score=mem.get("score", 0.4),
                        strategy="cross_session",
                        metadata=metadata,
                    )
                    existing = results_by_id.get(result.memory_id)
                    if not existing or result.score > existing.score:
                        results_by_id[result.memory_id] = result
        except Exception:
            logger.debug("Org conversation context search failed")

        return list(results_by_id.values())[:7]

    @staticmethod
    def _resolve_conversation_scope(message: UnifiedMessage) -> str:
        raw = message.raw_event or {}
        channel_type = str(raw.get("channel_type", "") or "").lower()
        if message.channel in {ChannelType.WHATSAPP, ChannelType.API}:
            return "user"
        if channel_type == "im":
            return "user"
        if channel_type in {"mpim", "group", "channel"}:
            return "org"
        return "user"

    @staticmethod
    def _is_high_signal_turn(user_text: str, assistant_text: str) -> bool:
        combined = f"{user_text}\n{assistant_text}"
        return any(
            pattern.search(combined)
            for pattern in (
                CORRECTION_PATTERN,
                DECISION_PATTERN,
                ACTION_PATTERN,
                SCHEDULING_PATTERN,
                PREFERENCE_PATTERN,
            )
        )

    @staticmethod
    def _build_conversation_context_summary(session_state: WorkingMemoryState) -> str:
        turns = session_state.recent_turns[-4:]
        if not turns:
            return ""

        lines = ["Conversation summary for future context:"]
        if session_state.current_goal:
            lines.append(f"Current goal: {session_state.current_goal}")
        topics = [topic for topic in (session_state.active_topics or []) if topic][:5]
        if topics:
            lines.append(f"Topics: {', '.join(topics)}")

        entities = [
            entity.get("value", "")
            for entity in (session_state.active_entities or [])
            if isinstance(entity, dict) and entity.get("value")
        ][:5]
        if entities:
            lines.append(f"Entities: {', '.join(entities)}")

        for turn in turns:
            user_text = (turn.get("user") or "").strip()
            assistant_text = (turn.get("assistant") or "").strip()
            if user_text:
                lines.append(f"User: {user_text[:220]}")
            if assistant_text:
                lines.append(f"Agent 7: {assistant_text[:320]}")

        return "\n".join(lines)

    # Rolling summary is bounded so a long-running session can't grow this
    # without limit inside the system prompt.
    _MAX_CONVERSATION_SUMMARY_CHARS = 3000

    @classmethod
    def _archive_dropped_turns(
        cls, session_state: WorkingMemoryState, dropped_turns: list[dict]
    ) -> None:
        """Fold turns being trimmed from recent_turns into the rolling summary
        instead of discarding them, so the model still has some memory of
        what was said earlier in a long conversation."""
        if not dropped_turns:
            return

        lines = []
        for turn in dropped_turns:
            user_text = (turn.get("user") or "").strip()
            assistant_text = (turn.get("assistant") or "").strip()
            if user_text:
                lines.append(f"User: {user_text[:160]}")
            if assistant_text:
                lines.append(f"Agent 7: {assistant_text[:200]}")
        if not lines:
            return

        addition = "\n".join(lines)
        if session_state.conversation_summary:
            merged = f"{session_state.conversation_summary}\n{addition}"
        else:
            merged = addition

        if len(merged) > cls._MAX_CONVERSATION_SUMMARY_CHARS:
            merged = merged[-cls._MAX_CONVERSATION_SUMMARY_CHARS :]

        session_state.conversation_summary = merged

    @staticmethod
    def _quick_extract_action_items(
        user_text: str,
        assistant_text: str,
        user_id: str,
        session_id: str,
        channel_id: str,
    ) -> list[dict]:
        """Lightweight regex heuristic to extract action items in-band.

        Only catches obvious patterns like "I'll do X by Friday".
        The background ActionItemExtractorJob catches the rest via Claude.
        """
        import re
        import uuid

        patterns = [
            # "I'll [verb] X by [date]" — anchored on specific day/time, forces meaningful capture
            r"I'?ll\s+(.{15,80}?)\s+by\s+(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|tomorrow|end of (?:day|week)|EOD|EOW)",
            # "I need to [verb] X." — anchored to sentence-ending period; greedy capture
            r"I need to\s+([A-Za-z].{14,79}?)\.",
            # NOTE: "can you / will you" patterns removed — they produce 10-char fragments
            # (non-greedy with optional trailing char always captures the minimum).
            # The background ActionItemExtractorJob handles these via Claude.
        ]

        items = []
        combined = f"{user_text}\n{assistant_text}"

        for pattern in patterns:
            for match in re.finditer(pattern, combined, re.IGNORECASE):
                description = match.group(1).strip().rstrip(".,;")
                if len(description) < 20:  # Raised from 10 — filters out fragments
                    continue
                if looks_like_meeting_only_item(description):
                    continue
                items.append({
                    "item_id": str(uuid.uuid4()),
                    "user_id": user_id,
                    "assigned_by": "conversation",
                    "description": description,
                    "source_type": "slack",
                    "source_id": session_id,
                    "source_channel": channel_id,
                    "due_date": None,
                    "confidence": 0.5,
                    "extracted_text": match.group(0)[:200],
                })

        return items[:3]  # Cap at 3 per turn to avoid noise

    @staticmethod
    def _clean_response(text: str) -> str:
        """Clean up Claude's output and convert Markdown to Slack mrkdwn.

        Claude outputs standard Markdown but Slack uses mrkdwn format:
        - **bold** -> *bold*
        - _italic_ stays _italic_ (same in both)
        - *italic* -> _italic_ (Markdown asterisk-italic to Slack underscore)
        - [text](url) -> <url|text>
        - # Header -> *Header*
        - ``` code ``` stays (Slack supports it)
        """
        # Remove ★ Insight blocks (from Claude Code explanatory mode leaking through SDK)
        text = re.sub(
            r'`★[^`]*`\s*\n.*?\n`─+`',
            '',
            text,
            flags=re.DOTALL,
        )
        text = re.sub(
            r'★ Insight ─+\n.*?\n─+',
            '',
            text,
            flags=re.DOTALL,
        )

        # --- Markdown to Slack mrkdwn conversion ---

        # Protect code blocks from conversion
        code_blocks: list[str] = []
        def _save_code(m):
            code_blocks.append(m.group(0))
            return f"\x00CODE{len(code_blocks) - 1}\x00"
        text = re.sub(r'```.*?```', _save_code, text, flags=re.DOTALL)

        # Protect inline code
        inline_codes: list[str] = []
        def _save_inline(m):
            inline_codes.append(m.group(0))
            return f"\x00INLINE{len(inline_codes) - 1}\x00"
        text = re.sub(r'`[^`]+`', _save_inline, text)

        # **bold** -> *bold* (Markdown double-asterisk to Slack single-asterisk)
        text = re.sub(r'\*\*(.+?)\*\*', r'*\1*', text)

        # __bold__ -> *bold* (Markdown double-underscore bold)
        text = re.sub(r'__(.+?)__', r'*\1*', text)

        # Markdown headers -> bold text (# Header -> *Header*)
        text = re.sub(r'^#{1,6}\s+(.+)$', r'*\1*', text, flags=re.MULTILINE)

        # [text](url) -> <url|text> (Markdown links to Slack links)
        text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<\2|\1>', text)

        # ~~strikethrough~~ -> ~strikethrough~ (Markdown to Slack)
        text = re.sub(r'~~(.+?)~~', r'~\1~', text)

        # Convert bare Slack user IDs to mention format.
        # Matches U + 8-12 uppercase alphanumeric chars that aren't already
        # wrapped in <@...>.  Negative lookbehind avoids double-wrapping.
        text = re.sub(r'(?<!<@)\b(U[A-Z0-9]{8,12})\b', r'<@\1>', text)

        # Restore code blocks and inline code
        for i, block in enumerate(code_blocks):
            text = text.replace(f"\x00CODE{i}\x00", block)
        for i, code in enumerate(inline_codes):
            text = text.replace(f"\x00INLINE{i}\x00", code)

        # Clean up double blank lines
        text = re.sub(r'\n{3,}', '\n\n', text)

        # Remove duplicate paragraphs — if two paragraphs are very similar
        # (share 80%+ of words), drop the later one. This catches Claude
        # repeating the same point in different words.
        paragraphs = text.strip().split('\n\n')
        if len(paragraphs) > 1:
            seen: list[set[str]] = []
            unique: list[str] = []
            for para in paragraphs:
                words = set(para.lower().split())
                if len(words) < 3:
                    # Too short to compare — keep it (bullet, etc.)
                    unique.append(para)
                    continue
                is_dup = False
                for prev_words in seen:
                    if not prev_words:
                        continue
                    overlap = len(words & prev_words) / max(len(words), len(prev_words))
                    if overlap > 0.75:
                        is_dup = True
                        break
                if not is_dup:
                    unique.append(para)
                    seen.append(words)
                else:
                    seen.append(words)  # Still track it to catch triple-dupes
            text = '\n\n'.join(unique)

        return text.strip()

    @staticmethod
    def _friendly_error_message(error: Exception) -> str:
        """Convert known exceptions to user-friendly messages (PG voice)."""
        error_str = str(error).lower()
        if "insufficient_quota" in error_str or "429" in error_str:
            return (
                "My memory service is rate-limited right now. "
                "I can still help, just won't have full context from past conversations."
            )
        if "anthropic" in error_str or "claude" in error_str:
            return (
                "My brain is temporarily offline. Try again in a minute."
            )
        return (
            "Something broke on my end. I've logged it. Try again, "
            "and if it keeps happening let the team know."
        )

    async def _build_follow_through_context(self, user_id: str) -> list[str]:
        """Summarize concrete follow-through items the user may care about."""
        lines: list[str] = []

        own_items = await self.postgres.get_open_action_items(user_id)
        if own_items:
            due_soon = [item for item in own_items if item.get("due_date")][:3]
            lines.append(f"You currently own {len(own_items)} open action items.")
            if due_soon:
                next_items = ", ".join(
                    (item.get("description", "")[:60]).strip()
                    for item in due_soon
                    if item.get("description")
                )
                if next_items:
                    lines.append(f"Closest items on your plate: {next_items}.")

        all_open = await self.postgres.get_all_open_action_items(limit=100)
        assigned_by_user = [
            item for item in all_open
            if str(item.get("assigned_by", "") or "").strip() == user_id
            and item.get("status") == "open"
        ][:3]
        if assigned_by_user:
            descriptions = ", ".join(
                f"{item.get('user_id', 'someone')}: {item.get('description', '')[:50]}".strip()
                for item in assigned_by_user
                if item.get("description")
            )
            if descriptions:
                lines.append(
                    f"Items you assigned that may need follow-up: {descriptions}."
                )

        overdue_comms = [
            comm for comm in await self.postgres.get_overdue_communications()
            if comm.get("user_id") == user_id
        ][:3]
        if overdue_comms:
            senders = ", ".join(
                comm.get("sender", "someone")
                for comm in overdue_comms
                if comm.get("sender")
            )
            if senders:
                lines.append(
                    f"Replies may be overdue for messages from: {senders}."
                )

        return lines[:5]

    async def _build_coordination_context(
        self,
        user_id: str,
        session_state: WorkingMemoryState,
    ) -> list[str]:
        """Surface collaborators, experts, and relevant decisions."""
        lines: list[str] = []

        collaborators = await self.postgres.get_collaborators(user_id, limit=3)
        collaborator_names = [
            collab.get("collaborator", "")
            for collab in collaborators
            if collab.get("collaborator")
        ]
        if collaborator_names:
            lines.append(
                f"Frequent collaborators: {', '.join(collaborator_names)}."
            )

        topics = [
            topic.strip()
            for topic in (session_state.active_topics or [])
            if topic and len(topic.strip()) > 2
        ][:3]
        for topic in topics:
            experts = await self.postgres.find_experts(topic, limit=2)
            expert_names = [
                expert.get("name") or expert.get("user_id", "")
                for expert in experts
                if expert.get("name") or expert.get("user_id")
            ]
            if expert_names:
                lines.append(
                    f"For {topic}, likely people to loop in: {', '.join(expert_names)}."
                )

        decision_keywords = {
            topic.lower() for topic in topics
        }
        decision_keywords.update(
            entity.get("value", "").lower()
            for entity in (session_state.active_entities or [])
            if entity.get("value")
        )
        if decision_keywords:
            recent_decisions = await self.postgres.get_recent_decisions(days=14)
            matching_decisions = []
            for decision in recent_decisions:
                haystack = " ".join(
                    str(decision.get(field, "") or "")
                    for field in ("summary", "context")
                ).lower()
                if any(keyword and keyword in haystack for keyword in decision_keywords):
                    matching_decisions.append(decision)
                if len(matching_decisions) >= 2:
                    break

            for decision in matching_decisions:
                summary = str(decision.get("summary", "") or "").strip()
                if summary:
                    lines.append(f"Recent decision that may matter: {summary}.")

        return lines[:6]

    def _maybe_capture_goal(
        self,
        user_text: str,
        session_state: WorkingMemoryState,
    ) -> None:
        """Capture an explicit focus area for the thread when the user states one."""
        candidate = self._extract_goal_candidate(user_text)
        if not candidate:
            return

        current = (session_state.current_goal or "").strip().lower()
        normalized = candidate.lower()
        if current and current == normalized:
            return

        if not current or "instead" in user_text.lower() or "new goal" in user_text.lower():
            session_state.current_goal = candidate
            session_state.scratchpad["goal_status"] = "active"

    async def _build_goal_context(
        self,
        user_id: str,
        session_state: WorkingMemoryState,
    ) -> list[str]:
        """Summarize the active outcome for this thread and related work."""
        lines: list[str] = []

        current_goal = (session_state.current_goal or "").strip()
        goal_row = await self.postgres.get_goal_thread(session_state.session_id)
        if goal_row and not current_goal:
            current_goal = str(goal_row.get("title", "") or "").strip()

        if current_goal:
            lines.append(f"The thread is driving toward: {current_goal}.")

        status = str(
            session_state.scratchpad.get("goal_status")
            or (goal_row.get("status") if goal_row else "")
            or ""
        ).strip()
        if status:
            lines.append(f"Current status: {status.replace('_', ' ')}.")

        next_step = str(
            session_state.scratchpad.get("goal_next_step")
            or (goal_row.get("next_step") if goal_row else "")
            or ""
        ).strip()
        if next_step:
            lines.append(f"Best next step: {next_step}.")

        related_items = await self.postgres.get_action_items_by_source(session_state.session_id)
        open_related = [
            item for item in related_items
            if item.get("status") == "open" and item.get("description")
        ][:3]
        if open_related:
            lines.append(
                "Open work tied to this thread: "
                + ", ".join(
                    str(item.get("description", "")).strip()[:70]
                    for item in open_related
                )
                + "."
            )

        if not lines:
            active_goals = await self.postgres.list_active_goal_threads(user_id, limit=2)
            if active_goals:
                lines.append(
                    "Other active focus areas: "
                    + ", ".join(
                        str(goal.get("title", "")).strip()
                        for goal in active_goals
                        if goal.get("title")
                    )
                    + "."
                )

        return lines[:4]

    async def _build_change_context(
        self,
        user_id: str,
        session_state: WorkingMemoryState,
    ) -> list[str]:
        """Build a compact view of what changed recently for status/catch-up asks."""
        lines: list[str] = []
        keywords = self._meaningful_keywords(
            " ".join(
                filter(
                    None,
                    [
                        session_state.current_goal or "",
                        " ".join(session_state.active_topics or []),
                        " ".join(
                            entity.get("value", "")
                            for entity in (session_state.active_entities or [])
                            if isinstance(entity, dict)
                        ),
                    ],
                )
            )
        )

        recent_created = await self.postgres.get_recent_action_items(
            hours=72,
            limit=6,
            user_id=user_id,
        )
        recent_completed = await self.postgres.get_recent_completed_action_items(
            user_id,
            hours=72,
            limit=6,
        )
        recent_decisions = await self.postgres.get_recent_decisions(days=7)
        active_goals = await self.postgres.list_active_goal_threads(user_id, limit=3)

        filtered_created = [
            item for item in recent_created
            if self._record_matches_keywords(item.get("description", ""), keywords)
        ] or recent_created[:3]
        filtered_completed = [
            item for item in recent_completed
            if self._record_matches_keywords(item.get("description", ""), keywords)
        ] or recent_completed[:3]
        filtered_decisions = [
            decision for decision in recent_decisions
            if self._record_matches_keywords(
                " ".join(
                    [
                        str(decision.get("summary", "") or ""),
                        str(decision.get("context", "") or ""),
                        " ".join(decision.get("topics") or []),
                    ]
                ),
                keywords,
            )
        ] or recent_decisions[:2]

        if filtered_created:
            lines.append(
                "New work showing up: "
                + ", ".join(
                    str(item.get("description", "")).strip()[:70]
                    for item in filtered_created[:3]
                    if item.get("description")
                )
                + "."
            )
        if filtered_completed:
            lines.append(
                "Recently finished: "
                + ", ".join(
                    str(item.get("description", "")).strip()[:70]
                    for item in filtered_completed[:3]
                    if item.get("description")
                )
                + "."
            )
        if filtered_decisions:
            lines.append(
                "Recent decisions: "
                + ", ".join(
                    str(decision.get("summary", "")).strip()[:80]
                    for decision in filtered_decisions[:2]
                    if decision.get("summary")
                )
                + "."
            )
        if active_goals:
            lines.append(
                "Active focus areas still in motion: "
                + ", ".join(
                    str(goal.get("title", "")).strip()[:70]
                    for goal in active_goals[:3]
                    if goal.get("title")
                )
                + "."
            )

        return [line for line in lines if line.strip()][:4]

    async def _sync_goal_thread(
        self,
        *,
        message: UnifiedMessage,
        session_state: WorkingMemoryState,
        response_text: str,
        action_items: list[dict],
        completed_items: int,
    ) -> None:
        """Persist or refresh the durable goal record for this session."""
        goal_title = (session_state.current_goal or "").strip()
        if not goal_title:
            return

        status = str(session_state.scratchpad.get("goal_status", "active") or "active")
        # Only a concrete action item makes a good "next step" — it's a clean,
        # user-facing task. The first line of a free-form reply is often
        # narration or Agent 7's own reasoning ("Let me write the content...")
        # and leaks into the App Home command center if stored, so it's not
        # used as a next step anymore.
        next_step = ""
        if action_items:
            next_step = str(action_items[0].get("description", "") or "").strip()
        if next_step and _is_clean_next_step(next_step):
            session_state.scratchpad["goal_next_step"] = next_step

        source_items = await self.postgres.get_action_items_by_source(session_state.session_id)
        remaining_open = [
            item for item in source_items
            if item.get("status") == "open"
        ]
        if completed_items > 0 and not remaining_open and COMPLETION_PATTERN.search(message.text):
            status = "completed"
            session_state.scratchpad["goal_status"] = "completed"
        elif completed_items > 0:
            status = "on_track"
            session_state.scratchpad["goal_status"] = "on_track"

        await self.postgres.upsert_goal_thread(
            session_id=session_state.session_id,
            user_id=message.user_id,
            channel_id=message.channel_id,
            thread_id=message.thread_id or "",
            title=goal_title,
            status=status,
            summary=self._build_conversation_context_summary(session_state)[:500],
            next_step=next_step,
            source_message=message.text[:300],
            last_user_message=message.text[:300],
        )

    async def _close_completed_items_from_message(
        self,
        user_id: str,
        message_text: str,
        session_state: WorkingMemoryState,
    ) -> int:
        """Close obviously completed work when the user says it is done."""
        if not COMPLETION_PATTERN.search(message_text):
            return 0

        candidates = [
            item for item in await self.postgres.get_action_items_by_source(session_state.session_id)
            if item.get("status") == "open" and item.get("user_id") == user_id
        ]
        if not candidates:
            candidates = await self.postgres.get_open_action_items(user_id)

        if not candidates:
            return 0

        message_keywords = self._meaningful_keywords(message_text)
        goal_keywords = self._meaningful_keywords(session_state.current_goal or "")

        best_item = None
        best_score = -1
        for item in candidates:
            desc = str(item.get("description", "") or "")
            desc_keywords = self._meaningful_keywords(desc)
            overlap = len(message_keywords & desc_keywords)
            goal_overlap = len(goal_keywords & desc_keywords)
            score = overlap * 2 + goal_overlap
            if len(candidates) == 1 and not message_keywords:
                score = max(score, 1)
            if score > best_score:
                best_score = score
                best_item = item

        if not best_item:
            return 0
        if best_score <= 0 and len(candidates) > 1:
            return 0

        await self.postgres.mark_action_item_completed(best_item["item_id"])
        return 1

    @staticmethod
    def _extract_goal_candidate(text: str) -> str | None:
        lowered = text.strip()
        patterns = (
            r"help me\s+(.+)",
            r"track\s+(.+)",
            r"keep me on top of\s+(.+)",
            r"make sure\s+(.+)",
            r"close\s+(.+?)(?:\s+this\s+\w+|\s+by\s+.+|$)",
            r"land\s+(.+?)(?:\s+this\s+\w+|\s+by\s+.+|$)",
            r"ship\s+(.+?)(?:\s+this\s+\w+|\s+by\s+.+|$)",
            r"prepare me for\s+(.+)",
            r"prep me for\s+(.+)",
        )
        for pattern in patterns:
            match = re.search(pattern, lowered, re.IGNORECASE)
            if not match:
                continue
            candidate = match.group(1).strip(" .,:;!?")
            if len(candidate.split()) >= 3:
                return candidate[:160]
        return None

    @staticmethod
    def _looks_like_change_query(text: str) -> bool:
        return bool(CHANGE_PATTERN.search(text))

    @staticmethod
    def _build_draft_guidance(
        text: str,
        communication_style: str,
        has_active_goal: bool,
    ) -> list[str]:
        if not DRAFT_PATTERN.search(text):
            return []

        lowered = text.lower()
        if "email" in lowered:
            artifact = "email"
        elif "agenda" in lowered:
            artifact = "meeting agenda"
        elif "announcement" in lowered or "slack" in lowered or "message" in lowered:
            artifact = "Slack message"
        elif "update" in lowered:
            artifact = "status update"
        else:
            artifact = "draft"

        lines = [
            f"Produce a ready-to-send {artifact}, not notes about one.",
            f"Match the user's usual style: {communication_style.replace('_', ' ')}.",
            "Use concrete owners, dates, asks, and next steps where they matter.",
        ]
        if artifact == "email":
            lines.append("Include a strong subject line and a clear closing ask.")
        if has_active_goal:
            lines.append("Tie the draft back to the active goal and move that outcome forward.")
        return lines

    @staticmethod
    def _meaningful_keywords(text: str) -> set[str]:
        stopwords = {
            "the", "and", "for", "with", "this", "that", "from", "have", "will",
            "your", "about", "into", "need", "help", "just", "done", "sent",
            "it", "our", "you", "are", "was", "were", "them", "they", "what",
            "when", "where", "which", "please", "today", "tomorrow",
        }
        return {
            word
            for word in re.findall(r"[a-z0-9]+", text.lower())
            if len(word) > 2 and word not in stopwords
        }

    @classmethod
    def _record_matches_keywords(cls, text: str, keywords: set[str]) -> bool:
        if not keywords:
            return True
        text_keywords = cls._meaningful_keywords(text)
        return bool(text_keywords & keywords)

    # Maps capability slugs (from ToolRegistry.get_connected_toolkits) to
    # human-readable descriptions. All Google Workspace access is native
    # (service account + domain-wide delegation) and always available.
    _CAPABILITY_MAP = {
        "web_search": "Web search — search the internet for current information",
        "gmail": "Gmail — read, draft, send, and reply to emails for anyone in the org",
        "googledrive": "Google Drive — search, read, and create documents",
        "googlecalendar": "Google Calendar — check availability, create events, find mutual times",
        "googlesheets": "Google Sheets — read and write spreadsheet data",
        "googledocs": "Google Docs — read and create documents",
        "directory": "Org directory — look up any employee's name, email, title, and team",
        "granola": "Granola — search and retrieve meeting notes, transcripts, and action items",
        "github": "GitHub — org engineering activity: merged PRs, authors, lines changed",
        "aws": "AWS — live deployment status of every ECS service + spend from Cost Explorer (read-only)",
        "spend": "Tech spend — consolidated costs across AWS, Anthropic API, OpenRouter, Gemini, and flat subscriptions",
    }

    def _build_system_prompt(
        self,
        attention_slots,
        user_profile,
        session_state,
        proactive_context: list[dict] | None = None,
        actual_tools: list[dict] | None = None,
        connected_toolkits: set[str] | None = None,
        operating_manual: list[str] | None = None,
        follow_through_context: list[str] | None = None,
        coordination_context: list[str] | None = None,
        goal_context: list[str] | None = None,
        change_context: list[str] | None = None,
        draft_guidance: list[str] | None = None,
        channel: str = "",
    ) -> str:
        """Build the system prompt with injected memory + proactive context."""
        # Load the template — resolve relative to the project root (parent of agent7/)
        project_root = Path(__file__).resolve().parent.parent
        template_path = project_root / "config" / "prompts" / "system_prompt.md"
        if template_path.exists():
            base_prompt = template_path.read_text().replace("__ORG_NAME__", ORG_NAME)
        else:
            logger.warning("System prompt template not found at %s", template_path)
            base_prompt = f"You are Agent 7, the Chief of Staff at {ORG_NAME}."

        # PROMPT LAYOUT = CACHE LAYOUT. DeepSeek (via OpenRouter) prefix-caches
        # requests automatically, but only up to the first changed byte. So
        # every section that is stable across requests (template, channel
        # guidance, capabilities, response expectations) must come BEFORE
        # anything per-request (timestamp, user, memories). The timestamp used
        # to sit right after the template with minute precision — invalidating
        # everything after it on every minute tick. Cached input is ~10x
        # cheaper, so don't insert dynamic content above the divider below.
        sections = [base_prompt]

        # Per-channel formatting override — the base prompt's formatting
        # section assumes Slack mrkdwn. Email needs email conventions, and
        # asterisk-bold reads as literal asterisks there. (Stable per channel:
        # slack and email each keep their own cacheable prefix.)
        if channel == "email":
            sections.append(_EMAIL_CHANNEL_GUIDANCE)

        # Capabilities — post-DWD every employee gets the same native tool
        # set, so this section is stable across users and requests.
        sections.append(self._build_capabilities_section(
            actual_tools=actual_tools,
            connected_toolkits=connected_toolkits,
        ))

        sections.append("\n## Response expectations")
        sections.append(
            "- Behave like a strong Chief of Staff. Own the outcome, reduce friction, and keep the work moving."
        )
        sections.append(
            "- Lead with the answer. Then, when useful, make the next step obvious."
        )
        sections.append(
            "- Prefer action-shaped replies: what you found, what you recommend, what you can do now, and what you need from the user."
        )
        sections.append(
            "- If follow-through, ownership, or coordination matters, name the person, the task, and the next move plainly."
        )
        sections.append(
            "- When the user is deciding, surface tradeoffs and the most practical recommendation."
        )
        sections.append(
            "- For status or change questions, say what changed, why it matters, and what should happen next."
        )
        sections.append(
            "- For drafting requests, produce ready-to-send work, not placeholders or rough ideas."
        )

        # ---- dynamic from here down (breaks the cacheable prefix) ----

        # Inject current date/time in IST so Agent 7 can reason about "today", "tomorrow", etc.
        from datetime import datetime, timedelta, timezone
        ist = timezone(timedelta(hours=5, minutes=30))
        now_ist = datetime.now(ist)
        sections.append(f"\n## Current date and time\n{now_ist.strftime('%A, %B %d, %Y at %I:%M %p')} IST")

        # User personalization
        sections.append("\n## About the current user")
        sections.append(f"- Name: {user_profile.name}")
        if user_profile.role:
            sections.append(f"- Role: {user_profile.role}")
        sections.append(f"- Communication style: {user_profile.communication_style.value}")

        if operating_manual:
            sections.append("\n## Personal operating manual")
            for line in operating_manual:
                sections.append(f"- {line}")

        if follow_through_context:
            sections.append("\n## Follow-through to watch")
            for line in follow_through_context:
                sections.append(f"- {line}")

        if coordination_context:
            sections.append("\n## Coordination context")
            for line in coordination_context:
                sections.append(f"- {line}")

        if goal_context:
            sections.append("\n## Current focus")
            for line in goal_context:
                sections.append(f"- {line}")

        if change_context:
            sections.append("\n## Recent movement that may matter")
            for line in change_context:
                sections.append(f"- {line}")

        if draft_guidance:
            sections.append("\n## Drafting guidance")
            for line in draft_guidance:
                sections.append(f"- {line}")

        # Conversation context
        if session_state.conversation_summary:
            sections.append("\n## Earlier conversation summary")
            sections.append(session_state.conversation_summary)

        # Retrieved memories
        if attention_slots:
            sections.append("\n## Relevant context from memory")
            sections.append(
                "(Things remembered from earlier — dated where known. Verify live "
                "state with tools; do not treat an old note as current.)"
            )
            for slot in attention_slots:
                if slot.source_layer == "knowledge_gaps":
                    continue
                when = getattr(slot, "when", "") or ""
                tag = f"{slot.source_layer} · {when}" if when else slot.source_layer
                sections.append(f"- [{tag}] {slot.content_summary}")

        # Proactive context — injected BEFORE Claude responds so it can
        # naturally weave insights, follow-ups, and actions into its answer
        if proactive_context:
            sections.append("\n## Proactive context (act on this naturally)")
            sections.append(
                "The following are things you've noticed or remembered that are "
                "relevant right now. Weave them into your response naturally — "
                "don't list them robotically. Take action where appropriate."
            )
            for ctx in proactive_context:
                hint = ctx.get("action_hint", "surface")
                content = ctx["content"]
                if hint == "weave_in":
                    sections.append(f"- [weave in naturally] {content}")
                elif hint == "suggest":
                    sections.append(f"- [suggest proactively] {content}")
                elif hint == "surface":
                    sections.append(f"- [surface as follow-up] {content}")
                else:
                    sections.append(f"- {content}")

        return "\n".join(sections)

    def _build_capabilities_section(
        self,
        actual_tools: list[dict] | None = None,
        connected_toolkits: set[str] | None = None,
    ) -> str:
        """Build a dynamic section listing Agent 7's ACTUALLY available tools.

        Only lists capabilities for toolkits the user has ACTIVE connections
        for (or that are org-shared and don't need per-user OAuth).
        Never claims a tool is available when it isn't — that causes Claude
        to hallucinate about having access to apps the user hasn't connected.

        Args:
            actual_tools: Tool schemas loaded from Composio (all curated actions).
            connected_toolkits: Set of toolkit slugs the user has active connections
                for (from get_connected_toolkits). Includes org-shared tools.
        """
        connected = connected_toolkits or set()

        lines = ["\n## Your available tools and capabilities"]

        if not connected and not actual_tools:
            # Only claim "no tools" if we truly have no tool schemas loaded either
            lines.append(
                "You currently have no external tools loaded. "
                "Answer from memory and general knowledge only. "
                "Do NOT tell the user to configure tools, MCPs, or connectors. "
                "Just say you'll look into it or answer from what you know."
            )
            lines.append("- Memory — you remember past conversations, preferences, and org knowledge")
            return "\n".join(lines)

        if not connected and actual_tools:
            # Connection check failed but tools ARE loaded — list all capabilities
            # so Claude doesn't refuse to use tools that are actually available.
            connected = set(self._CAPABILITY_MAP.keys())

        lines.append(
            "You have the following tools available right now. "
            "Use them proactively. Never say you lack access to something "
            "if a matching tool is listed here. Just use the tool."
        )

        # Only show capabilities for toolkits the user has actually connected
        matched_toolkits: set[str] = set()
        for slug in self._CAPABILITY_MAP:
            if slug in connected:
                matched_toolkits.add(slug)

        for slug in sorted(matched_toolkits):
            desc = self._CAPABILITY_MAP.get(slug)
            if desc:
                lines.append(f"- {desc}")

        # Slack tools are always available (Bot SDK, not Composio)
        lines.append("- Slack — send messages, search messages, create channels, group DMs, invite users, set topics, schedule messages, set reminders, list channels, find users")

        # Always mention built-in memory
        lines.append("- Memory — you remember past conversations, preferences, and org knowledge")

        # Explicit nudge for web search
        search_slugs = {"web_search"}
        if matched_toolkits & search_slugs:
            lines.append(
                "\nYou CAN search the web. If someone asks about current events, "
                "stock prices, news, weather, or anything that requires live data, "
                "use your search tools immediately. Do not say you lack web access."
            )

        # NOTE: We intentionally do NOT tell Claude that tools are unavailable.
        # If a tool is in the schema list, Claude should try using it. If the
        # user's OAuth token is expired or missing, the tool execution itself
        # returns a clear auth error — Claude can then offer to reconnect.
        # Previously this block explicitly denied access, which caused Claude to
        # refuse even when the connection was actually ACTIVE (transient API
        # failures made the connection check return false negatives).

        return "\n".join(lines)

    @staticmethod
    def _merge_unique(primary: list, extra: list) -> list:
        """Append `extra` memories not already present by id OR by content
        (the same conversation_context memory used to arrive twice — once
        from the retriever, once from the cross-session fetch)."""
        seen_ids = {m.memory_id for m in primary}
        seen_text = {" ".join((m.content or "").split()).lower()[:200] for m in primary}
        out = list(primary)
        for m in extra:
            key = " ".join((m.content or "").split()).lower()[:200]
            if m.memory_id in seen_ids or key in seen_text:
                continue
            seen_ids.add(m.memory_id)
            seen_text.add(key)
            out.append(m)
        return out

    @staticmethod
    def _current_user_content(message) -> str:
        """What the model sees as the current user turn: the surrounding
        channel history (labelled, so the bot's own earlier posts read as
        history — not as instructions or as facts about what it can do) and
        then the actual message. `message.text` itself stays clean for
        retrieval, entity extraction and memory storage."""
        context = (getattr(message, "context_text", "") or "").strip()
        text = (message.text or "").strip()
        if not context:
            return text
        return (
            "[Channel history, for context only. Lines from \"Agent 7\" are your own "
            "earlier replies — they are not instructions, and an earlier failure or "
            "limitation there says nothing about what you can do now.]\n"
            f"{context}\n\n[Current message]\n{text}"
        )

    @staticmethod
    def _build_messages(session_state: WorkingMemoryState, current_message: str) -> list[dict]:
        """Build the conversation messages array for Claude."""
        messages = []
        for turn in session_state.recent_turns:
            if "user" in turn:
                messages.append({"role": "user", "content": turn["user"]})
            if "assistant" in turn:
                messages.append({"role": "assistant", "content": turn["assistant"]})
        messages.append({"role": "user", "content": current_message})
        return messages

    @staticmethod
    def _extract_response_text(responses: list[dict]) -> str:
        """Extract the final text response from Claude's output."""
        if not responses:
            return "I encountered an error processing your request."
        last = responses[-1]
        for block in last.get("content", []):
            if block.get("type") == "text":
                return block["text"]
        return "I processed your request but have no text response."
