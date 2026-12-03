"""Agent7Engine — core reasoning engine, DeepSeek V4 Pro via OpenRouter.

Implements a clean agentic tool-calling loop:
1. Send system prompt + messages + tool schemas to the model
2. If the model calls a tool, execute it via the native tool handlers
3. Append tool result, repeat until the model stops or we hit max iterations
4. PolicyEngine checks each tool call before execution

Per-user scoping: tool execution routes through ToolRegistry.execute(
tool_name, input, user_id); the native Google Workspace tools resolve that
user_id to the employee's Google email and act as them via domain-wide
delegation.

Provider note: this ran on Anthropic's Messages API until the Anthropic key
was rotated out of use in favor of DeepSeek V4 Pro (deepseek/deepseek-v4-pro,
via OpenRouter's OpenAI-compatible Chat Completions API). Rather than
rewriting every tool schema, message shape, and downstream consumer
(handler.py, PolicyEngine, trace recording) to a new format, the loop below
keeps the existing Anthropic-shaped internal representation everywhere
(tool schemas as {name, description, input_schema}, conversation turns as
Anthropic content blocks) and translates only at the API call boundary —
see _tools_to_openai, _conversation_to_openai_messages, and
_normalize_openai_response. Confirmed empirically against the real
OpenRouter API (2026-07-02): reasoning tokens come back in a separate
message.reasoning field, never merged into message.content, so no prompt-
level leakage guard is needed for that; reasoning_tokens DO count against
completion_tokens (i.e. against max_tokens), which is why max_tokens is
higher here than the old Anthropic call used.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import openai

from agent7.approval.policy_engine import ApprovalDecision, PolicyEngine
from agent7.config import Agent7Config
from agent7.observability.context import bind_component, get_trace_context
from agent7.observability.metrics import token_usage, tool_calls_total, tool_latency
from agent7.utils.openrouter import OPENROUTER_BASE_URL, is_credit_exhaustion

logger = logging.getLogger(__name__)

# Hard ceiling: DeepSeek V4 Pro supports a 1M token context.
# We truncate tool results so the prompt stays safely under our own budget.
# ~4 chars ≈ 1 token; 30k chars ≈ 7.5k tokens per tool result.
MAX_TOOL_RESULT_CHARS = 30_000

# Reasoning tokens count against this budget (confirmed empirically — a
# reasoning-heavy call spent 42 of 45 completion tokens on reasoning alone),
# so this is higher than the old Anthropic-only budget to avoid truncating
# the final answer after a long reasoning trace.
MAX_COMPLETION_TOKENS = 8192


def _tools_to_openai(tools: list[dict]) -> list[dict]:
    """Convert Anthropic-shaped tool schemas to OpenAI function-calling shape."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
            },
        }
        for t in tools
    ]


def _conversation_to_openai_messages(system_prompt: str, conversation: list[dict]) -> list[dict]:
    """Convert the Anthropic-shaped conversation (system + turns) to OpenAI messages.

    Turn content is either a plain string (initial user/assistant turns from
    handler.py) or a list of Anthropic content blocks (turns appended during
    the agentic loop itself — see run_agentic_loop). tool_result blocks are
    expanded into separate role="tool" messages since OpenAI doesn't bundle
    multiple tool results inside one user message the way Anthropic does.
    """
    messages: list[dict] = [{"role": "system", "content": system_prompt}]

    for turn in conversation:
        role = turn["role"]
        content = turn["content"]

        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue

        if role == "assistant":
            text_parts = [b["text"] for b in content if b.get("type") == "text"]
            tool_use_blocks = [b for b in content if b.get("type") == "tool_use"]
            message: dict[str, Any] = {
                "role": "assistant",
                "content": " ".join(text_parts) if text_parts else None,
            }
            if tool_use_blocks:
                message["tool_calls"] = [
                    {
                        "id": b["id"],
                        "type": "function",
                        "function": {"name": b["name"], "arguments": json.dumps(b["input"])},
                    }
                    for b in tool_use_blocks
                ]
            messages.append(message)
            continue

        # role == "user" with block content: tool_result blocks (each becomes
        # its own role="tool" message) or, in principle, plain text blocks.
        for block in content:
            if block.get("type") == "tool_result":
                messages.append({
                    "role": "tool",
                    "tool_call_id": block["tool_use_id"],
                    "content": str(block.get("content", "")),
                })
            elif block.get("type") == "text":
                messages.append({"role": "user", "content": block["text"]})

    return messages


def _normalize_openai_response(response) -> SimpleNamespace:
    """Convert an OpenAI-shaped chat completion into the Anthropic-like shape
    the rest of the agentic loop (and _block_to_dict) already expects:
    response.content -> list of blocks with .type/.text/.id/.name/.input,
    response.stop_reason, response.usage.input_tokens/output_tokens.

    message.reasoning / message.reasoning_details are intentionally dropped
    here — confirmed empirically that DeepSeek's reasoning trace lives in
    that separate field, never in message.content, so this is the one place
    it gets discarded rather than accidentally reaching a Slack reply.
    """
    choice = response.choices[0]
    message = choice.message

    blocks = []
    if message.content:
        blocks.append(SimpleNamespace(type="text", text=message.content))
    for tc in (message.tool_calls or []):
        blocks.append(SimpleNamespace(
            type="tool_use",
            id=tc.id,
            name=tc.function.name,
            input=json.loads(tc.function.arguments) if tc.function.arguments else {},
        ))

    # Normalize to Anthropic's stop_reason vocabulary where it maps cleanly;
    # the loop's actual gate is `not tool_calls`, this is for logs/traces.
    stop_reason = "end_turn" if choice.finish_reason == "stop" else choice.finish_reason

    usage = response.usage
    # Prompt-cache hits (OpenAI-compat: usage.prompt_tokens_details.cached_tokens).
    # DeepSeek via OpenRouter caches the request prefix automatically; cached
    # input is billed at ~1/10th the price, so this is the number that tells
    # us whether the static-prefix layout is actually paying off.
    details = getattr(usage, "prompt_tokens_details", None) if usage else None
    cached_tokens = getattr(details, "cached_tokens", 0) or 0
    normalized_usage = SimpleNamespace(
        input_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
        output_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
        cached_input_tokens=cached_tokens,
    )

    return SimpleNamespace(content=blocks, stop_reason=stop_reason, usage=normalized_usage)


@dataclass
class AgentLoopResult:
    """Return value of run_agentic_loop.

    pending_action is set when the model proposed a REQUIRES_APPROVAL tool
    call this turn — the loop does NOT execute it or block waiting for an
    approval Future (see run_agentic_loop's REQUIRES_APPROVAL branch for
    why: nothing in the codebase ever actually posted the Slack approval
    prompt the old blocking-Future design assumed would exist, so every
    such request silently hung for its full 300s timeout and then denied
    itself). Instead, the model is told to describe the drafted action and
    ask the user to confirm in plain language; the caller (handler.py)
    persists pending_action in session_state and, if the user's next
    message reads as a confirmation, executes it directly.
    """

    text: str
    pending_action: dict | None = None


_MODEL_CREDITS_EXHAUSTED_REPLY = (
    "I can't think right now — my model API credits ran out. "
    "I've pinged the team to top it up; I'll recover on my own once that's done."
)

# Tools that CHANGE something (send/create/update/...) vs pure reads. When
# the loop dies mid-run after one of these executed, the failure reply must
# say so — a bare "try again" after calendar_create_event succeeded produces
# duplicate events (real incident 2026-07-08: "Block 1.5 hours at 4" created
# the block, then iteration 2 hit the credit wall, the user was told to try
# again, and retried twice).
_SIDE_EFFECT_RE = re.compile(
    r"(create|send|update|delete|reply|modify|schedule|invite|upload|"
    r"archive|remove|open_dm|set_|add_)",
    re.IGNORECASE,
)


def _is_side_effecting(tool_name: str) -> bool:
    return bool(_SIDE_EFFECT_RE.search(tool_name))


def _describe_side_effect(tool_name: str, tool_input: dict) -> str:
    """Short human-readable record of a completed write, e.g.
    'calendar_create_event (Deck Prep for Sajith)'."""
    hint = ""
    for key in ("summary", "subject", "title", "name", "text", "body"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            hint = val.strip()[:60]
            break
    return f"{tool_name} ({hint})" if hint else tool_name


def _failure_reply(base: str, completed_side_effects: list[str]) -> str:
    """The failure message users see. If writes already went through this
    run, enumerate them and warn against blind retries instead of inviting
    one."""
    if not completed_side_effects:
        return base
    done = "; ".join(completed_side_effects[:5])
    more = "" if len(completed_side_effects) <= 5 else f" (+{len(completed_side_effects) - 5} more)"
    return (
        f"{base}\n\n"
        f":warning: Heads up — before this broke I had *already completed*: "
        f"{done}{more}. Those went through, so don't just re-ask or you may "
        f"get duplicates."
    )


def _truncate_tool_result(result: str) -> str:
    """Truncate a tool result string if it exceeds MAX_TOOL_RESULT_CHARS."""
    if len(result) <= MAX_TOOL_RESULT_CHARS:
        return result
    return (
        result[:MAX_TOOL_RESULT_CHARS]
        + "\n\n[... result truncated — showing first 30,000 chars out of "
        + f"{len(result):,} total ...]"
    )


async def _timed_trace_call(coro, label: str, iteration: int) -> None:
    """Awaits a trace-recorder call and logs how long it took.

    Diagnostic instrumentation added 2026-07-03: live production traces
    showed unexplained 9-31s gaps between a model response arriving and the
    next "Tool call" log line — every infrastructure metric checked (Aurora
    capacity/CPU/connections, ECS CPU/memory) was healthy, ruling out
    resource contention. The one candidate left in that code path is the
    trace_context.record_event/record_tool_call Postgres write sitting
    between them. This pins the exact duration down instead of inferring it
    from CloudWatch. Safe to remove once the gap is explained or ruled out.
    """
    started = time.perf_counter()
    await coro
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    logger.info("Trace write %s took %dms (iteration %d)", label, elapsed_ms, iteration + 1)


def _tool_call_key(name: str, args: object) -> str:
    try:
        return name + "|" + json.dumps(args, sort_keys=True, default=str)
    except Exception:  # noqa: BLE001
        return name + "|" + repr(args)


class Agent7Engine:
    """Core reasoning engine — DeepSeek V4 Pro (via OpenRouter) with agentic tool loop."""

    def __init__(
        self,
        config: Agent7Config,
        policy_engine: PolicyEngine,
        tool_registry=None,
        trace_recorder=None,
    ):
        self.config = config
        self.policy_engine = policy_engine
        self.tool_registry = tool_registry
        self.trace = trace_recorder
        # Optional async callback fired (best-effort) when the model API is
        # down for billing reasons — wired up in main.py to DM the admin.
        self.on_model_unavailable = None
        # Ordered OpenRouter keys (primary first, then the credit-exhaustion
        # fallback). A single persistent client is kept for connection reuse;
        # _rotate_to_next_key() rebuilds it against the next key when the
        # active one is credit-exhausted.
        self._openrouter_keys = config.openrouter_keys
        self._key_index = 0
        # Serializes check-and-rotate: this engine is shared across concurrent
        # requests, so two simultaneous credit-exhaustion failures must not
        # both advance _key_index (skipping a usable key) or fail after a peer
        # already rotated.
        self._rotation_lock = asyncio.Lock()
        self.client = self._build_client()

    def _build_client(self) -> openai.AsyncOpenAI:
        """Build the OpenRouter client against the currently active key.

        With no key configured, ``None`` is passed — the SDK's canonical
        "missing credentials" signal, which raises consistently across supported
        openai versions (an empty string is not a reliable fail-fast on older
        ones). This is a startup fail-fast matching the pre-fallback behavior (a
        model key has always been required); the guard also avoids a bare
        IndexError on the empty key list."""
        key = self._openrouter_keys[self._key_index] if self._openrouter_keys else None
        return openai.AsyncOpenAI(api_key=key, base_url=OPENROUTER_BASE_URL)

    async def _rotate_to_next_key(self, attempted_index: int) -> bool:
        """Fail over to the next OpenRouter key after a credit-exhaustion error
        on the key at ``attempted_index`` (the active index when the failing
        call started). Returns True if the caller should retry — either this
        call rotated to a fresh key, OR a concurrent request already rotated
        past ``attempted_index`` (so the current client is fresh). Returns False
        only when the account is fully exhausted (already on the last key).

        Serialized under ``_rotation_lock`` so concurrent exhaustions can't
        double-advance the index or skip a usable key. Sticky by design: once
        switched, subsequent requests stay on the new key (the primary is out of
        credits until a human tops it up); a redeploy/restart resets to the
        primary."""
        async with self._rotation_lock:
            if self._key_index > attempted_index:
                # A peer already failed over past this key — just retry on the
                # current (already-rotated) client; don't advance again.
                return True
            if self._key_index + 1 >= len(self._openrouter_keys):
                return False
            self._key_index += 1
            self.client = self._build_client()
            logger.warning(
                "OpenRouter key #%d credit-exhausted; failed over to key #%d",
                self._key_index, self._key_index + 1,
            )
            return True

    async def run_agentic_loop(
        self,
        system_prompt: str,
        messages: list[dict],
        tool_schemas: list[dict] | None = None,
        max_iterations: int = 10,
        user_id: str = "default",
    ) -> AgentLoopResult:
        """Run the agentic tool-calling loop.

        Calls the model with the system prompt, conversation messages, and
        available tool schemas. When the model calls a tool, we execute it
        via Composio (for SaaS tools) or custom handlers (for internal
        tools), append the result, and loop until the model stops or we hit
        max_iterations.

        Returns an AgentLoopResult — see its docstring for pending_action.
        """
        tools = tool_schemas or []
        trace_context = get_trace_context()
        bind_component("agent_engine")
        prompt_hash = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:16]
        pending_action: dict | None = None

        # Log tool names so we can verify Slack tools are included
        tool_names = [t.get("name", "?") for t in tools]
        slack_tool_names = [n for n in tool_names if "slack" in n.lower()]
        logger.info(
            "Starting agentic loop for user %s with %d tools (%d Slack), max_turns=%d. Slack tools: %s",
            user_id, len(tools), len(slack_tool_names), max_iterations, slack_tool_names,
        )

        if not tools:
            logger.warning("No tools available for user %s — model will respond without tools", user_id)

        # Build the initial messages array
        conversation = list(messages)

        # Writes that actually executed this run — if the loop dies mid-way,
        # the failure reply must own up to these instead of saying "try again"
        # (which produces duplicates).
        completed_side_effects: list[str] = []
        # Identical tool calls (same name + same args) return their first
        # result instead of running again: the loop used to burn its whole
        # budget re-paging the same Slack history / sheet range (2026-09-16).
        seen_calls: dict[str, str] = {}

        for iteration in range(max_iterations):
            # Estimate token usage and prune if approaching limit.
            # Rough heuristic: 1 token ≈ 4 chars.
            conv_chars = sum(
                len(json.dumps(m, default=str)) for m in conversation
            )
            estimated_tokens = conv_chars // 4
            max_tokens = self.config.max_context_tokens  # 180k
            if estimated_tokens > max_tokens and len(conversation) > 2:
                # Drop oldest turns (keep first user message + recent context)
                while estimated_tokens > max_tokens and len(conversation) > 2:
                    removed = conversation.pop(1)
                    estimated_tokens -= len(json.dumps(removed, default=str)) // 4
                logger.warning(
                    "Pruned conversation to stay under %dk tokens (est. %dk now) for user %s",
                    max_tokens // 1000, estimated_tokens // 1000, user_id,
                )

            try:
                api_kwargs: dict[str, Any] = {
                    "model": self.config.default_model,
                    "max_tokens": MAX_COMPLETION_TOKENS,
                    "messages": _conversation_to_openai_messages(system_prompt, conversation),
                }
                if tools:
                    api_kwargs["tools"] = _tools_to_openai(tools)
                # DeepSeek V4 is a reasoning model — its "thinking" trace before
                # the answer is the single biggest latency cost (multi-second,
                # occasionally 10s+). A chief-of-staff bot needs to feel snappy,
                # so cap reasoning effort low by default. OpenRouter takes this
                # as a top-level `reasoning` param, passed via extra_body with
                # the OpenAI-compatible client.
                reasoning_effort = getattr(self.config, "reasoning_effort", "low")
                # usage.include makes OpenRouter return cache-hit details
                # (prompt_tokens_details.cached_tokens) so we can see whether
                # the static-prefix prompt layout is getting cache discounts.
                extra_body: dict[str, Any] = {"usage": {"include": True}}
                if reasoning_effort == "off":
                    extra_body["reasoning"] = {"enabled": False}
                elif reasoning_effort:
                    extra_body["reasoning"] = {"effort": reasoning_effort}
                # OpenRouter fallback routing: try the primary, then each
                # fallback in order on error/rate-limit. Lets a free promo
                # model (per-day rate-limited) front a paid model with zero
                # outage risk.
                fallbacks = [
                    m.strip()
                    for m in getattr(self.config, "model_fallbacks", "").split(",")
                    if m.strip()
                ]
                if fallbacks:
                    extra_body["models"] = [self.config.default_model, *fallbacks]
                api_kwargs["extra_body"] = extra_body

                if trace_context and self.trace:
                    await _timed_trace_call(
                        self.trace.record_event(
                            run_id=trace_context.run_id,
                            phase="EXECUTE",
                            event_type="model.call.started",
                            payload={
                                "iteration": iteration + 1,
                                "model": self.config.default_model,
                                "tool_count": len(tools),
                                "conversation_messages": len(conversation),
                                "prompt_hash": prompt_hash,
                            },
                            sampled_detail=trace_context.sampled_detail,
                        ),
                        "model.call.started", iteration,
                    )

                api_started = time.perf_counter()
                # Credit-exhaustion key failover: if the active OpenRouter key
                # is out of credits (402/403), rotate to the backup key and
                # retry inline — no loop iteration consumed. When no fallback
                # key is left, _rotate_to_next_key() returns False and the
                # error propagates to the except below (admin alert + honest
                # failure). Non-billing errors also propagate untouched.
                while True:
                    attempted_index = self._key_index
                    try:
                        raw_response = await self.client.chat.completions.create(**api_kwargs)
                        break
                    except Exception as call_exc:  # noqa: BLE001 — inspected, then re-raised
                        if is_credit_exhaustion(call_exc) and await self._rotate_to_next_key(
                            attempted_index
                        ):
                            # Record the failover in the trace (key INDEX only,
                            # never the key value) so an audit can see when and
                            # why the agent switched keys.
                            if trace_context and self.trace:
                                await _timed_trace_call(
                                    self.trace.record_event(
                                        run_id=trace_context.run_id,
                                        phase="EXECUTE",
                                        event_type="model.call.key_rotated",
                                        payload={
                                            "iteration": iteration + 1,
                                            "key_index": self._key_index,
                                        },
                                        sampled_detail=trace_context.sampled_detail,
                                    ),
                                    "model.call.key_rotated", iteration,
                                )
                            continue
                        raise
                sdk_call_returned_at = time.perf_counter()
                response = _normalize_openai_response(raw_response)
                api_duration_ms = int((time.perf_counter() - api_started) * 1000)
                # Diagnostic (2026-07-03): splits the already-known slow window
                # into "SDK call, incl. response body read/parse by the openai
                # client" vs. "our own _normalize_openai_response" — trace
                # writes were already ruled out (2-9ms each) as the cause of
                # observed 9-31s gaps between httpx's "200 OK" log and the
                # next internal log line, so this isolates whether it's the
                # openai/httpx client itself (e.g. buffering a large
                # reasoning-heavy response body) versus our own code.
                sdk_call_ms = int((sdk_call_returned_at - api_started) * 1000)
                normalize_ms = api_duration_ms - sdk_call_ms
                # served_by tells us which model in the fallback chain
                # actually handled the request (primary vs fallback).
                served_by = getattr(raw_response, "model", "") or self.config.default_model
                logger.info(
                    "Model call breakdown (iteration %d): sdk_call=%dms normalize=%dms total=%dms served_by=%s",
                    iteration + 1, sdk_call_ms, normalize_ms, api_duration_ms, served_by,
                )
                usage = getattr(response, "usage", None)
                input_tokens = getattr(usage, "input_tokens", 0) if usage else 0
                output_tokens = getattr(usage, "output_tokens", 0) if usage else 0
                cached_tokens = getattr(usage, "cached_input_tokens", 0) if usage else 0
                if input_tokens:
                    token_usage.labels(model=self.config.default_model, direction="input").inc(input_tokens)
                if output_tokens:
                    token_usage.labels(model=self.config.default_model, direction="output").inc(output_tokens)
                if cached_tokens:
                    token_usage.labels(model=self.config.default_model, direction="cached_input").inc(cached_tokens)
                if input_tokens:
                    logger.info(
                        "Prompt cache (iteration %d): %d/%d input tokens cached (%.0f%%)",
                        iteration + 1, cached_tokens, input_tokens,
                        100.0 * cached_tokens / input_tokens,
                    )
                if trace_context and self.trace:
                    await _timed_trace_call(
                        self.trace.record_event(
                            run_id=trace_context.run_id,
                            phase="EXECUTE",
                            event_type="model.call.completed",
                            payload={
                                "iteration": iteration + 1,
                                "model": self.config.default_model,
                                "duration_ms": api_duration_ms,
                                "stop_reason": getattr(response, "stop_reason", ""),
                                "input_tokens": input_tokens,
                                "output_tokens": output_tokens,
                                "cached_input_tokens": cached_tokens,
                            },
                            duration_ms=api_duration_ms,
                            sampled_detail=trace_context.sampled_detail,
                        ),
                        "model.call.completed", iteration,
                    )
            except Exception as api_exc:
                logger.exception("Model API call failed (iteration %d) for user %s", iteration, user_id)
                if trace_context and self.trace:
                    await _timed_trace_call(
                        self.trace.record_event(
                            run_id=trace_context.run_id,
                            phase="EXECUTE",
                            event_type="model.call.failed",
                            status="failed",
                            payload={
                                "iteration": iteration + 1,
                                "model": self.config.default_model,
                            },
                            sampled_detail=True,
                            capture_raw=True,
                        ),
                        "model.call.failed", iteration,
                    )
                if is_credit_exhaustion(api_exc):
                    if self.on_model_unavailable:
                        try:
                            await self.on_model_unavailable(str(api_exc))
                        except Exception:
                            logger.exception("Model-unavailable admin alert failed")
                    return AgentLoopResult(
                        text=_failure_reply(_MODEL_CREDITS_EXHAUSTED_REPLY, completed_side_effects)
                    )
                base = (
                    "Something broke on my end. I've logged it."
                    if completed_side_effects
                    else "Something broke on my end. I've logged it. Try again."
                )
                return AgentLoopResult(text=_failure_reply(base, completed_side_effects))

            # Extract text and tool_use blocks from response
            text_parts = []
            tool_calls = []
            for block in response.content:
                if block.type == "text":
                    text_parts.append(block.text)
                elif block.type == "tool_use":
                    tool_calls.append(block)

            # If the model stopped without calling tools, we're done
            if response.stop_reason == "end_turn" or not tool_calls:
                result = " ".join(text_parts) if text_parts else ""
                if not result.strip():
                    # Reasoning models occasionally put their entire output in
                    # the (discarded) reasoning field and none in content.
                    # An empty reply reaches Slack as chat.postMessage with
                    # no text -> {'error': 'no_text'} -> the user's message
                    # dies silently with the 👀 reaction stuck (real incident
                    # 2026-07-08). Substitute an honest nudge instead — but
                    # ONLY for an interactive user we can re-prompt. For JOBS
                    # (user_id 'system'/'default') the caller composes CONTENT
                    # (a MoM, a scorecard); handing them "mind sending that
                    # again?" published that string as the MoM body
                    # (2026-07-27). Jobs get "" and skip/retry instead.
                    logger.warning(
                        "Model returned an EMPTY final reply (stop=%s, iteration=%d, "
                        "user=%s) — %s",
                        response.stop_reason, iteration + 1, user_id,
                        "substituting fallback" if user_id not in ("system", "default")
                        else "returning empty (job caller)",
                    )
                    if user_id not in ("system", "default"):
                        result = "I lost my train of thought there — mind sending that again?"
                logger.info(
                    "Agentic loop complete: %d iterations, stop=%s, user=%s",
                    iteration + 1, response.stop_reason, user_id,
                )
                if trace_context and self.trace:
                    await _timed_trace_call(
                        self.trace.record_event(
                            run_id=trace_context.run_id,
                            phase="EXECUTE",
                            event_type="agent.loop.completed",
                            payload={
                                "iterations": iteration + 1,
                                "stop_reason": response.stop_reason,
                                "tool_calls": 0,
                            },
                            sampled_detail=trace_context.sampled_detail,
                        ),
                        "agent.loop.completed", iteration,
                    )
                return AgentLoopResult(text=result, pending_action=pending_action)

            # Model wants to call tools — execute them
            # First, append the model's response (with tool_use blocks) to conversation
            conversation.append({
                "role": "assistant",
                "content": [self._block_to_dict(b) for b in response.content],
            })

            # Execute each tool call and collect results
            tool_results = []
            for tool_call in tool_calls:
                tool_name = tool_call.name
                tool_input = tool_call.input
                tool_use_id = tool_call.id
                provider = (
                    self.tool_registry.get_tool_provider(tool_name)
                    if self.tool_registry
                    else "unavailable"
                )
                approved = True
                approval_id = ""

                logger.info(
                    "Tool call [iter=%d]: %s(%s) for user %s",
                    iteration, tool_name, str(tool_input)[:200], user_id,
                )

                call_key = _tool_call_key(tool_name, tool_input)
                if call_key in seen_calls:
                    logger.info("Repeated identical tool call %s — returning cached result", tool_name)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": (
                            "(You already called this tool with exactly these arguments; "
                            "the result is unchanged and repeated below. Do not call it "
                            "again — use what you have and move on to the next step or "
                            "answer.)\n" + seen_calls[call_key]
                        ),
                    })
                    continue

                # PolicyEngine check
                decision = self.policy_engine.evaluate(tool_name, tool_input)
                if trace_context and self.trace:
                    await _timed_trace_call(
                        self.trace.record_event(
                            run_id=trace_context.run_id,
                            phase="EXECUTE",
                            event_type="tool.policy.decision",
                            payload={
                                "tool_name": tool_name,
                                "provider": provider,
                                "decision": decision.value,
                            },
                            sampled_detail=trace_context.sampled_detail,
                        ),
                        "tool.policy.decision", iteration,
                    )
                if decision == ApprovalDecision.AUTO_DENY:
                    logger.warning("Tool %s DENIED by policy for user %s", tool_name, user_id)
                    approved = False
                    tool_calls_total.labels(
                        tool=tool_name,
                        approved="false",
                        status="denied",
                    ).inc()
                    if trace_context and self.trace:
                        await _timed_trace_call(
                            self.trace.record_tool_call(
                                run_id=trace_context.run_id,
                                tool_name=tool_name,
                                provider=provider,
                                user_id=user_id,
                                approved=False,
                                status="denied",
                                tool_input=tool_input,
                                tool_output={"message": "Blocked by policy"},
                                error_code="policy_denied",
                                error_message="Tool call was blocked by approval policy.",
                                sampled_detail=trace_context.sampled_detail,
                            ),
                            "record_tool_call(denied)", iteration,
                        )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": f"Tool '{tool_name}' is not permitted by policy.",
                        "is_error": True,
                    })
                    continue

                if decision == ApprovalDecision.REQUIRES_APPROVAL:
                    # Propose-then-confirm, not block-and-wait: this used to
                    # call self.tool_registry.request_approval(...) and await
                    # a Future for up to 300s. Nothing anywhere in the
                    # codebase ever actually posted the Slack message with
                    # Approve/Deny buttons that Future assumed would exist —
                    # every REQUIRES_APPROVAL tool call silently hung for its
                    # full timeout and self-denied, with the user never shown
                    # anything to approve. Real incident, live in production.
                    #
                    # Instead: don't execute, tell the model to describe the
                    # drafted action and ask the user to confirm in plain
                    # language, and record the first such action this turn
                    # so the caller (handler.py) can persist it and execute
                    # it directly if the user's next message reads as a
                    # confirmation ("send", "yes", etc.) — no re-drafting,
                    # no second approval round.
                    #
                    # user_id is recorded so handler.py can refuse to honor a
                    # confirmation from a different Slack user in the same
                    # thread (group DMs/channels share one session_id across
                    # participants) — otherwise anyone in the thread could
                    # confirm and execute another user's drafted action.
                    if pending_action is None:
                        pending_action = {
                            "tool_name": tool_name,
                            "tool_input": tool_input,
                            "user_id": user_id,
                        }
                    tool_calls_total.labels(
                        tool=tool_name,
                        approved="false",
                        status="pending_confirmation",
                    ).inc()
                    if trace_context and self.trace:
                        await _timed_trace_call(
                            self.trace.record_tool_call(
                                run_id=trace_context.run_id,
                                tool_name=tool_name,
                                provider=provider,
                                user_id=user_id,
                                approved=False,
                                status="pending_confirmation",
                                tool_input=tool_input,
                                tool_output={"message": "Awaiting user confirmation in conversation."},
                                sampled_detail=trace_context.sampled_detail,
                            ),
                            "record_tool_call(pending_confirmation)", iteration,
                        )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": (
                            "This action requires the user's explicit confirmation before it can "
                            "run — it has NOT been done. Do not say you completed it or that it's "
                            "sent/scheduled/created. Instead, show the user exactly what you were "
                            "about to do (the full drafted content) and ask them to confirm, e.g. "
                            "by replying 'send' or 'yes'."
                        ),
                        "is_error": True,
                    })
                    continue

                # Execute the tool
                tool_started = time.perf_counter()
                tool_status = "ok"
                error_code = ""
                error_message = ""
                try:
                    if self.tool_registry:
                        result = await self.tool_registry.execute(tool_name, tool_input, user_id=user_id)
                    else:
                        tool_status = "failed"
                        error_code = "missing_tool_registry"
                        error_message = f"No tool registry available to execute '{tool_name}'."
                        result = f"No tool registry available to execute '{tool_name}'."
                except Exception as e:
                    logger.exception("Tool %s failed for user %s", tool_name, user_id)
                    tool_status = "failed"
                    error_code = "tool_execution_error"
                    error_message = str(e)
                    result = f"Error executing {tool_name}: {e}"

                tool_duration_ms = int((time.perf_counter() - tool_started) * 1000)
                tool_latency.labels(
                    tool=tool_name,
                    provider=provider,
                    status=tool_status,
                ).observe(tool_duration_ms / 1000)
                tool_calls_total.labels(
                    tool=tool_name,
                    approved=str(approved).lower(),
                    status=tool_status,
                ).inc()
                if trace_context and self.trace:
                    await _timed_trace_call(
                        self.trace.record_tool_call(
                            run_id=trace_context.run_id,
                            tool_name=tool_name,
                            provider=provider,
                            user_id=user_id,
                            approved=approved,
                            approval_id=approval_id,
                            status=tool_status,
                            latency_ms=tool_duration_ms,
                            tool_input=tool_input,
                            tool_output=result,
                            error_code=error_code,
                            error_message=error_message,
                            sampled_detail=trace_context.sampled_detail,
                            capture_raw=tool_status == "failed",
                        ),
                        "record_tool_call(executed)", iteration,
                    )

                logger.info(
                    "Tool result [iter=%d]: %s -> %s",
                    iteration, tool_name, str(result)[:300],
                )

                if (
                    tool_status == "ok"
                    and _is_side_effecting(tool_name)
                    and not (isinstance(result, dict) and result.get("error"))
                ):
                    completed_side_effects.append(
                        _describe_side_effect(tool_name, tool_input or {})
                    )

                content = _truncate_tool_result(str(result))
                seen_calls[call_key] = content
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": content,
                })

            # Append tool results to conversation
            conversation.append({
                "role": "user",
                "content": tool_results,
            })

        # Hit max iterations — instead of dead-ending with "hit my iteration
        # limit", make ONE final call with NO tools asking the model to give
        # its best answer / status with what it has (2026-07-23).
        logger.warning("Agentic loop hit max iterations (%d) for user %s", max_iterations, user_id)
        try:
            wrap_convo = list(conversation)
            wrap_convo.append({
                "role": "user",
                "content": ("Stop calling tools and write the reply now. Give the "
                            "person what they asked for with what you have: what is "
                            "done, what you found, and — if something is still open — "
                            "the specific next step you will take, stated as a plan. "
                            "Never mention budgets, limits, iterations or tool calls; "
                            "never apologise for the process. Plain, warm, concrete."),
            })
            final = await self.client.chat.completions.create(
                model=self.config.default_model,
                max_tokens=MAX_COMPLETION_TOKENS,
                messages=_conversation_to_openai_messages(system_prompt, wrap_convo),
                extra_body={"usage": {"include": True}, "reasoning": {"effort": "low"}},
            )
            final_norm = _normalize_openai_response(final)
            final_text = " ".join(
                b.text for b in final_norm.content if getattr(b, "type", "") == "text"
            ).strip()
            if final_text:
                return AgentLoopResult(text=final_text, pending_action=pending_action)
        except Exception:
            logger.exception("Final-synthesis call failed after max iterations")
        if trace_context and self.trace:
            await _timed_trace_call(
                self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="EXECUTE",
                    event_type="agent.loop.max_iterations",
                    status="warning",
                    payload={"iterations": max_iterations},
                    sampled_detail=trace_context.sampled_detail,
                ),
                "agent.loop.max_iterations", iteration,
            )
        # Return whatever text we got in the last response — never a message
        # about internal limits (2026-09-16: "it keeps throwing this error").
        fallback = " ".join(text_parts).strip()
        if not fallback:
            done = "; ".join(completed_side_effects[:5])
            fallback = (
                f"Here's where I've got to so far: {done}. I'll pick up the rest next — "
                "nudge me if you want a status any time."
                if done
                else "I've got the pieces together on this; give me a moment and ask me "
                     "again for the result — I'll have it ready."
            )
        return AgentLoopResult(text=fallback, pending_action=pending_action)

    @staticmethod
    def _block_to_dict(block) -> dict:
        """Convert an Anthropic content block to a dict for message re-submission."""
        if block.type == "text":
            return {"type": "text", "text": block.text}
        if block.type == "tool_use":
            return {
                "type": "tool_use",
                "id": block.id,
                "name": block.name,
                "input": block.input,
            }
        return {"type": block.type}
