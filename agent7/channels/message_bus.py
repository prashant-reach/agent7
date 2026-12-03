"""Central message router — normalizes, rate-limits, and dispatches messages."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from typing import TYPE_CHECKING, Any

from agent7.channels.models import AgentResponse, UnifiedMessage
from agent7.observability.context import (
    bind_component,
    bind_trace_context,
    clear_trace_context,
    get_trace_context,
)
from agent7.observability.metrics import approval_events_total, messages_total
from agent7.stores.redis_store import RedisStore

if TYPE_CHECKING:
    from agent7.handler import Agent7RequestHandler

logger = logging.getLogger(__name__)


class MessageBus:
    """Central message router that bridges all channels to the agent engine."""

    def __init__(self, handler: Agent7RequestHandler, redis_store: RedisStore):
        self.handler = handler
        self.redis = redis_store
        self.trace = getattr(handler, "trace", None)
        self._pending_approvals: dict[str, dict[str, Any]] = {}

    async def process(self, message: UnifiedMessage) -> AgentResponse:
        """Process a normalized message through the full 7-phase pipeline."""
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
                model=getattr(getattr(self.handler, "config", None), "default_model", ""),
            )
            if trace_context:
                bind_trace_context(trace_context)
                owns_trace = True

        try:
            bind_component("message_bus")
            if trace_context and self.trace:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="INGEST",
                    event_type="request.received",
                    payload={
                        "channel": message.channel.value,
                        "message_id": message.message_id,
                        "channel_id": message.channel_id,
                        "thread_id": message.thread_id,
                        "text_preview": message.text[:240],
                        "attachment_count": len(message.attachments),
                    },
                    sampled_detail=trace_context.sampled_detail,
                )

            # Deduplication
            msg_hash = hashlib.sha256(
                f"{message.user_id}:{message.text}:{message.timestamp.isoformat()}".encode()
            ).hexdigest()[:16]
            if await self.redis.is_duplicate(msg_hash):
                messages_total.labels(channel=message.channel.value, status="duplicate").inc()
                # A duplicate is usually Slack REDELIVERING an event we
                # already answered — the correct response is SILENCE.
                # (Real incident 2026-07-21: the internal sentinel text
                # "(duplicate message ignored)" was posted into the channel
                # as an actual reply, next to the real answer.)
                response = AgentResponse(
                    text="",
                    thread_id=message.thread_id,
                    metadata={
                        "request_id": request_id,
                        "trace_status": "duplicate",
                        "suppress_reply": True,
                    },
                )
                if trace_context and self.trace:
                    await self.trace.record_event(
                        run_id=trace_context.run_id,
                        phase="INGEST",
                        event_type="dedupe.duplicate",
                        status="duplicate",
                        payload={"message_hash": msg_hash},
                        sampled_detail=trace_context.sampled_detail,
                    )
                    if owns_trace:
                        await self.trace.finish_run(
                            run_id=trace_context.run_id,
                            run_type=trace_context.run_type,
                            sampled_detail=trace_context.sampled_detail,
                            status="duplicate",
                            response_preview=response.text,
                        )
                return response

            # Rate limiting
            if await self.redis.is_rate_limited(message.user_id):
                messages_total.labels(channel=message.channel.value, status="rate_limited").inc()
                response = AgentResponse(
                    text="You're sending messages too quickly. Please wait a moment.",
                    thread_id=message.thread_id,
                    metadata={
                        "request_id": request_id,
                        "trace_status": "rate_limited",
                    },
                )
                if trace_context and self.trace:
                    await self.trace.record_event(
                        run_id=trace_context.run_id,
                        phase="INGEST",
                        event_type="rate_limit.blocked",
                        status="rate_limited",
                        payload={"user_id": message.user_id},
                        sampled_detail=trace_context.sampled_detail,
                    )
                    if owns_trace:
                        await self.trace.finish_run(
                            run_id=trace_context.run_id,
                            run_type=trace_context.run_type,
                            sampled_detail=trace_context.sampled_detail,
                            status="rate_limited",
                            response_preview=response.text,
                        )
                return response

            # Route to the agent handler
            response = await self.handler.handle(message)
            response.metadata.setdefault("request_id", request_id)
            trace_status = response.metadata.get("trace_status", "success")
            error_code = response.metadata.get("error_code", "")
            error_summary = response.metadata.get("error_summary", "")
            messages_total.labels(channel=message.channel.value, status=trace_status).inc()

            if trace_context and self.trace:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="EXECUTE",
                    event_type="handler.completed",
                    status=trace_status,
                    payload={
                        "response_preview": response.text[:320],
                        "blocks": bool(response.blocks),
                        "proactive_suggestions": len(response.proactive_suggestions),
                        "memories_used": response.memories_used[:10],
                        "error_code": error_code,
                    },
                    sampled_detail=trace_context.sampled_detail,
                    capture_raw=trace_status == "failed",
                )
                if owns_trace:
                    if trace_status == "failed":
                        await self.trace.fail_run(
                            run_id=trace_context.run_id,
                            run_type=trace_context.run_type,
                            sampled_detail=True,
                            error_code=error_code or "handler_failed",
                            error_summary=error_summary or response.text,
                            response_preview=response.text,
                        )
                    else:
                        await self.trace.finish_run(
                            run_id=trace_context.run_id,
                            run_type=trace_context.run_type,
                            sampled_detail=trace_context.sampled_detail,
                            status=trace_status,
                            response_preview=response.text,
                        )

            return response
        except Exception as exc:
            messages_total.labels(channel=message.channel.value, status="failed").inc()
            if trace_context and self.trace:
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="EXECUTE",
                    event_type="handler.exception",
                    status="failed",
                    payload={"error": str(exc)},
                    sampled_detail=True,
                    capture_raw=True,
                )
                if owns_trace:
                    await self.trace.fail_run(
                        run_id=trace_context.run_id,
                        run_type=trace_context.run_type,
                        sampled_detail=True,
                        error_code="message_bus_exception",
                        error_summary=str(exc),
                    )
            raise
        finally:
            if owns_trace:
                clear_trace_context()

    async def request_approval(
        self,
        approval_id: str,
        timeout_seconds: int = 300,
        *,
        tool_name: str = "",
        tool_input: dict | None = None,
        requester_user_id: str = "",
    ) -> bool:
        """Request human approval and wait for response.

        Approval prompts are delivered (and resolved) via Slack buttons —
        which only exist when the requester is a Slack user in a live
        conversation. Email-channel users ("email:<addr>") and background
        jobs have no one to click approve, so waiting would just stall the
        run for the full timeout and then deny anyway. Deny fast instead:
        the model gets the denial immediately and can say so / route around
        it, rather than the whole request dying on a silent 5-minute hang.
        """
        if not requester_user_id or requester_user_id.startswith("email:"):
            logger.info(
                "Approval %s auto-denied: requester %r has no Slack approval "
                "surface (email-channel or background job).",
                approval_id, requester_user_id,
            )
            approval_events_total.labels(
                tool=tool_name or "unknown", status="auto_denied_no_surface"
            ).inc()
            return False

        future: asyncio.Future[bool] = asyncio.get_event_loop().create_future()
        trace_context = get_trace_context()
        self._pending_approvals[approval_id] = {
            "future": future,
            "run_id": trace_context.run_id if trace_context else "",
            "tool_name": tool_name,
            "requester_user_id": requester_user_id,
            "sampled_detail": trace_context.sampled_detail if trace_context else False,
        }

        approval_events_total.labels(tool=tool_name or "unknown", status="requested").inc()
        if trace_context and self.trace:
            await self.trace.record_approval(
                approval_id=approval_id,
                run_id=trace_context.run_id,
                tool_name=tool_name,
                requester_user_id=requester_user_id,
                status="requested",
            )
            await self.trace.record_event(
                run_id=trace_context.run_id,
                phase="EXECUTE",
                event_type="approval.requested",
                status="pending",
                payload={
                    "approval_id": approval_id,
                    "tool_name": tool_name,
                    "tool_input": tool_input or {},
                },
                sampled_detail=trace_context.sampled_detail,
            )

        try:
            approved = await asyncio.wait_for(future, timeout=timeout_seconds)
            return approved
        except TimeoutError:
            approval_events_total.labels(tool=tool_name or "unknown", status="timed_out").inc()
            if trace_context and self.trace:
                await self.trace.record_approval(
                    approval_id=approval_id,
                    run_id=trace_context.run_id,
                    tool_name=tool_name,
                    requester_user_id=requester_user_id,
                    status="timed_out",
                )
                await self.trace.record_event(
                    run_id=trace_context.run_id,
                    phase="EXECUTE",
                    event_type="approval.timed_out",
                    status="timed_out",
                    payload={"approval_id": approval_id, "tool_name": tool_name},
                    sampled_detail=True,
                )
            logger.info("Approval %s timed out, defaulting to deny", approval_id)
            return False
        finally:
            self._pending_approvals.pop(approval_id, None)

    async def resolve_approval(
        self,
        approval_id: str,
        approved: bool,
        resolver_user_id: str = "",
    ) -> None:
        """Resolve a pending approval request (called by channel adapters)."""
        if pending := self._pending_approvals.get(approval_id):
            future = pending.get("future")
            if not isinstance(future, asyncio.Future):
                return
            if not future.done():
                future.set_result(approved)
            tool_name = str(pending.get("tool_name", "") or "")
            run_id = str(pending.get("run_id", "") or "")
            requester_user_id = str(pending.get("requester_user_id", "") or "")
            sampled_detail = bool(pending.get("sampled_detail", False))
            status = "resolved" if approved else "denied"
            approval_events_total.labels(tool=tool_name or "unknown", status=status).inc()
            if self.trace and run_id:
                await self.trace.record_approval(
                    approval_id=approval_id,
                    run_id=run_id,
                    tool_name=tool_name,
                    requester_user_id=requester_user_id,
                    status=status,
                    resolver_user_id=resolver_user_id,
                )
                await self.trace.record_event(
                    run_id=run_id,
                    phase="EXECUTE",
                    event_type="approval.resolved",
                    status=status,
                    payload={
                        "approval_id": approval_id,
                        "tool_name": tool_name,
                        "approved": approved,
                        "resolver_user_id": resolver_user_id,
                    },
                    sampled_detail=sampled_detail,
                )
