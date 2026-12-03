"""Trace context propagation helpers."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass

import structlog


@dataclass
class TraceContext:
    """Active execution context for a request or job."""

    run_id: str
    run_type: str
    sampled_detail: bool
    request_id: str = ""
    session_id: str = ""
    user_id: str = ""
    channel: str = ""
    thread_id: str = ""
    job_id: str = ""
    job_name: str = ""
    component: str = ""


_TRACE_CONTEXT: ContextVar[TraceContext | None] = ContextVar(
    "agent7_trace_context", default=None
)


def bind_trace_context(context: TraceContext) -> None:
    """Bind execution context into contextvars-backed structured logs."""
    _TRACE_CONTEXT.set(context)
    structlog.contextvars.bind_contextvars(
        run_id=context.run_id,
        run_type=context.run_type,
        sampled_detail=context.sampled_detail,
        request_id=context.request_id,
        session_id=context.session_id,
        user_id=context.user_id,
        channel=context.channel,
        thread_id=context.thread_id,
        job_id=context.job_id,
        job_name=context.job_name,
        component=context.component,
    )


def get_trace_context() -> TraceContext | None:
    """Return the active execution context, if any."""
    return _TRACE_CONTEXT.get()


def update_trace_context(**updates) -> TraceContext | None:
    """Update the active trace context and re-bind log context."""
    current = get_trace_context()
    if current is None:
        return None
    updated = TraceContext(
        run_id=updates.get("run_id", current.run_id),
        run_type=updates.get("run_type", current.run_type),
        sampled_detail=updates.get("sampled_detail", current.sampled_detail),
        request_id=updates.get("request_id", current.request_id),
        session_id=updates.get("session_id", current.session_id),
        user_id=updates.get("user_id", current.user_id),
        channel=updates.get("channel", current.channel),
        thread_id=updates.get("thread_id", current.thread_id),
        job_id=updates.get("job_id", current.job_id),
        job_name=updates.get("job_name", current.job_name),
        component=updates.get("component", current.component),
    )
    bind_trace_context(updated)
    return updated


def bind_component(component: str) -> None:
    """Update only the component field on the current trace context."""
    update_trace_context(component=component)


def clear_trace_context() -> None:
    """Clear all structured logging context for the current task."""
    _TRACE_CONTEXT.set(None)
    structlog.contextvars.clear_contextvars()
