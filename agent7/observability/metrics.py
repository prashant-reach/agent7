"""Prometheus metrics for Agent 7."""

from prometheus_client import Counter, Histogram

messages_total = Counter(
    "agent7_messages_total",
    "Total messages processed",
    ["channel", "status"],
)

tool_calls_total = Counter(
    "agent7_tool_calls_total",
    "Total tool calls",
    ["tool", "approved", "status"],
)

response_latency = Histogram(
    "agent7_response_latency_seconds",
    "End-to-end response latency",
    ["model"],
    buckets=[0.5, 1, 2, 5, 10, 30, 60],
)

retrieval_latency = Histogram(
    "agent7_retrieval_latency_seconds",
    "Memory retrieval latency",
    ["strategy"],
    buckets=[0.01, 0.05, 0.1, 0.5, 1],
)

token_usage = Counter(
    "agent7_token_usage_total",
    "Claude API token usage",
    ["model", "direction"],  # direction: input/output
)

jobs_total = Counter(
    "agent7_jobs_total",
    "Total background jobs executed",
    ["job_name", "status"],
)

job_duration = Histogram(
    "agent7_job_duration_seconds",
    "Background job duration",
    ["job_name", "status"],
    buckets=[0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300],
)

tool_latency = Histogram(
    "agent7_tool_latency_seconds",
    "Tool execution latency",
    ["tool", "provider", "status"],
    buckets=[0.05, 0.1, 0.5, 1, 2, 5, 10, 30, 60],
)

retrieval_hits_total = Counter(
    "agent7_retrieval_hits_total",
    "Total memories returned by retrieval strategies",
    ["strategy"],
)

memory_operations_total = Counter(
    "agent7_memory_operations_total",
    "Memory operation count",
    ["backend", "operation", "status"],
)

memory_queue_fallback_total = Counter(
    "agent7_memory_queue_fallback_total",
    "Writes queued because the memory store could not be used inline",
    ["operation", "priority"],
)

approval_events_total = Counter(
    "agent7_approval_events_total",
    "Approval lifecycle events",
    ["tool", "status"],
)

debug_trace_runs_total = Counter(
    "agent7_debug_trace_runs_total",
    "Execution runs recorded by the trace system",
    ["run_type", "status", "sampled_detail"],
)

debug_commands_total = Counter(
    "agent7_debug_commands_total",
    "Slack debug commands executed",
    ["command", "status"],
)
