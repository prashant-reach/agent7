"""GitHub + AWS visibility tools for the agent.

GitHub access existed since the trivia work (AGENT7_GITHUB_TOKEN /
AGENT7_GITHUB_ORG) but was only plumbed into the trivia job — the agent
itself had no GitHub tool and honestly told users "I don't have access"
(2026-07-08). These register it (and read-only AWS deployment status) as
first-class tools.
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import UTC
from typing import Any

logger = logging.getLogger(__name__)


def register_github_tools(registry: Any, github: Any) -> None:
    """Register GitHub org-activity tools (no-op if token/org unset)."""
    if github is None or not getattr(github, "is_available", False):
        logger.info("GitHub tools not registered (no token/org configured)")
        return
    postgres = getattr(registry, "postgres", None)

    async def org_activity(days: int = 7) -> str:
        return str(await github.weekly_stats(days=int(days)))

    async def list_recent_prs(days: int = 7, limit: int = 20, include_loc: bool = True) -> str:
        return str(await github.recent_prs(days=int(days), limit=int(limit),
                                           include_loc=bool(include_loc)))

    async def _github_login_for(person: str, user_id: str) -> str:
        """Resolve a person reference (github login, name, 'me', or the
        requester) to a GitHub login via user_identities.github_login."""
        p = (person or "").strip()
        if p.lower() in ("me", "my", "myself", "i", ""):
            slack_id = user_id
        else:
            slack_id = None
        if postgres is not None:
            try:
                if slack_id:
                    row = await postgres.get_user_identity(slack_id) or {}
                    if row.get("github_login"):
                        return row["github_login"]
                for row in await postgres.get_all_user_identities() or []:
                    gl = (row.get("github_login") or "").lower()
                    rn = (row.get("real_name") or "").lower()
                    dn = (row.get("display_name") or "").lower()
                    pl = p.lower()
                    if pl and (pl == gl or pl in rn or pl in dn):
                        return row.get("github_login") or p
            except Exception:  # noqa: BLE001
                pass
        return p  # fall back to using the string as a login/name directly

    async def user_commits(
        user_id: str, author: str = "me", since: str = "", until: str = "",
    ) -> str:
        from datetime import datetime, timedelta

        login = await _github_login_for(author, user_id)
        # Default window: last 7 days if no since given.
        if not since:
            since_dt = datetime.now(UTC) - timedelta(days=7)
            since = since_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        result = await github.commits_by_author(
            login, since_iso=since, until_iso=until,
        )
        return str(result)

    registry.register_custom_tool(
        name="github_org_activity",
        description=(
            "Engineering activity summary from GitHub for the whole org: "
            "merged PR count and top PR authors over the last N days. THE "
            "source for 'how much did we ship' questions."
        ),
        input_schema={
            "type": "object",
            "properties": {"days": {"type": "integer", "description": "Window in days (default 7)"}},
            "required": [],
        },
        handler=org_activity,
    )
    registry.register_custom_tool(
        name="github_recent_prs",
        description=(
            "Recent merged pull requests across the GitHub org with title, "
            "author, repo and lines added/deleted. Use for per-person code "
            "stats, shipping highlights, or 'what did X work on'."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Window in days (default 7)"},
                "limit": {"type": "integer", "description": "Max PRs to return, up to 30 (default 20)"},
                "include_loc": {"type": "boolean", "description": "Fetch lines added/deleted per PR (default true)"},
            },
            "required": [],
        },
        handler=list_recent_prs,
    )
    registry.register_custom_tool(
        name="github_user_commits",
        description=(
            "A specific person's COMMITS in a date range, across ALL branches "
            "of every org repo (not just merged PRs, not just the default "
            "branch). THE tool for 'what did I/<name> commit on Monday', "
            "'show my commits this week', per-person commit history. `author` "
            "accepts 'me', a name, or a GitHub login. `since`/`until` are ISO "
            "timestamps (e.g. 2026-07-27T00:00:00+05:30 .. T23:59:59+05:30 for "
            "one IST day); omit for the last 7 days."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "author": {"type": "string", "description": "'me', a person's name, or a GitHub login."},
                "since": {"type": "string", "description": "ISO start timestamp (inclusive)."},
                "until": {"type": "string", "description": "ISO end timestamp (inclusive); optional."},
            },
            "required": [],
        },
        handler=user_commits,
    )
    logger.info("Registered 3 GitHub tools (org=%s)", github.org)


def register_aws_tools(registry: Any) -> None:
    """Read-only AWS deployment visibility via the ECS task role."""

    async def deployment_status() -> str:
        def _fetch() -> dict:
            import boto3

            region = os.environ.get("AWS_REGION") or os.environ.get(
                "AWS_DEFAULT_REGION", "ap-south-1"
            )
            ecs = boto3.client("ecs", region_name=region)
            out = []
            for cluster in ecs.list_clusters()["clusterArns"]:
                cluster_name = cluster.rsplit("/", 1)[-1]
                service_arns = ecs.list_services(cluster=cluster, maxResults=10)["serviceArns"]
                if not service_arns:
                    continue
                for svc in ecs.describe_services(cluster=cluster, services=service_arns)["services"]:
                    primary = next(
                        (d for d in svc.get("deployments", []) if d.get("status") == "PRIMARY"),
                        {},
                    )
                    out.append({
                        "cluster": cluster_name,
                        "service": svc.get("serviceName"),
                        "status": svc.get("status"),
                        "running": svc.get("runningCount"),
                        "desired": svc.get("desiredCount"),
                        "task_definition": svc.get("taskDefinition", "").rsplit("/", 1)[-1],
                        "rollout": primary.get("rolloutState", ""),
                        "last_deployed": str(primary.get("updatedAt", "")),
                    })
            return {"region": region, "services": out}

        try:
            return str(await asyncio.to_thread(_fetch))
        except Exception as e:  # noqa: BLE001 — surface as model-visible string
            return (
                f"Error reading AWS deployment status: {e}. "
                "The task role may lack ecs read permissions."
            )

    async def cost_report(days: int = 30, group_by: str = "SERVICE") -> str:
        def _fetch() -> dict:
            from datetime import date, timedelta

            import boto3

            days_n = max(1, min(int(days), 365))
            end = date.today()
            start = end - timedelta(days=days_n)
            # Cost Explorer lives at the us-east-1 global endpoint.
            ce = boto3.client("ce", region_name="us-east-1")
            dim = group_by if group_by in ("SERVICE", "USAGE_TYPE", "REGION") else "SERVICE"
            # Gross usage (credits/refunds excluded) is the honest number:
            # this account runs on AWS credits, so net cost reads ~$0 and
            # would hide what the infra actually consumes.
            resp = ce.get_cost_and_usage(
                TimePeriod={"Start": start.isoformat(), "End": end.isoformat()},
                Granularity="MONTHLY",
                Metrics=["UnblendedCost"],
                GroupBy=[{"Type": "DIMENSION", "Key": dim}],
                Filter={"Not": {"Dimensions": {
                    "Key": "RECORD_TYPE", "Values": ["Credit", "Refund"],
                }}},
            )
            net = ce.get_cost_and_usage(
                TimePeriod={"Start": start.isoformat(), "End": end.isoformat()},
                Granularity="MONTHLY",
                Metrics=["UnblendedCost"],
            )
            buckets: dict[str, float] = {}
            for period in resp.get("ResultsByTime", []):
                for g in period.get("Groups", []):
                    key = g["Keys"][0]
                    amt = float(g["Metrics"]["UnblendedCost"]["Amount"])
                    buckets[key] = buckets.get(key, 0.0) + amt
            net_total = sum(
                float(p["Total"]["UnblendedCost"]["Amount"])
                for p in net.get("ResultsByTime", [])
            )
            top = sorted(buckets.items(), key=lambda kv: -kv[1])
            gross = round(sum(buckets.values()), 2)
            return {
                "window": f"{start.isoformat()} to {end.isoformat()}",
                "gross_usage_usd": gross,
                "net_after_credits_usd": round(net_total, 2),
                "credits_covered_usd": round(gross - net_total, 2),
                "by_" + dim.lower(): [
                    {dim.lower(): k, "usd": round(v, 2)} for k, v in top if v >= 0.01
                ][:20],
            }

        try:
            return str(await asyncio.to_thread(_fetch))
        except Exception as e:  # noqa: BLE001
            return (
                f"Error reading AWS costs: {e}. The task role may lack "
                "Cost Explorer (ce:*) permissions."
            )

    async def ec2_inventory(days: int = 14) -> str:
        def _fetch() -> dict:
            from datetime import datetime, timedelta

            import boto3

            region = os.environ.get("AWS_REGION") or os.environ.get(
                "AWS_DEFAULT_REGION", "ap-south-1"
            )
            ec2 = boto3.client("ec2", region_name=region)
            cw = boto3.client("cloudwatch", region_name=region)
            end = datetime.now(UTC)
            start = end - timedelta(days=max(1, min(int(days), 60)))
            out = []
            for res in ec2.describe_instances()["Reservations"]:
                for inst in res["Instances"]:
                    iid = inst["InstanceId"]
                    tags = {t["Key"]: t["Value"] for t in inst.get("Tags", [])}
                    cpu = {}
                    try:
                        stats = cw.get_metric_statistics(
                            Namespace="AWS/EC2", MetricName="CPUUtilization",
                            Dimensions=[{"Name": "InstanceId", "Value": iid}],
                            StartTime=start, EndTime=end,
                            Period=86400, Statistics=["Average", "Maximum"],
                        )["Datapoints"]
                        if stats:
                            cpu = {
                                "avg_cpu_pct": round(sum(d["Average"] for d in stats) / len(stats), 1),
                                "max_cpu_pct": round(max(d["Maximum"] for d in stats), 1),
                                "window_days": int(days),
                            }
                    except Exception:  # noqa: BLE001 — CPU stats are garnish
                        pass
                    out.append({
                        "instance_id": iid,
                        "name": tags.get("Name", ""),
                        "type": inst.get("InstanceType"),
                        "state": inst.get("State", {}).get("Name"),
                        "launched": str(inst.get("LaunchTime", "")),
                        "az": inst.get("Placement", {}).get("AvailabilityZone"),
                        "tags": {k: v for k, v in tags.items() if k != "Name"},
                        **cpu,
                    })
            return {"region": region, "instances": out}

        try:
            return str(await asyncio.to_thread(_fetch))
        except Exception as e:  # noqa: BLE001
            return f"Error reading EC2 inventory: {e}. The task role may lack ec2/cloudwatch read permissions."

    registry.register_custom_tool(
        name="aws_ec2_inventory",
        description=(
            "Every EC2 instance in the account: name, type, state, launch "
            "time, tags, plus average/max CPU utilization over the last N "
            "days from CloudWatch. THE source for 'what is that instance / "
            "is it over-provisioned' questions — low avg CPU on a big "
            "instance type means over-provisioned."
        ),
        input_schema={
            "type": "object",
            "properties": {"days": {"type": "integer", "description": "CPU window in days (default 14, max 60)"}},
            "required": [],
        },
        handler=ec2_inventory,
    )

    registry.register_custom_tool(
        name="aws_cost_report",
        description=(
            "AWS spend from Cost Explorer: total USD and a breakdown by "
            "service (or USAGE_TYPE / REGION) over the last N days. THE "
            "source for 'what is AWS costing us' questions. Amounts are "
            "unblended cost before credits."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Window in days (default 30, max 365)"},
                "group_by": {"type": "string", "description": "SERVICE (default), USAGE_TYPE, or REGION"},
            },
            "required": [],
        },
        handler=cost_report,
    )

    registry.register_custom_tool(
        name="aws_deployment_status",
        description=(
            "Live AWS deployment status: every ECS cluster and service with "
            "running/desired counts, current task-definition revision, "
            "rollout state and last-deploy time. THE source for 'what's "
            "deployed / did the deploy finish' questions."
        ),
        input_schema={"type": "object", "properties": {}, "required": []},
        handler=deployment_status,
    )
    logger.info("Registered aws_deployment_status + aws_cost_report tools")
