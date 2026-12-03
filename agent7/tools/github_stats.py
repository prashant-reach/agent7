"""Minimal, read-only GitHub stats — powers the team-trivia job's "PR commits"
style facts. Optional: only active when AGENT7_GITHUB_TOKEN is set.

Deliberately tiny: a couple of REST calls over httpx, no SDK. Fetches merged
PRs and commit counts per author across an org for a recent window. Lines of
code is intentionally skipped — summing diffs across every commit is many
calls for a number nobody trusts anyway; merged-PR and commit counts are the
honest, cheap signals.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import UTC

import httpx

logger = logging.getLogger(__name__)

_API = "https://api.github.com"


class GitHubStats:
    def __init__(self, token: str, org: str = "", timeout: float = 20.0):
        self._token = token or ""
        self.org = org
        self._timeout = timeout

    @property
    def is_available(self) -> bool:
        return bool(self._token and self.org)

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    async def list_org_repos(self, active_within_days: int = 3) -> list[str]:
        """Every non-archived repo in the org that was pushed to within the
        window, most-recently-pushed first. Powers the changelog's
        cover-everything mode (2026-07-22: 'use all repos') — the window
        just avoids fetching activity for long-dormant repos the digest
        would skip anyway."""
        if not self.is_available:
            return []
        from datetime import datetime, timedelta

        cutoff = datetime.now(UTC) - timedelta(days=active_within_days)
        repos: list[str] = []
        try:
            async with httpx.AsyncClient(timeout=self._timeout, headers=self._headers()) as client:
                for page in range(1, 4):  # up to 300 repos
                    resp = await client.get(
                        f"{_API}/orgs/{self.org}/repos",
                        params={"per_page": 100, "sort": "pushed", "page": page},
                    )
                    resp.raise_for_status()
                    rows = resp.json()
                    if not rows:
                        break
                    for r in rows:
                        if r.get("archived") or not r.get("name"):
                            continue
                        pushed = str(r.get("pushed_at") or "")
                        try:
                            pushed_dt = datetime.fromisoformat(pushed.replace("Z", "+00:00"))
                        except ValueError:
                            continue
                        if pushed_dt >= cutoff:
                            repos.append(r["name"])
                    if len(rows) < 100:
                        break
        except Exception as e:  # noqa: BLE001
            logger.warning("GitHub org repo listing failed: %s", e)
            return []
        return repos

    async def weekly_stats(self, days: int = 7) -> dict:
        """Merged-PR count + top authors + top committers for the last N days."""
        if not self.is_available:
            return {}
        from datetime import datetime, timedelta

        since = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%d")
        try:
            async with httpx.AsyncClient(timeout=self._timeout, headers=self._headers()) as client:
                # Merged PRs across the org in the window (Search API)
                pr_resp = await client.get(
                    f"{_API}/search/issues",
                    params={"q": f"org:{self.org} is:pr is:merged merged:>={since}", "per_page": 100},
                )
                pr_resp.raise_for_status()
                pr_data = pr_resp.json()
                pr_items = pr_data.get("items", [])
                pr_authors = Counter(
                    (item.get("user") or {}).get("login", "?") for item in pr_items
                )
        except Exception as e:  # noqa: BLE001
            logger.warning("GitHub stats fetch failed: %s", e)
            return {}

        return {
            "days": days,
            "merged_prs": pr_data.get("total_count", len(pr_items)),
            "top_pr_authors": [
                {"login": login, "count": n} for login, n in pr_authors.most_common(3)
            ],
        }

    async def repo_changelog(self, repo: str, hours: int = 24, limit: int = 40) -> dict:
        """Merged PRs for ONE repo in the last N hours, with lines changed
        and a body snippet — the raw material for a daily changelog. Stats
        (pr_count, additions, deletions) are computed here so they're never
        model-hallucinated; the model only categorizes the titles."""
        if not self.is_available:
            return {"repo": repo, "available": False}
        import asyncio
        from datetime import datetime, timedelta

        since = (datetime.now(UTC) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            async with httpx.AsyncClient(timeout=self._timeout, headers=self._headers()) as client:
                resp = await client.get(
                    f"{_API}/search/issues",
                    params={"q": f"repo:{self.org}/{repo} is:pr is:merged merged:>={since}",
                            "per_page": limit, "sort": "updated", "order": "desc"},
                )
                resp.raise_for_status()
                items = resp.json().get("items", [])

                async def enrich(item: dict) -> dict:
                    num = item.get("number")
                    pr = {
                        "title": item.get("title", ""),
                        "author": (item.get("user") or {}).get("login", "?"),
                        "number": num,
                        "url": item.get("html_url", ""),
                        "body": (item.get("body") or "")[:280],
                        "additions": 0, "deletions": 0,
                    }
                    try:
                        d = await client.get(f"{_API}/repos/{self.org}/{repo}/pulls/{num}")
                        d.raise_for_status()
                        pj = d.json()
                        pr["additions"] = pj.get("additions", 0)
                        pr["deletions"] = pj.get("deletions", 0)
                    except Exception:  # noqa: BLE001
                        pass
                    return pr

                prs = list(await asyncio.gather(*[enrich(i) for i in items]))
        except Exception as e:  # noqa: BLE001
            logger.warning("repo_changelog failed for %s: %s", repo, e)
            return {"repo": repo, "available": True, "error": str(e)[:150]}

        contributors = self._contributors(prs, key="author")
        return {
            "repo": repo, "available": True, "hours": hours, "source": "prs",
            "pr_count": len(prs),
            "additions": sum(p["additions"] for p in prs),
            "deletions": sum(p["deletions"] for p in prs),
            "contributors": contributors,
            "prs": prs,
        }

    async def repo_commits(
        self, repo: str, hours: int = 24, limit: int = 60, all_branches: bool = True,
    ) -> dict:
        """Commits in the last N hours with author, message, and lines
        changed. Merge/bot commits filtered out.

        all_branches=True (default) scans EVERY branch, not just the default
        one — otherwise feature-branch work is invisible in the changelog
        (2026-07-23: Dana's branch work wasn't showing). Deduped by SHA so
        the same commit reachable from multiple branches counts once."""
        if not self.is_available:
            return {"repo": repo, "available": False}
        import asyncio
        from datetime import datetime, timedelta

        since = (datetime.now(UTC) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            async with httpx.AsyncClient(timeout=self._timeout, headers=self._headers()) as client:
                branches: list[str | None] = [None]  # None = default branch
                if all_branches:
                    branches = await self._branch_names(client, repo)

                async def list_branch(branch: str | None) -> list[dict]:
                    params: dict = {"since": since, "per_page": 40}
                    if branch:
                        params["sha"] = branch
                    try:
                        r = await client.get(
                            f"{_API}/repos/{self.org}/{repo}/commits", params=params,
                        )
                        r.raise_for_status()
                        return r.json()
                    except Exception:  # noqa: BLE001
                        return []

                per_branch = await asyncio.gather(*[list_branch(b) for b in branches])

                # Dedupe by SHA, filter merges, cap the enrich set.
                seen: dict[str, dict] = {}
                for items in per_branch:
                    for item in items:
                        sha = item.get("sha", "")
                        if sha and sha not in seen:
                            seen[sha] = item
                unique = list(seen.values())[:limit]

                async def enrich(item: dict) -> dict | None:
                    msg = (item.get("commit", {}).get("message", "") or "").split("\n")[0]
                    if msg.lower().startswith("merge "):
                        return None
                    login = (item.get("author") or {}).get("login", "")
                    name = item.get("commit", {}).get("author", {}).get("name", "")
                    sha = item.get("sha", "")
                    c = {"message": msg[:140], "author": login or name,
                         "additions": 0, "deletions": 0, "url": item.get("html_url", "")}
                    try:
                        d = await client.get(f"{_API}/repos/{self.org}/{repo}/commits/{sha}")
                        d.raise_for_status()
                        st = d.json().get("stats", {})
                        c["additions"] = st.get("additions", 0)
                        c["deletions"] = st.get("deletions", 0)
                    except Exception:  # noqa: BLE001
                        pass
                    return c

                commits = [c for c in await asyncio.gather(*[enrich(i) for i in unique]) if c]
        except Exception as e:  # noqa: BLE001
            logger.warning("repo_commits failed for %s: %s", repo, e)
            return {"repo": repo, "available": True, "error": str(e)[:150]}

        return {
            "repo": repo, "available": True, "hours": hours, "source": "commits",
            "pr_count": 0, "commit_count": len(commits),
            "additions": sum(c["additions"] for c in commits),
            "deletions": sum(c["deletions"] for c in commits),
            "contributors": self._contributors(commits, key="author"),
            "commits": commits,
        }

    async def _branch_names(self, client, repo: str, cap: int = 80) -> list[str]:
        """Branch names for a repo (default branch first), capped."""
        names: list[str] = []
        try:
            for page in (1, 2):
                r = await client.get(
                    f"{_API}/repos/{self.org}/{repo}/branches",
                    params={"per_page": 100, "page": page},
                )
                r.raise_for_status()
                rows = r.json()
                names.extend(b["name"] for b in rows if b.get("name"))
                if len(rows) < 100:
                    break
        except Exception:  # noqa: BLE001
            return [None] if not names else names
        return names[:cap] or [None]

    async def commits_by_author(
        self, login: str, since_iso: str, until_iso: str = "",
        repos: list[str] | None = None, max_repos: int = 30,
    ) -> dict:
        """Every commit by one author across ALL branches of the org's repos
        within [since_iso, until_iso]. Answers 'what did I commit on Monday'
        — including feature-branch work that never became a merged PR
        (2026-07-27: Riley asked exactly this and the agent had no such tool).

        `login` matches the GitHub login OR the commit-author name (so an
        unmapped name still works). Deduped by SHA per repo."""
        if not self.is_available:
            return {"error": "GitHub not configured", "commits": []}
        import asyncio
        from datetime import datetime

        login_l = (login or "").strip().lower()
        if repos is None:
            try:
                since_dt = datetime.fromisoformat(since_iso.replace("Z", "+00:00"))
                days = max(2, (datetime.now(UTC) - since_dt).days + 2)
            except ValueError:
                days = 10
            repos = await self.list_org_repos(active_within_days=days)
        repos = repos[:max_repos]

        async def scan_repo(repo: str) -> dict:
            async with httpx.AsyncClient(timeout=self._timeout, headers=self._headers()) as client:
                branches = await self._branch_names(client, repo, cap=40)

                async def branch_commits(branch: str | None) -> list[dict]:
                    params: dict = {"since": since_iso, "per_page": 50}
                    if until_iso:
                        params["until"] = until_iso
                    if branch:
                        params["sha"] = branch
                    try:
                        r = await client.get(
                            f"{_API}/repos/{self.org}/{repo}/commits", params=params)
                        r.raise_for_status()
                        return r.json()
                    except Exception:  # noqa: BLE001
                        return []

                per_branch = await asyncio.gather(*[branch_commits(b) for b in branches])
                seen: dict[str, dict] = {}  # keyed by FULL sha
                for items in per_branch:
                    for item in items:
                        sha = item.get("sha", "")
                        if not sha or sha in seen:
                            continue
                        author_login = str((item.get("author") or {}).get("login", "")).lower()
                        cauthor = item.get("commit", {}).get("author", {})
                        author_name = str(cauthor.get("name", "")).lower()
                        msg = (item.get("commit", {}).get("message", "") or "").split("\n")[0]
                        if msg.lower().startswith("merge "):
                            continue
                        if login_l and login_l != author_login and login_l not in author_name:
                            continue
                        seen[sha] = {
                            "sha": sha[:8], "message": msg[:140],
                            "date": cauthor.get("date", ""),
                            "author": author_login or author_name,
                            "additions": 0, "deletions": 0, "url": item.get("html_url", ""),
                        }

                async def enrich(sha_full: str, c: dict) -> dict:
                    try:
                        d = await client.get(f"{_API}/repos/{self.org}/{repo}/commits/{sha_full}")
                        d.raise_for_status()
                        st = d.json().get("stats", {})
                        c["additions"] = st.get("additions", 0)
                        c["deletions"] = st.get("deletions", 0)
                    except Exception:  # noqa: BLE001
                        pass
                    return c

                enriched = await asyncio.gather(*[
                    enrich(s, c) for s, c in list(seen.items())[:40]])
                return {"repo": repo, "commits": enriched}

        try:
            per_repo = await asyncio.gather(*[scan_repo(r) for r in repos])
        except Exception as e:  # noqa: BLE001
            logger.warning("commits_by_author failed: %s", e)
            return {"error": str(e)[:150], "commits": []}

        repo_blocks = [r for r in per_repo if r["commits"]]
        all_commits = [c for r in repo_blocks for c in r["commits"]]
        return {
            "author": login,
            "since": since_iso, "until": until_iso,
            "total_commits": len(all_commits),
            "total_additions": sum(c["additions"] for c in all_commits),
            "total_deletions": sum(c["deletions"] for c in all_commits),
            "repos": [{"repo": r["repo"], "count": len(r["commits"]),
                       "commits": r["commits"]} for r in repo_blocks],
        }

    @staticmethod
    def _contributors(items: list[dict], key: str) -> list[dict]:
        """Per-author rollup: count + lines, sorted by lines changed desc."""
        agg: dict[str, dict] = {}
        for it in items:
            a = it.get(key) or "?"
            d = agg.setdefault(a, {"login": a, "count": 0, "additions": 0, "deletions": 0})
            d["count"] += 1
            d["additions"] += it.get("additions", 0)
            d["deletions"] += it.get("deletions", 0)
        return sorted(agg.values(), key=lambda d: -(d["additions"] + d["deletions"]))

    async def recent_prs(self, days: int = 7, limit: int = 20,
                         include_loc: bool = True) -> dict:
        """Recent merged PRs with title/author/repo, optionally with lines
        changed (one extra API call per PR, so capped by `limit`)."""
        if not self.is_available:
            return {}
        import asyncio
        from datetime import datetime, timedelta

        since = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%d")
        limit = max(1, min(int(limit), 30))
        try:
            async with httpx.AsyncClient(timeout=self._timeout, headers=self._headers()) as client:
                resp = await client.get(
                    f"{_API}/search/issues",
                    params={
                        "q": f"org:{self.org} is:pr is:merged merged:>={since}",
                        "per_page": limit, "sort": "updated", "order": "desc",
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                items = data.get("items", [])[:limit]

                async def enrich(item: dict) -> dict:
                    repo = item.get("repository_url", "").rsplit("/repos/", 1)[-1]
                    pr = {
                        "title": item.get("title", ""),
                        "author": (item.get("user") or {}).get("login", "?"),
                        "repo": repo,
                        "number": item.get("number"),
                        "merged_at": (item.get("pull_request") or {}).get("merged_at", ""),
                        "url": item.get("html_url", ""),
                    }
                    if include_loc and repo and pr["number"]:
                        try:
                            d = await client.get(f"{_API}/repos/{repo}/pulls/{pr['number']}")
                            d.raise_for_status()
                            pj = d.json()
                            pr["additions"] = pj.get("additions", 0)
                            pr["deletions"] = pj.get("deletions", 0)
                        except Exception:  # noqa: BLE001 — LOC is best-effort garnish
                            pass
                    return pr

                prs = list(await asyncio.gather(*[enrich(i) for i in items]))
        except Exception as e:  # noqa: BLE001
            logger.warning("GitHub recent_prs fetch failed: %s", e)
            return {}

        return {
            "days": days,
            "total_merged_in_window": data.get("total_count", len(prs)),
            "returned": len(prs),
            "prs": prs,
        }
