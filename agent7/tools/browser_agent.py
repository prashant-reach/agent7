"""Browser goal runner — Agent 7's hands on the web (autonomy plan, Phase 1).

Take a goal ("fill this form", "order X on Amazon", "book a table"), drive a
real Chrome through it, verify, and either finish or hand the exact blocking
step to the requesting human in Slack. Built on Browser Use (accessibility-
tree perception with vision fallback) driving an in-process Chromium with a
PERSISTENT profile on EFS — logins survive deploys, so sites the team uses
daily stop challenging the bot after the first sign-in.

Success-rate design (the execution cascade lives in the chat model's tool
choice; this module is paths 4/6/7):
- vision model (Claude via OpenRouter) drives; chat stays on the cheap model
- read-back verification is Browser Use's loop; an independent judge model
  scores completion before we call it done
- retries: per-action failures tolerated up to max_failures, then re-plan;
  budgets per task (steps / minutes) so a stuck task ends in a handoff, not
  a silent timeout
- human handoff as first-class ACTIONS the agent can call:
    ask_human          captcha / device 2FA / a choice / missing info
    confirm_with_human before an order, payment or irreversible step
    request_login      no saved login for a site -> secure Slack form -> restart
- credentials: Browser Use `sensitive_data` — the model sees placeholder
  names only, the framework types the real values, scoped to the domain

What is deliberately NOT here: Browser Use's `captcha_solver` option. A
captcha is the site asking "is this a human?"; Agent 7 hands it to one.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import uuid
from datetime import UTC, datetime
from typing import Any

from agent7.org import ORG_NAME

logger = logging.getLogger(__name__)

# Custom actions may legitimately wait on a human for a while.
os.environ.setdefault("BROWSER_USE_ACTION_TIMEOUT_S", "960")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

HUMAN_WAIT_SECONDS = 15 * 60
LOGIN_WAIT_SECONDS = 15 * 60
_POLL_SECONDS = 2

# One persistent Chrome profile => one task at a time (Phase 1). Queued
# tasks wait here; the requester is told it's queued.
_PROFILE_LOCK = asyncio.Lock()

_YES = re.compile(
    r"^\s*(y|yes|yeah|yep|ok|okay|confirm|confirmed|go|go ahead|do it|approved?"
    r"|post it|book it|order it|place it|proceed|sure)\b",
    re.I,
)

BROWSER_SYSTEM_EXTENSION = """
You are Agent 7's browser hands, working for a colleague at __ORG_NAME__.

Your job is to get the goal done and bother the requester as little as
possible. Unblock yourself first: search the site, try the obvious path,
use the saved details, pick the sensible default (the popular/cheapest
matching option, the nearest slot, the standard variant) and keep going.
Interrupt the human ONLY for: a captcha/OTP/"prove you're human" wall, a
confirmation before money moves, or a choice you genuinely cannot make
(two equally plausible people/dates/items). One interruption should carry
everything you need; never a stream of questions.

Rules that override everything else:
- Never type a real password. Saved logins exist as placeholder names (e.g.
  amazon_in_username / amazon_in_password); type the PLACEHOLDER NAME into the
  field and the system substitutes the real value. If a site needs a login you
  don't have a placeholder for, call request_login(site) — never guess or ask
  the human for the password in chat.
- If you hit a captcha, a one-time code sent to a phone/device, or any "prove
  you are human" wall: call ask_human with a one-line description. Do NOT try
  to solve it yourself. Wait for the reply, then continue.
- Before placing an order, making a payment, submitting a booking that charges
  money, or any irreversible step: call confirm_with_human with a one-line
  summary (what, how much, when/where). Only proceed on "confirmed".
- Never enter card numbers, CVVs or bank details. Use the site's saved payment
  method; if none exists, ask_human to complete payment themselves.
- The task carries the requester's saved details (name, phone, email,
  addresses, company info). Fill forms with those — never ask for something
  already listed. If a form needs a detail that is NOT listed, call
  request_details once with everything missing; after the human answers,
  call remember_detail for each new fact so they're never asked again.
- Addresses may be a landmark, a nickname, half an address, or a Google Maps
  link. Delivery/booking sites have a location search that accepts landmarks:
  type the landmark or area, pick the matching suggestion, then add the
  house/flat/floor line if you have it. For a Maps link, open it and use the
  place name and pin it shows. Do not stop to ask for a "complete" address
  when the site's picker can resolve what you have.
- Everything else the requester asked for, just do — no extra confirmations.
- When done, the final answer must state plainly what was completed, with the
  concrete outcome (order number, booking reference, confirmation text,
  extracted values). If something could not be completed, say exactly what
  and why.
""".replace("__ORG_NAME__", ORG_NAME)


REPORT_PROMPT = """You write the short Slack DM Agent 7 sends a colleague when a browser
task finishes. You get the goal, the status, and the raw run log. Write ONLY the
message body (no greeting, no sign-off), in Slack mrkdwn:
- Line 1: what got done, in plain words a busy person understands at a glance.
- Then up to 3 short bullets with the concrete outcome: order/booking/reference
  numbers, amounts, dates, what was submitted, values found.
- If it was not completed: one line on exactly what blocked it and what you need
  from them to finish.
- Never narrate steps ("navigated to", "clicked", "filled"). Never restate the
  goal. Never mention the browser or the run log. No IP addresses or URLs
  unless the URL IS the deliverable. Max 6 lines."""


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.M)


def json_slice(text: str) -> str:
    """The JSON object inside a model reply that also contains prose.

    Sonnet via OpenRouter sometimes prefixes its action JSON with a sentence
    ("I'll navigate back to … {…}") or wraps it in a code fence; Browser Use
    validates the raw content and counts each as a failure — three in a row
    aborted whole tasks in the benchmark (2026-09-15). Return the first
    '{' … last '}' span when the content isn't already clean JSON.
    """
    raw = (text or "").strip()
    if not raw:
        return raw
    if raw[0] == "{" and raw[-1] == "}":
        return raw
    cleaned = _FENCE.sub("", raw).strip()
    if cleaned[:1] == "{" and cleaned[-1:] == "}":
        return cleaned
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return raw


# Parameter names the model habitually invents for real actions. Anything not
# listed is repaired generically: one unknown key + one missing required field
# → rename. (Benchmark 2026-09-15: find_elements{css_selector} and
# search_page{query} failed validation 5× in a row and killed two tasks.)
_PARAM_ALIASES: dict[str, dict[str, str]] = {
    "find_elements": {"css_selector": "selector", "query": "selector", "css": "selector"},
    "search_page": {"query": "pattern", "text": "pattern", "search": "pattern"},
    "find_text": {"query": "text", "pattern": "text"},
    "navigate": {"link": "url", "href": "url"},
    "input": {"value": "text", "content": "text"},
}


def repair_action_params(text: str, fields_by_action: dict[str, tuple[set, set]]) -> str:
    """Rename wrong parameter keys in the model's action JSON to the real ones.
    `fields_by_action` maps action name -> (all_fields, required_fields)."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return text
    actions = data.get("action") if isinstance(data, dict) else None
    if not isinstance(actions, list):
        return text
    changed = False
    for item in actions:
        if not isinstance(item, dict) or len(item) != 1:
            continue
        name, params = next(iter(item.items()))
        if name not in fields_by_action or not isinstance(params, dict):
            continue
        all_fields, required = fields_by_action[name]
        aliases = _PARAM_ALIASES.get(name, {})
        for key in list(params):
            if key in all_fields:
                continue
            target = aliases.get(key)
            if target is None:
                missing = [f for f in required if f not in params]
                unknown = [k for k in params if k not in all_fields]
                if len(missing) == 1 and len(unknown) == 1:
                    target = missing[0]
            if target and target not in params:
                params[target] = params.pop(key)
                changed = True
        # Still not valid? Maybe it's the right params for a DIFFERENT action
        # (replace_file{file_name, content} is really write_file).
        keys = set(params)
        if not (keys <= all_fields and required <= keys):
            for other, (o_all, o_req) in fields_by_action.items():
                if other != name and o_req <= keys <= o_all:
                    item.clear()
                    item[other] = params
                    changed = True
                    break
    if not changed:
        return text
    logger.info("browser LLM: repaired action parameter names")
    return json.dumps(data)


def action_fields(tools) -> dict[str, tuple[set, set]]:
    out: dict[str, tuple[set, set]] = {}
    try:
        for name, action in tools.registry.registry.actions.items():
            fields = action.param_model.model_fields
            out[name] = (
                set(fields),
                {k for k, f in fields.items() if f.is_required()},
            )
    except Exception:  # noqa: BLE001
        logger.debug("could not read action schemas", exc_info=True)
    return out


def make_robust_openrouter(base_cls):
    """Subclass Browser Use's ChatOpenRouter so structured replies are sliced
    to their JSON before validation. Built lazily so browser_use is only
    imported where the browser runs."""
    from contextvars import ContextVar

    structured: ContextVar[bool] = ContextVar("a7_structured", default=False)

    class RobustOpenRouter(base_cls):
        a7_action_fields: dict = {}

        async def ainvoke(self, messages, output_format=None, **kwargs):
            token = structured.set(output_format is not None)
            try:
                return await super().ainvoke(messages, output_format, **kwargs)
            finally:
                structured.reset(token)

        def _get_first_choice(self, response):
            choice = super()._get_first_choice(response)
            content = getattr(getattr(choice, "message", None), "content", None)
            if structured.get() and isinstance(content, str):
                sliced = json_slice(content)
                if sliced != content:
                    logger.info("browser LLM: sliced prose around action JSON")
                fields = getattr(self, "a7_action_fields", None) or {}
                repaired = repair_action_params(sliced, fields) if fields else sliced
                if repaired != content:
                    choice.message.content = repaired
            return choice

    RobustOpenRouter.__name__ = "RobustOpenRouter"
    return RobustOpenRouter


def clear_stale_profile_locks(profile_dir: str) -> list[str]:
    """Remove Chrome's Singleton* lock files from the persistent profile.

    The profile lives on EFS and outlives the container. When a task's Chrome
    is killed at deploy, its `SingletonLock` (a symlink to hostname-pid) stays
    behind; the next container's Chrome reads a foreign hostname, decides the
    profile is "in use on another computer" and exits before CDP is up
    (2026-09-15, bt_c75e532f). One Chrome at a time is already guaranteed by
    _PROFILE_LOCK, so these are always stale when we get here.
    """
    removed: list[str] = []
    try:
        for name in os.listdir(profile_dir):
            if name.startswith("Singleton"):
                path = os.path.join(profile_dir, name)
                try:
                    os.unlink(path)
                    removed.append(name)
                except OSError:
                    logger.warning("could not remove stale %s", path, exc_info=True)
    except FileNotFoundError:
        pass
    if removed:
        logger.info("Cleared stale Chrome profile locks: %s", ", ".join(removed))
    return removed


class BrowserGoalRunner:
    def __init__(
        self,
        config: Any,
        redis: Any,
        postgres: Any,
        vault: Any,
        agent_engine: Any = None,
        profiles: Any = None,
    ):
        self.config = config
        self.redis = redis
        self.postgres = postgres
        self.vault = vault
        # Chat model used only to WORD the final report (cheap, text-only).
        self.agent = agent_engine
        # Requester's saved details (name/phone/addresses…) go into every task.
        self.profiles = profiles
        self._running: dict[str, asyncio.Task] = {}

    # ── public API ───────────────────────────────────────────────────

    def start(self, goal: str, requester: str, start_url: str = "") -> str:
        """Kick a task off in the background; returns its id immediately."""
        task_id = f"bt_{uuid.uuid4().hex[:8]}"
        t = asyncio.create_task(self.run(goal, requester, start_url=start_url, task_id=task_id))
        self._running[task_id] = t
        t.add_done_callback(lambda _t: self._running.pop(task_id, None))
        return task_id

    async def cancel(self, task_id: str) -> bool:
        await self.redis.cache_set(f"browser_task:{task_id}:cancel", "1", ttl=3600)
        return task_id in self._running

    async def run(
        self, goal: str, requester: str, *, start_url: str = "", task_id: str | None = None
    ) -> dict:
        task_id = task_id or f"bt_{uuid.uuid4().hex[:8]}"
        await self.postgres.save_browser_task(
            {
                "task_id": task_id,
                "requester": requester,
                "goal": goal,
                "start_url": start_url,
                "status": "queued",
            }
        )
        if _PROFILE_LOCK.locked():
            await self._dm(
                requester,
                f"Queued browser task `{task_id}` — another one is running; "
                "yours starts right after.",
            )

        outcome: dict = {}
        async with _PROFILE_LOCK:
            await self.postgres.update_browser_task(task_id, {"status": "running"})
            clear_stale_profile_locks(self.config.browser_profile_dir)
            try:
                for attempt in range(2):  # one restart allowed after a login capture
                    outcome = await self._run_once(goal, requester, start_url, task_id)
                    if not outcome.get("restart"):
                        break
                    await self._dm(requester, f"Login saved — restarting `{task_id}` with it.")
            except TimeoutError:
                outcome = {
                    "success": False,
                    "error": f"Timed out after {self.config.browser_task_timeout // 60} minutes.",
                }
            except Exception as e:  # noqa: BLE001
                logger.exception("browser task %s crashed", task_id)
                outcome = {"success": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}

        status = (
            "done"
            if outcome.get("success")
            else ("cancelled" if outcome.get("cancelled") else "failed")
        )
        await self.postgres.update_browser_task(
            task_id,
            {
                "status": status,
                "success": bool(outcome.get("success")),
                "result": (outcome.get("result") or "")[:4000],
                "final_url": outcome.get("final_url", ""),
                "steps": int(outcome.get("steps") or 0),
                "cost_usd": float(outcome.get("cost_usd") or 0.0),
                "error": (outcome.get("error") or "")[:500],
                "finished_at": datetime.now(UTC),
            },
        )
        await self._report(requester, task_id, goal, outcome)
        return {"task_id": task_id, **outcome}

    # ── one attempt ──────────────────────────────────────────────────

    async def _run_once(self, goal: str, requester: str, start_url: str, task_id: str) -> dict:
        from browser_use import Agent, BrowserProfile, Tools
        from browser_use.agent.views import ActionResult

        llm = self._llm()
        sensitive = await self.vault.as_sensitive_data(requester)
        sites = sorted({k.replace("https://*.", "").replace("https://", "") for k in sensitive})
        state: dict[str, Any] = {"restart": False}
        tools = Tools()

        @tools.action(
            "Ask the requesting human one clear question and wait for their reply. "
            "Use for a captcha or 'prove you are human' wall, a one-time code sent to "
            "their phone, a choice only they can make, or missing information."
        )
        async def ask_human(question: str, browser_session) -> ActionResult:
            shot = await self._safe_shot(browser_session)
            await self._dm(
                requester,
                f"*Quick one from me* 🙋\n{question}\n\n"
                f"_Reply here and I'll carry on. (ref {task_id})_",
                screenshot=shot,
            )
            reply = await self._wait_human(task_id, requester, HUMAN_WAIT_SECONDS)
            if reply is None:
                return ActionResult(error="The human did not reply within 15 minutes.")
            return ActionResult(
                extracted_content=f"Human replied: {reply}",
                long_term_memory=f"Human said: {reply[:200]}",
            )

        @tools.action(
            "Before placing an order, paying, or any irreversible step, send the requesting "
            "human a one-line summary (what, amount, when/where) and wait. Returns "
            "'confirmed' or 'declined'."
        )
        async def confirm_with_human(summary: str, browser_session) -> ActionResult:
            shot = await self._safe_shot(browser_session)
            await self._dm(
                requester,
                f"*Ready to go — okay to proceed?* 💳\n{summary}\n\n"
                f"_Reply *confirm* to go ahead, or *no* to stop. (ref {task_id})_",
                screenshot=shot,
            )
            reply = await self._wait_human(task_id, requester, HUMAN_WAIT_SECONDS)
            if reply and _YES.match(reply):
                return ActionResult(
                    extracted_content="confirmed", long_term_memory="Human confirmed the step."
                )
            return ActionResult(
                extracted_content="declined",
                long_term_memory="Human declined; do not proceed with that step.",
            )

        @tools.action(
            "Request a saved login for a website when no placeholder exists for it. "
            "Pass the site domain (e.g. amazon.in). The human adds it through a secure "
            "form; the task restarts with the login available."
        )
        async def request_login(site: str) -> ActionResult:
            from agent7.tools.browser_vault import normalize_site

            site = normalize_site(site)
            await self._dm_login_request(requester, site, task_id)
            ok = await self._wait_vault(requester, site, LOGIN_WAIT_SECONDS)
            if ok:
                state["restart"] = True
                return ActionResult(
                    is_done=True,
                    success=True,
                    extracted_content=f"Login for {site} saved; restarting the task with it.",
                )
            return ActionResult(error=f"No login for {site} was provided within 15 minutes.")

        @tools.action(
            "Save a personal detail you just learned about the requester (from their "
            "reply or the page) so future tasks don't ask again — e.g. phone, "
            "home_address, date_of_birth, shirt_size. Never card numbers, full ID "
            "numbers or passwords."
        )
        async def remember_detail(key: str, value: str) -> ActionResult:
            if self.profiles is None:
                return ActionResult(extracted_content="Profile store unavailable; not saved.")
            kept, refused = await self.profiles.save(requester, {key: value})
            if refused:
                return ActionResult(
                    extracted_content=f"Refused to store {key}: looks like a card/ID/secret."
                )
            return ActionResult(
                extracted_content=f"Saved {', '.join(kept)} to the requester's details.",
                long_term_memory=f"Saved requester detail {key}.",
            )

        @tools.action(
            "Ask the requester for personal details a form needs that are NOT in their "
            "saved details (e.g. 'delivery address and mobile number'). Sends them a "
            "one-tap form plus lets them reply in chat; returns their updated details."
        )
        async def request_details(what: str, browser_session) -> ActionResult:
            shot = await self._safe_shot(browser_session)
            await self._dm(
                requester,
                f"*Need a couple of details to finish* ✍️\n{what}\n\n"
                f"_Reply here, or use the form below, and I'll carry on. (ref {task_id})_",
                screenshot=shot,
            )
            try:
                from agent7.tools.user_profile import send_details_form

                await send_details_form(requester)
            except Exception:  # noqa: BLE001
                logger.debug("details form DM failed", exc_info=True)
            reply = await self._wait_details(task_id, requester, HUMAN_WAIT_SECONDS)
            if reply is None:
                return ActionResult(
                    error="The human did not provide the details within 15 minutes."
                )
            prof = await self.profiles.for_task(requester) if self.profiles else ""
            return ActionResult(
                extracted_content=(f"Human replied: {reply}\n" if reply else "") + prof,
                long_term_memory="Requester provided the missing details.",
            )

        async def should_stop() -> bool:
            return bool(await self.redis.cache_get(f"browser_task:{task_id}:cancel"))

        from agent7.tools.browser_vault import BrowserVault

        task_text = goal.strip()
        if start_url:
            task_text = f"Start at {start_url}.\n{task_text}"
        task_text += "\n\n" + BrowserVault.placeholder_hint(sites)
        if self.profiles is not None:
            try:
                details = await self.profiles.for_task(requester)
            except Exception:  # noqa: BLE001
                logger.warning("profile lookup failed for %s", requester, exc_info=True)
                details = ""
            if details:
                task_text += "\n\n" + details

        profile = BrowserProfile(
            user_data_dir=self.config.browser_profile_dir,
            headless=bool(self.config.browser_headless),
            user_agent=getattr(self.config, "browser_user_agent", None) or None,
            chromium_sandbox=False,
            args=["--disable-dev-shm-usage", "--no-first-run", "--no-default-browser-check"],
            keep_alive=False,
            downloads_path=os.path.join(self.config.browser_profile_dir, "..", "downloads"),
        )
        # After custom actions are registered: let the LLM wrapper repair the
        # parameter names the model gets wrong against the real schemas.
        try:
            llm.a7_action_fields = action_fields(tools)
        except Exception:  # noqa: BLE001
            pass
        agent = Agent(
            task=task_text,
            llm=llm,
            browser_profile=profile,
            tools=tools,
            sensitive_data=sensitive or None,
            extend_system_message=BROWSER_SYSTEM_EXTENSION,
            use_vision=True,
            use_judge=True,
            judge_llm=llm,
            max_failures=5,
            step_timeout=120,
            llm_timeout=90,
            calculate_cost=True,
            register_should_stop_callback=should_stop,
        )

        async def _capture(running_agent) -> None:
            # Keep the latest page image so the final DM always shows the
            # end state, even if the framework's own history has none.
            try:
                state["shot"] = await running_agent.browser_session.take_screenshot()
            except Exception:  # noqa: BLE001
                pass

        history = await asyncio.wait_for(
            agent.run(max_steps=int(self.config.browser_max_steps), on_step_end=_capture),
            timeout=int(self.config.browser_task_timeout),
        )
        if state["restart"]:
            return {"restart": True}

        cancelled = bool(await self.redis.cache_get(f"browser_task:{task_id}:cancel"))
        final = history.final_result() or ""
        judged = history.is_successful()
        success = bool(history.is_done()) and (judged is not False) and not cancelled
        urls = [u for u in (history.urls() or []) if u]
        shots = history.screenshots(n_last=1) or []
        cost = 0.0
        try:
            svc = getattr(agent, "token_cost_service", None)
            if svc is not None:
                cost = float((await svc.get_usage_summary()).total_cost)
        except Exception:  # noqa: BLE001
            pass
        errors = "; ".join(e for e in (history.errors() or []) if e)[:300]
        return {
            "success": success,
            "cancelled": cancelled,
            "result": final,
            "final_url": urls[-1] if urls else "",
            "steps": history.number_of_steps(),
            "cost_usd": cost,
            "judgement": history.judgement() if hasattr(history, "judgement") else None,
            "last_screenshot": (shots[-1] if shots else None) or state.get("shot"),
            "error": "" if success else (errors or "not completed"),
        }

    # ── plumbing ─────────────────────────────────────────────────────

    def _llm(self):
        from browser_use.llm.openrouter.chat import ChatOpenRouter

        ChatOpenRouter = make_robust_openrouter(ChatOpenRouter)  # noqa: N806
        keys = [k for k in self.config.openrouter_keys if k]
        # Prefer the key with credit: key 2 became the working key when the
        # primary hit its limit (2026-09-15); the engine's own failover
        # covers chat, this covers the browser sub-agent.
        key = keys[-1] if len(keys) > 1 else (keys[0] if keys else "")
        return ChatOpenRouter(
            model=self.config.browser_model,
            api_key=key,
            http_referer=os.environ.get("AGENT7_HTTP_REFERER") or None,
            max_retries=3,
            timeout=90,
        )

    @staticmethod
    async def _safe_shot(browser_session) -> bytes | None:
        try:
            return await browser_session.take_screenshot()
        except Exception:  # noqa: BLE001
            return None

    async def _dm(self, user_id: str, text: str, screenshot: bytes | None = None) -> None:
        from agent7.tools.browser_vault import strip_placeholders_for_display
        from agent7.tools.mcp_servers.internal_tools import _get_slack_client, send_proactive_dm

        text = strip_placeholders_for_display(text)
        if screenshot:
            try:
                client = _get_slack_client()
                dm = await client.conversations_open(users=[user_id])
                await client.files_upload_v2(
                    channel=dm["channel"]["id"],
                    content=screenshot,
                    filename="browser.png",
                    initial_comment=text,
                )
                return
            except Exception:  # noqa: BLE001
                logger.debug("screenshot upload failed; sending text only", exc_info=True)
        await send_proactive_dm(user_id, text)

    async def _dm_login_request(self, user_id: str, site: str, task_id: str) -> None:
        from agent7.tools.mcp_servers.internal_tools import _get_slack_client

        client = _get_slack_client()
        dm = await client.conversations_open(users=[user_id])
        await client.chat_postMessage(
            channel=dm["channel"]["id"],
            text=f"Agent 7 needs a login for {site} to continue.",
            unfurl_links=False,
            unfurl_media=False,
            blocks=[
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            f"*I need your login for {site} to carry on* 🔐\n"
                            "It goes straight into the vault under your name — I never see "
                            "it, and no one else's tasks can use it unless you mark it as a "
                            f"company account. _(ref {task_id})_"
                        ),
                    },
                },
                {
                    "type": "actions",
                    "elements": [
                        {
                            "type": "button",
                            "style": "primary",
                            "text": {"type": "plain_text", "text": f"Add login for {site}"},
                            "action_id": "agent7_add_login",
                            "value": json.dumps({"site": site, "task_id": task_id}),
                        }
                    ],
                },
            ],
        )

    async def _wait_human(self, task_id: str, requester: str, timeout: int) -> str | None:
        await self.redis.cache_set(f"browser_task:pending_q:{requester}", task_id, ttl=timeout + 60)
        deadline = asyncio.get_event_loop().time() + timeout
        key = f"browser_task:{task_id}:reply"
        while asyncio.get_event_loop().time() < deadline:
            reply = await self.redis.cache_get(key)
            if reply:
                await self.redis.cache_set(key, "", ttl=1)
                await self.redis.cache_set(f"browser_task:pending_q:{requester}", "", ttl=1)
                return str(reply)
            if await self.redis.cache_get(f"browser_task:{task_id}:cancel"):
                return None
            await asyncio.sleep(_POLL_SECONDS)
        await self.redis.cache_set(f"browser_task:pending_q:{requester}", "", ttl=1)
        return None

    async def _wait_details(self, task_id: str, requester: str, timeout: int) -> str | None:
        """Resolve on a chat reply ("" if the form was submitted instead)."""
        await self.redis.cache_set(f"browser_task:pending_q:{requester}", task_id, ttl=timeout)
        deadline = asyncio.get_event_loop().time() + timeout
        try:
            while asyncio.get_event_loop().time() < deadline:
                reply = await self.redis.cache_get(f"browser_task:{task_id}:reply")
                if reply:
                    await self.redis.cache_set(f"browser_task:{task_id}:reply", "", ttl=1)
                    return str(reply)
                if await self.redis.cache_get(f"profile_updated:{requester}"):
                    await self.redis.cache_set(f"profile_updated:{requester}", "", ttl=1)
                    return ""
                await asyncio.sleep(_POLL_SECONDS)
            return None
        finally:
            await self.redis.cache_set(f"browser_task:pending_q:{requester}", "", ttl=1)

    async def _wait_vault(self, user_id: str, site: str, timeout: int) -> bool:
        key = f"vault_updated:{user_id}:{site}"
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            if await self.redis.cache_get(key):
                await self.redis.cache_set(key, "", ttl=1)
                return True
            await asyncio.sleep(_POLL_SECONDS)
        return False

    async def _compose_report(self, goal: str, outcome: dict) -> str:
        """The DM a good assistant would write — outcome first, concrete
        result, nothing about navigating and steps. The raw run log is the
        INPUT, never the message (2026-09-15 feedback: the raw log was
        'not at all human readable')."""
        raw = (outcome.get("result") or "").strip()
        err = (outcome.get("error") or "").strip()
        status = (
            "completed"
            if outcome.get("success")
            else ("cancelled by the requester" if outcome.get("cancelled") else "NOT completed")
        )
        if self.agent is not None:
            try:
                text = (
                    await self.agent.run_agentic_loop(
                        system_prompt=REPORT_PROMPT,
                        messages=[
                            {
                                "role": "user",
                                "content": (
                                    f"Goal: {goal}\nStatus: {status}\n"
                                    f"Blocking error (if any): {err or 'none'}\n"
                                    f"Raw run log:\n{raw[:6000]}"
                                ),
                            }
                        ],
                        tool_schemas=[],
                        max_iterations=1,
                        user_id="system",
                    )
                ).text.strip()
                if text:
                    return text
            except Exception:  # noqa: BLE001
                logger.debug("report compose failed; using fallback", exc_info=True)
        # Deterministic fallback: first sentences of the log, trimmed.
        first = re.split(r"(?<=[.!?])\s+", raw)[:3]
        body = " ".join(first)[:600] or ("Blocked: " + err if err else "No details.")
        return body

    async def _report(self, requester: str, task_id: str, goal: str, outcome: dict) -> None:
        if outcome.get("restart"):
            return
        head = (
            "✅ *Done*"
            if outcome.get("success")
            else ("⏹ *Stopped*" if outcome.get("cancelled") else "⚠️ *Couldn't finish this one*")
        )
        body = await self._compose_report(goal, outcome)
        meta = []
        if outcome.get("steps"):
            meta.append(f"{outcome['steps']} steps")
        if outcome.get("cost_usd"):
            meta.append(f"${outcome['cost_usd']:.2f}")
        meta.append(f"ref {task_id}")
        text = f"{head}\n{body}\n_{' · '.join(meta)}_"
        shot = outcome.get("last_screenshot")
        shot_bytes: bytes | None = None
        if isinstance(shot, bytes):
            shot_bytes = shot
        elif isinstance(shot, str) and len(shot) > 100:
            try:
                import base64

                shot_bytes = (
                    base64.b64decode(shot) if not os.path.exists(shot) else open(shot, "rb").read()
                )
            except Exception:  # noqa: BLE001
                shot_bytes = None
        await self._dm(requester, text, screenshot=shot_bytes)


# ── agent-facing tools ───────────────────────────────────────────────


def register_browser_tools(registry: Any, runner: BrowserGoalRunner | None, postgres: Any) -> None:
    if runner is None:
        return

    async def browser_task(user_id: str, goal: str, start_url: str = "") -> str:
        goal = (goal or "").strip()
        if len(goal) < 8:
            return "Error: give a concrete goal (what to do, on which site, with what details)."
        task_id = runner.start(goal, user_id, start_url=start_url)
        return (
            f"Started browser task `{task_id}`. It runs in the background — I'll DM you "
            f"when it's done, or if it needs a code, a choice, or a confirmation from you. "
            f"Tell the requester exactly this; do not claim the task is already complete."
        )

    async def browser_task_status(task_id: str) -> str:
        row = await postgres.get_browser_task(task_id)
        if not row:
            return f"No browser task {task_id!r}."
        return (
            f"[{row['task_id']}] {row['status']} — {row['goal'][:120]}"
            + (f"\nResult: {row['result'][:800]}" if row.get("result") else "")
            + (f"\nError: {row['error']}" if row.get("error") else "")
        )

    async def browser_cancel(task_id: str) -> str:
        was_running = await runner.cancel(task_id)
        return f"Cancel requested for {task_id}." + (
            "" if was_running else " (It wasn't running; if queued it will be skipped.)"
        )

    registry.register_custom_tool(
        name="browser_task",
        description=(
            "Do something on a WEBSITE with a real browser: fill or submit forms, log in "
            "to portals, place orders, book tables/tickets, download files, check a page. "
            "Runs in the background and DMs the requester the outcome; it will ask them "
            "directly for codes/choices/confirmations. Use whenever no native tool "
            "(Gmail/Calendar/Drive/Sheets/GitHub) can do the job. Give a precise goal with "
            "all details the requester provided. Call it IMMEDIATELY: never ask for a "
            "name, phone, email or address first — the task carries the requester's saved "
            "details and asks them itself, with a form, for whatever is missing. A previous "
            "browser task failing is never a reason not to start a new one."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "description": (
                        "Exactly what to accomplish, with every detail given "
                        "(site, items, dates, names, amounts)."
                    ),
                },
                "start_url": {"type": "string", "description": "Optional URL to start from."},
            },
            "required": ["goal"],
        },
        handler=browser_task,
    )
    registry.register_custom_tool(
        name="browser_task_status",
        description="Status/result of a browser task by id (bt_...).",
        input_schema={
            "type": "object",
            "properties": {"task_id": {"type": "string"}},
            "required": ["task_id"],
        },
        handler=browser_task_status,
    )
    async def list_my_logins(user_id: str) -> str:
        allv = await runner.vault.get_all()
        own = sorted(allv.get(user_id, {}))
        shared = sorted(allv.get("shared", {}))
        if not own and not shared:
            return "No saved logins yet. Offer add_login_form for the site they need."
        parts = []
        if own:
            parts.append("Your logins: " + ", ".join(own))
        if shared:
            parts.append("Company (shared) logins: " + ", ".join(shared))
        return "\n".join(parts)

    async def forget_login(user_id: str, site: str, shared: bool = False) -> str:
        ok = await runner.vault.delete_login(user_id, site, shared=bool(shared))
        return f"Removed the {'company' if shared else 'saved'} login for {site}." if ok else (
            f"No {'company' if shared else 'saved'} login for {site} under you."
        )

    async def add_login_form(user_id: str, site: str) -> str:
        from agent7.tools.browser_vault import normalize_site

        await runner._dm_login_request(user_id, normalize_site(site), "manual")
        return f"Sent the secure login form for {normalize_site(site)} in DM."

    registry.register_custom_tool(
        name="list_my_logins",
        description=(
            "Which website logins the requester has saved (their own + company-shared). "
            "Names only, never values."
        ),
        input_schema={"type": "object", "properties": {}, "required": []},
        handler=list_my_logins,
    )
    registry.register_custom_tool(
        name="forget_login",
        description=(
            "Delete the requester's saved login for a site (shared=true for a company login)."
        ),
        input_schema={
            "type": "object",
            "properties": {"site": {"type": "string"}, "shared": {"type": "boolean"}},
            "required": ["site"],
        },
        handler=forget_login,
    )
    registry.register_custom_tool(
        name="add_login_form",
        description=(
            "DM the requester the secure form to save a website login "
            "(they type it; the model never sees it)."
        ),
        input_schema={
            "type": "object",
            "properties": {"site": {"type": "string", "description": "Domain, e.g. amazon.in"}},
            "required": ["site"],
        },
        handler=add_login_form,
    )
    registry.register_custom_tool(
        name="browser_cancel",
        description="Stop a running or queued browser task by id.",
        input_schema={
            "type": "object",
            "properties": {"task_id": {"type": "string"}},
            "required": ["task_id"],
        },
        handler=browser_cancel,
    )
