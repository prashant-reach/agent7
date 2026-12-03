# Agent 7

[![CI](https://github.com/prashant-reach/agent7/actions/workflows/ci.yml/badge.svg)](https://github.com/prashant-reach/agent7/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

An AI Chief of Staff for your team. It lives in Slack, works across email,
calendar, docs, spreadsheets, GitHub and the open web, and remembers what
happened last week.

<p align="center">
  <img src="docs/assets/demo.gif" width="760" alt="A Slack conversation: Agent 7 finds a meeting slot and books it, reads a PDF quote, then fills in a vendor form in a browser and reports back.">
</p>

You talk to it like a colleague. It does the work instead of describing it:
books the meeting, updates the sheet, chases the reply, fills in the vendor
form, writes the minutes, and tells you when something is about to be dropped.

Agent 7 was built and run in production at a startup before being opened up.
The comments in the code still carry the dates and incidents that shaped it,
with names changed.

## What it looks like

The images on this page are recreations of real conversations with invented
people and data, rendered by `docs/demo/render.py`. The message formats are
the ones the code produces.

**It reads what you actually send.** Screenshots, code blocks, pasted tables,
PDFs, Word and Excel files.

<p align="center"><img src="docs/assets/files.png" width="700" alt="Agent 7 reads a screenshot of an error, a pasted API response and a table, and explains the cause."></p>

**It uses a browser, and only interrupts for what it cannot do alone.** A
one-time code, and a confirmation before money moves.

<p align="center"><img src="docs/assets/handoff.png" width="700" alt="Agent 7 orders office supplies: it asks for a one-time code, asks for confirmation before paying, then reports the order number."></p>

**It keeps track so you do not have to.** A morning briefing, nudges, and
tasks that close when the work shows up in your email.

<p align="center"><img src="docs/assets/briefing.png" width="700" alt="A morning briefing with meetings, items due today and items waiting on others, followed by task updates."></p>

## What it does

**In conversation (Slack DMs, mentions, threads, and email)**

- Reads and acts on Gmail, Calendar, Drive, Docs and Sheets for anyone in your
  Google Workspace, through one service account with domain-wide delegation.
- Reads what people actually send: PDFs, Word and Excel files, screenshots,
  code blocks and tables.
- Tracks action items with owners, due dates and status, and closes them when
  the work shows up somewhere else (an email reply, a Slack message).
- Operates websites with a real browser: fills forms, logs in with saved
  credentials, places orders, books things, watches a page for a change. It
  asks the requester for one-time codes and confirms before money moves.
- Remembers people's details, decisions and context, and forgets on request.

**On its own schedule**

- Morning briefings, meeting prep, minutes of meeting from transcripts
  (tl;dv, Granola, Google Meet), with an approval step before anything is
  posted to a channel.
- Follow-up nudges, dropped-ball and stale-thread detection, tracking of email
  threads with people outside the company.
- Weekly digest, a founder scorecard, a daily engineering changelog across all
  GitHub repos and branches, and a filtered industry news feed.

## How it works

```
Slack (Socket Mode) ─┐
Email (Gmail)        ├─► message bus ─► handler ─► agent loop ─► tools
WhatsApp (Twilio)   ─┘                    │            │
                                          │            ├─ Google Workspace
                             retrieval ◄──┤            ├─ Slack, GitHub, AWS
                          (Qdrant + Postgres)          ├─ web search
                                          │            └─ browser (Chromium)
                          consolidation jobs (APScheduler)
```

- **Agent loop** (`agent7/engine/`): a tool-calling loop over any
  OpenAI-compatible endpoint (OpenRouter by default), with an approval policy
  per tool, duplicate-call detection and key failover.
- **Memory** (`agent7/stores/`, `agent7/retrieval/`): working memory in Redis,
  vector memory in Qdrant (episodic, semantic, procedural), structured state in
  Postgres. Retrieval fuses vector search with a recency-and-relevance pass.
  Memories decay and expire; facts overwrite instead of piling up.
- **Tools** (`agent7/tools/`): about 75 tools. Each one is a plain async
  function registered with a JSON schema.
- **Jobs** (`agent7/consolidation/jobs/`): about 35 scheduled jobs for the
  proactive behaviour above.
- **Browser** (`agent7/tools/browser_agent.py`): [Browser Use](https://github.com/browser-use/browser-use)
  driving Chromium with a persistent profile, a credential vault where the
  model only ever sees placeholders, and human handoff over Slack.

## Quick start

You need Docker, a Slack workspace where you can create an app, and an
[OpenRouter](https://openrouter.ai) key. Google Workspace is optional but is
where most of the value is.

```bash
git clone https://github.com/prashant-reach/agent7.git
cd agent7
cp .env.example .env
```

1. **Create the Slack app.** At api.slack.com/apps choose *Create New App →
   From a manifest* and paste `config/slack_app_manifest.yaml`. Install it to
   your workspace, then copy the bot token (`xoxb-`), an app-level token with
   `connections:write` (`xapp-`), and the signing secret into `.env`.
2. **Add model keys** to `.env`: `AGENT7_DEEPSEEK_API_KEY` is your OpenRouter
   key (the name is historical), and `AGENT7_GEMINI_API_KEY` is used for
   embeddings.
3. **Say who it works for** in `.env`:

   ```bash
   AGENT7_ORG_NAME=Acme
   AGENT7_ORG_DESCRIPTION=a B2B payments startup in Berlin
   AGENT7_ORG_EMAIL_DOMAIN=acme.com
   ```

4. **Start it.**

   ```bash
   docker compose up --build
   ```

   This starts the agent, Postgres, Redis and Qdrant. The schema is created on
   first boot. DM the bot in Slack.

To run without Docker for the agent itself: `pip install -e ".[dev]"`,
`playwright install chromium`, start the three data stores with
`docker compose up postgres redis qdrant`, then
`uvicorn agent7.main:app --port 8080`.

## Make it yours

**Rename it.** The agent calls itself whatever you set:

```bash
AGENT7_AGENT_NAME=Jarvis
```

That changes the name in every prompt, tool description and Slack message.
Set the Slack app's display name to match. `agent7` remains the package name
and the prefix for environment variables.

<p align="center"><img src="docs/assets/rename.png" width="560" alt="The same agent answering as Jarvis."></p>

**Change its voice and rules.** The whole personality lives in
`config/prompts/system_prompt.md`. Edit it freely.

**Decide what needs approval.** `config/approval_policies.yaml` maps each tool
to `auto_approve`, `require_approval` or `auto_deny`. Read the note under
*Security* before deploying.

**Tune the news feed.** The search topics in
`agent7/consolidation/jobs/news_monitor.py` are an example set for a
wealth-tech company. Replace them with your industry's.

## Connecting things

| Integration | What to set | Notes |
|---|---|---|
| Google Workspace | `AGENT7_GOOGLE_SERVICE_ACCOUNT_JSON`, `AGENT7_GOOGLE_ADMIN_EMAIL` | Service account with domain-wide delegation for Gmail, Calendar, Drive, Sheets, Docs and Directory (read-only). Scopes are listed at the top of `agent7/tools/google_workspace.py`. |
| Agent's own mailbox | `AGENT7_AGENT7_EMAIL` | People can email or CC the agent. |
| GitHub | `AGENT7_GITHUB_TOKEN`, `AGENT7_GITHUB_ORG` | Read-only token. Powers the changelog and "what did X ship". |
| Meeting transcripts | `AGENT7_TLDV_API_KEY` or `AGENT7_GRANOLA_API_KEY` | Minutes go to `AGENT7_MOM_SLACK_CHANNEL` after approval. |
| Browser logins | AWS Secrets Manager secret `agent7/browser/logins` | Saved through a Slack form, per person, optionally shared. |
| WhatsApp | `AGENT7_TWILIO_*` | Optional channel. |

Every setting is documented in `.env.example` and `agent7/config.py`.

## Security

Agent 7 is powerful by design. Before you deploy it:

- **Domain-wide delegation lets it act as any user in your Workspace.** Treat
  the service account key like a root credential.
- **The shipped approval policy is permissive.** It runs almost everything
  without asking, because that is what worked for a small team that trusts
  each other. Only deleting calendar events and archiving channels are gated.
  Tighten `config/approval_policies.yaml` (and set
  `default_action: require_approval`) for anything larger.
- **Website logins** are stored in AWS Secrets Manager and typed by the
  framework. The model sees placeholder names, never values. Card numbers and
  government IDs are refused by the details store.
- **The browser does not solve captchas.** It hands them, and one-time codes,
  to the person who asked.
- **Everything people say to it is stored** as memory unless they ask it to
  forget. Tell your team.

To report a vulnerability, see [SECURITY.md](SECURITY.md).

## Deploying

`infra/terraform/` contains the AWS stack it ran on: ECS Fargate (ARM64),
RDS Postgres, ElastiCache Redis, a Qdrant sidecar on EFS, Secrets Manager and
CloudWatch alarms. You supply a VPC and a subnet. See
`infra/terraform/README.md`. Any host that runs the container and the three
data stores will work.

## Known limitations

- **Timezone.** Scheduled jobs and several prompts assume India Standard Time.
  Making this a setting is the most useful first contribution.
- **One workspace.** It is single-tenant: one Slack workspace, one Google
  Workspace, one deployment.
- **One browser task at a time**, sharing one Chromium profile.
- **Lint debt.** The test suite is green but `ruff check` reports several
  hundred style findings, mostly long lines. CI gates on tests and on real
  errors only.

## Development

```bash
pip install -e ".[dev]"
pytest tests/unit          # about 800 tests, no network or services needed
ruff check agent7 --select E9,F63,F7,F82
```

`tests/integration` and `tests/e2e` need the data stores running.

Contributions are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).
