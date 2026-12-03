# Contributing to Agent 7

Thanks for wanting to help. This project came out of one team's daily use, so
there is plenty that is rough or specific to how that team worked. Fixing
those things is exactly the kind of contribution that helps most.

## Getting set up

```bash
git clone https://github.com/prashant-reach/agent7.git
cd agent7
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/unit
```

The unit suite needs no network, no API keys and no running services. If it
is not green on a fresh clone, that is a bug worth an issue.

## Good first contributions

- **Timezone as a setting.** Jobs and prompts assume IST. Search for `IST` in
  `agent7/`.
- **Lint cleanup.** `ruff check agent7` lists the debt. Small, mechanical PRs
  per directory are easiest to review.
- **Another model provider or transcript source.** `agent7/utils/openrouter.py`
  and `agent7/tools/tldv_client.py` show the shape.
- **Docs for a setup step that confused you.**

## How to make a change

1. Open an issue first for anything larger than a bug fix, so we can agree on
   the approach before you spend time on it.
2. Branch from `main`.
3. Add or update a test. Most fixes in this codebase started as a real
   incident, and the test that pins it down is what keeps it fixed. Test
   docstrings say what went wrong; please keep doing that.
4. Run `pytest tests/unit` and
   `ruff check agent7 --select E9,F63,F7,F82` before pushing.
5. Open a pull request that says what changed and why, and how you checked it.

## Conventions

- **Tools** are async functions registered with a JSON schema
  (`registry.register_custom_tool`). A tool's return string is read by the
  model, so make it say exactly what happened, including when nothing did.
- **Prompts are code.** A prompt change needs the same care as a logic change.
  The persona and organisation names come from `agent7/org.py`; do not
  hardcode a company name.
- **No personal data in the repo.** Use invented names, `example.com`
  addresses and obviously fake IDs in tests and comments.
- **New outbound actions** (anything that sends, posts, pays or deletes) need
  an entry in `config/approval_policies.yaml`.

## Reporting bugs

Use the bug report template. The most useful reports include what you asked
the agent, what it did, what you expected, and the relevant log lines with
secrets removed.

Security issues do not go in public issues. See [SECURITY.md](SECURITY.md).

## Licence of contributions

By contributing you agree that your contribution is licensed under the
Apache License 2.0, the same as the project.
