# Security policy

Agent 7 holds broad access by design: a Google Workspace service account with
domain-wide delegation, a Slack bot token, a browser with saved logins. A flaw
here can matter a great deal, so reports are taken seriously.

## Reporting a vulnerability

Please do not open a public issue.

Use GitHub's private reporting: on this repository go to **Security → Report
a vulnerability**. Include what you found, how to reproduce it, and what an
attacker could do with it.

You should get an acknowledgement within a few days. Once a fix is released
you will be credited unless you would rather not be.

## What is in scope

- Prompt injection that makes the agent act on content it only read (an email,
  a web page, a shared file) against the requester's interest.
- Ways for one user to read or use another user's saved logins, details or
  private memories.
- Credentials reaching a model prompt, a log line or a Slack message.
- Approval-policy bypasses.

## What operators should know

- The shipped approval policy is permissive. Review
  `config/approval_policies.yaml` before deploying.
- Keep the service account key, Slack tokens and model keys in a secret
  manager, never in the image or the repository.
- The agent stores what people tell it. Tell your team, and give them the
  "forget" commands.
