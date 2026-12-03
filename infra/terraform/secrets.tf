# Two Secrets Manager secrets, one execution role (agent7 is a single
# service, so unlike a multi-service project there's no per-service split
# needed — everything is already scoped to this one task's own role):
#   agent7/<env>/infra — Terraform-managed (DB + Redis URLs, generated above).
#   agent7/<env>/app   — operator-managed (API keys). Terraform creates the
#                        secret with placeholders and ignores value changes,
#                        so the operator populates real values out-of-band
#                        without Terraform reverting them on the next apply.

resource "aws_secretsmanager_secret" "infra" {
  name                    = "agent7/${var.environment}/infra"
  recovery_window_in_days = 7
}

resource "aws_secretsmanager_secret_version" "infra" {
  secret_id = aws_secretsmanager_secret.infra.id
  secret_string = jsonencode({
    AGENT7_DATABASE_URL = local.database_url
    AGENT7_REDIS_URL    = local.redis_url
  })
}

locals {
  infra_secret_keys = ["AGENT7_DATABASE_URL", "AGENT7_REDIS_URL"]

  # Placeholder values only — the operator overwrites these with real
  # secrets out-of-band after the first apply (see README.md in this
  # directory). ignore_changes on the secret_version below keeps Terraform
  # from reverting the operator's real values back to REPLACE_ME.
  app_secret_placeholders = {
    AGENT7_ANTHROPIC_API_KEY    = "REPLACE_ME"
    AGENT7_SLACK_BOT_TOKEN      = "REPLACE_ME"
    AGENT7_SLACK_APP_TOKEN      = "REPLACE_ME"
    AGENT7_SLACK_SIGNING_SECRET = "REPLACE_ME"
    AGENT7_TWILIO_ACCOUNT_SID   = ""
    AGENT7_TWILIO_AUTH_TOKEN    = ""
    AGENT7_TWILIO_PHONE_NUMBER  = ""
    AGENT7_OPENAI_API_KEY       = "REPLACE_ME"
    AGENT7_DEEPSEEK_API_KEY     = "REPLACE_ME"
    # Credit-exhaustion fallback for AGENT7_DEEPSEEK_API_KEY: when the primary
    # OpenRouter key hits its spend limit (HTTP 402/403), every OpenRouter call
    # fails over to this one (see agent7/utils/openrouter.py). Listing it here
    # is what makes ECS inject it into the task (task_secrets in ecs.tf maps
    # keys(app_secret_placeholders)); the real value is written out-of-band via
    # `aws secretsmanager put-secret-value` and preserved by ignore_changes.
    # Optional — leave the value empty in Secrets Manager to disable the fallback.
    AGENT7_OPENROUTER_API_KEY_2 = "REPLACE_ME"
    AGENT7_GRANOLA_API_KEY      = ""

    # Gemini API key (Google AI Studio) — required for embeddings (memory
    # storage/retrieval via Qdrant). Read by agent7/config.py; previously
    # missing from this map, which meant it was never injected into the task.
    AGENT7_GEMINI_API_KEY = "REPLACE_ME"

    # (Web search rides AGENT7_DEEPSEEK_API_KEY via OpenRouter's :online
    # plugin — no separate search key.)

    # Native Google Workspace access — a service account key (full JSON) whose
    # client ID is authorized for domain-wide delegation in the Workspace
    # Admin console (Security → API controls → Domain-wide delegation) for the
    # scopes in agent7/tools/google_workspace.py::SCOPES. This is a manual
    # Admin-console step; Terraform can't do it. AGENT7_GOOGLE_ADMIN_EMAIL is a
    # super-admin the service account impersonates for org directory reads.
    AGENT7_GOOGLE_SERVICE_ACCOUNT_JSON = ""
    AGENT7_GOOGLE_ADMIN_EMAIL          = ""
  }
}

resource "aws_secretsmanager_secret" "app" {
  name                    = "agent7/${var.environment}/app"
  recovery_window_in_days = 7
}

resource "aws_secretsmanager_secret_version" "app" {
  secret_id     = aws_secretsmanager_secret.app.id
  secret_string = jsonencode(local.app_secret_placeholders)
  lifecycle {
    ignore_changes = [secret_string]
  }
}
