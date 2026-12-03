#!/usr/bin/env bash
# agent7 — first-time AWS deploy. Run this yourself; it needs your AWS
# credentials and reads real secrets from .env, neither of which should
# pass through a chat session. Safe to re-run — each step is idempotent
# or checks before acting.
set -euo pipefail

cd "$(dirname "$0")"
REPO_ROOT="$(cd ../.. && pwd)"
IMAGE_TAG="${1:-v1}"

echo "==> terraform init/plan/apply"
terraform init
terraform plan -var="image_tag=${IMAGE_TAG}" -out=tfplan
echo "Review the plan above. Press Enter to apply, or Ctrl-C to abort."
read -r _
terraform apply tfplan
rm -f tfplan

ECR_URL=$(terraform output -raw ecr_repository_url)
CLUSTER=$(terraform output -raw ecs_cluster_name)
APP_SECRET_ARN=$(terraform output -raw app_secret_arn)
LOG_GROUP=$(terraform output -raw cloudwatch_log_group)

echo "==> Build and push the image to $ECR_URL:$IMAGE_TAG"
aws ecr get-login-password --region ap-south-1 | \
  docker login --username AWS --password-stdin "${ECR_URL%/*}"
docker build -f "$REPO_ROOT/infra/docker/Dockerfile.agent" -t "$ECR_URL:$IMAGE_TAG" "$REPO_ROOT"
docker push "$ECR_URL:$IMAGE_TAG"

echo "==> Populate real secrets from .env into Secrets Manager"
if [ ! -f "$REPO_ROOT/.env" ]; then
  echo "No .env found at $REPO_ROOT/.env — skipping secrets population. Run this manually later."
else
  python3 - "$REPO_ROOT/.env" "$APP_SECRET_ARN" <<'PYEOF'
import json, sys, subprocess

env_path, secret_arn = sys.argv[1], sys.argv[2]
values = {}
with open(env_path) as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        values[key.strip()] = val.strip()

# Only the keys the Terraform-managed app secret actually expects.
wanted = [
    "AGENT7_ANTHROPIC_API_KEY", "AGENT7_SLACK_BOT_TOKEN", "AGENT7_SLACK_APP_TOKEN",
    "AGENT7_SLACK_SIGNING_SECRET", "AGENT7_TWILIO_ACCOUNT_SID", "AGENT7_TWILIO_AUTH_TOKEN",
    "AGENT7_TWILIO_PHONE_NUMBER", "AGENT7_OPENAI_API_KEY", "AGENT7_DEEPSEEK_API_KEY",
    "AGENT7_GEMINI_API_KEY",
    "AGENT7_GRANOLA_API_KEY", "AGENT7_GOOGLE_SERVICE_ACCOUNT_JSON",
    "AGENT7_GOOGLE_ADMIN_EMAIL",
]
payload = {k: values.get(k, "") for k in wanted}
missing = [k for k in wanted if not payload[k] and k not in (
    "AGENT7_TWILIO_ACCOUNT_SID", "AGENT7_TWILIO_AUTH_TOKEN", "AGENT7_TWILIO_PHONE_NUMBER",
    "AGENT7_GRANOLA_API_KEY", "AGENT7_GOOGLE_SERVICE_ACCOUNT_JSON", "AGENT7_GOOGLE_ADMIN_EMAIL",
)]
if missing:
    print(f"Missing required values in .env, not pushing secrets: {missing}", file=sys.stderr)
    sys.exit(1)

# Piped straight to the AWS CLI over stdin — never touches disk or terminal
# echo, never printed.
proc = subprocess.run(
    ["aws", "secretsmanager", "put-secret-value", "--secret-id", secret_arn, "--secret-string", "file:///dev/stdin"],
    input=json.dumps(payload), text=True,
)
sys.exit(proc.returncode)
PYEOF
  echo "Secrets populated."
fi

echo "==> Force a fresh deployment so the task picks up real secrets"
aws ecs update-service --cluster "$CLUSTER" --service agent7 --force-new-deployment --region ap-south-1 >/dev/null
echo "Deployment triggered. Watch it with:"
echo "  aws ecs describe-services --cluster $CLUSTER --services agent7 --region ap-south-1 --query 'services[0].deployments'"
echo "  aws logs tail $LOG_GROUP --follow --region ap-south-1"

echo "==> Subscribe to alerts (do this once)"
echo "  aws sns subscribe --topic-arn \$(terraform output -raw sns_alerts_topic_arn) --protocol email --notification-endpoint you@example.com"

echo "Done. See README.md for troubleshooting."
