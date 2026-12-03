# agent7 AWS infrastructure

Separate, self-contained Terraform stack for agent7 — own state, own
lifecycle. Deliberately simple: one ECS Fargate service (agent7 is a single
process), reusing the account's existing default VPC and a public subnet
rather than provisioning new networking. No public inbound access — Slack
Socket Mode and IMAP-style connections are outbound-only from the task.

## Prerequisites

- Terraform >= 1.6 (`brew install hashicorp/tap/terraform`)
- AWS credentials your shell can use directly (this repo's provider config
  reads the standard AWS credential chain — if your account uses a custom
  SSO/login-session mechanism that only the `aws` CLI recognizes, run
  `aws configure export-credentials --format env` yourself in your own
  terminal to bridge it; don't paste real credentials into a chat session)

## First-time setup

```bash
cd infra/terraform
terraform init
terraform plan -var="image_tag=<something>"   # review before applying
terraform apply -var="image_tag=<something>"
```

`image_tag` has no default on purpose — never float on `:latest`, always
pass the exact tag you're deploying.

## After the first apply

1. **Push the real image** to the ECR repo from the `ecr_repository_url`
   output, tagged with whatever `image_tag` you applied with.
2. **Populate real secrets** — Terraform creates `agent7/<env>/app` with
   `REPLACE_ME` placeholders and explicitly ignores further changes to it
   (see `secrets.tf`), so your real values won't be reverted on the next
   `terraform apply`:
   ```bash
   aws secretsmanager put-secret-value \
     --secret-id agent7/prod/app \
     --secret-string file://real-secrets.json
   ```
   Build `real-secrets.json` with the same keys as
   `local.app_secret_placeholders` in `secrets.tf` — pull the real values
   from agent7's existing `.env` (never commit that file anywhere).
3. **Subscribe to the alerts topic** — the `sns_alerts_topic_arn` output has
   no subscribers by default:
   ```bash
   aws sns subscribe --topic-arn <arn> --protocol email --notification-endpoint you@example.com
   ```
4. **Force a new deployment** once secrets are populated so the task picks
   them up:
   ```bash
   aws ecs update-service --cluster <ecs_cluster_name output> --service agent7 --force-new-deployment
   ```

## Notes

- Aurora and ElastiCache are dedicated to agent7, not shared with any other
  project's data plane in this account.
- `db_subnet_ids` (main.tf) spans 2 subnets/AZs because AWS requires that
  for RDS/ElastiCache subnet groups even for a single-AZ deployment — the
  ECS task itself still only runs in the one subnet set via `var.subnet_id`.
- Do not run `terraform destroy` without checking `prevent_destroy` guards
  first (ECR repo, S3 archive bucket) — those are intentionally protected.
