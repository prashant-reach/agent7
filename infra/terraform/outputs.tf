output "ecr_repository_url" {
  value       = aws_ecr_repository.app.repository_url
  description = "Push images here before the first `terraform apply` that references var.image_tag."
}

output "ecs_cluster_name" {
  value = aws_ecs_cluster.main.name
}

output "ecs_service_name" {
  value = aws_ecs_service.app.name
}

output "cloudwatch_log_group" {
  value = aws_cloudwatch_log_group.app.name
}

output "app_secret_arn" {
  value       = aws_secretsmanager_secret.app.arn
  description = "Populate real values here (aws secretsmanager put-secret-value) before the app can start successfully — the Terraform-managed version is placeholders only."
}

output "sns_alerts_topic_arn" {
  value       = aws_sns_topic.alerts.arn
  description = "Subscribe an operator email or Slack webhook to this topic — it has no subscribers by default."
}

output "aurora_endpoint" {
  value     = aws_rds_cluster.aurora.endpoint
  sensitive = false
}

output "redis_endpoint" {
  value = aws_elasticache_replication_group.redis.primary_endpoint_address
}

output "qdrant_efs_file_system_id" {
  value       = aws_efs_file_system.qdrant.id
  description = "Persistent storage backing the Qdrant sidecar — survives task redeploys/restarts, unlike Fargate's default ephemeral storage."
}
