# ECS Fargate: one cluster, one task definition, one service — agent7 is a
# single process, unlike a multi-service topology.

resource "aws_ecs_cluster" "main" {
  name = local.name
  setting {
    name  = "containerInsights"
    value = "enabled"
  }
}

resource "aws_cloudwatch_log_group" "app" {
  name              = "/agent7/${var.environment}"
  retention_in_days = var.log_retention_days
}

locals {
  # Plain (non-secret) config — everything else has a sane code-level
  # default in agent7/config.py and doesn't need overriding here.
  qdrant_port = 6333
  common_env = {
    PORT                     = "8080"
    AGENT7_AWS_REGION        = var.region
    AGENT7_S3_ARCHIVE_BUCKET = var.s3_archive_bucket
    AGENT7_QDRANT_URL        = "http://localhost:${local.qdrant_port}"
  }

  # Every secret key this task needs, pulled from the two Secrets Manager
  # blobs by individual JSON key (least exposure — the container only sees
  # the specific keys listed, not each whole secret blob as one value).
  task_secrets = concat(
    [for k in local.infra_secret_keys : {
      name = k, valueFrom = "${aws_secretsmanager_secret.infra.arn}:${k}::"
    }],
    [for k in keys(local.app_secret_placeholders) : {
      name = k, valueFrom = "${aws_secretsmanager_secret.app.arn}:${k}::"
    }],
  )
}

resource "aws_ecs_task_definition" "app" {
  family                   = local.name
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.task_cpu
  memory                   = var.task_memory
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.task.arn

  # Fargate defaults to X86_64 if unset. Images built on Apple Silicon
  # (arm64) fail to pull with "Manifest does not contain descriptor
  # matching platform 'linux/amd64'" unless either this is set to match, or
  # the image is cross-built with --platform linux/amd64. ARM64 Fargate is
  # also cheaper than x86
  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "ARM64"
  }

  # Persistent storage for the Qdrant sidecar — see efs.tf. Requires Fargate
  # platform version 1.4.0+ (confirmed via `aws ecs describe-services`: the
  # currently running service is already on 1.4.0).
  volume {
    name = "qdrant-storage"
    efs_volume_configuration {
      file_system_id     = aws_efs_file_system.qdrant.id
      transit_encryption = "ENABLED"
      authorization_config {
        access_point_id = aws_efs_access_point.qdrant.id
        iam             = "ENABLED"
      }
    }
  }

  container_definitions = jsonencode([{
    name         = "agent7"
    image        = "${aws_ecr_repository.app.repository_url}:${var.image_tag}"
    essential    = true
    portMappings = [{ containerPort = 8080, protocol = "tcp" }]
    environment  = [for k, v in local.common_env : { name = k, value = v }]
    secrets      = local.task_secrets
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.app.name
        "awslogs-region"        = var.region
        "awslogs-stream-prefix" = "agent7"
      }
    }
    healthCheck = {
      command     = ["CMD-SHELL", "curl -f http://localhost:8080/health || exit 1"]
      interval    = 30
      timeout     = 10
      retries     = 3
      startPeriod = 60
    }
    }, {
    # Qdrant — vector search backing agent7/stores/qdrant_store.py, replacing
    # mem0 (prioritized by the 2026-07-06 mem0 quota-exhaustion incident).
    # Same task as agent7/google-workspace-mcp (shared network namespace,
    # reachable at localhost:${qdrant_port}). Not essential: if it fails to
    # start, agent7 should still come up in a degraded (no-memory) state
    # rather than the whole task failing — matches how every other
    # retrieval-phase failure in handler.py already degrades gracefully.
    # -unprivileged image tag confirmed to run as uid=1000/gid=1000 (not
    # root) via `docker run --entrypoint id`, matching the EFS access
    # point's posix_user in efs.tf.
    name         = "qdrant"
    image        = "qdrant/qdrant:${var.qdrant_image_tag}"
    essential    = false
    portMappings = [{ containerPort = local.qdrant_port, protocol = "tcp" }]
    mountPoints = [{
      sourceVolume  = "qdrant-storage"
      containerPath = "/qdrant/storage"
    }]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.app.name
        "awslogs-region"        = var.region
        "awslogs-stream-prefix" = "qdrant"
      }
    }
  }])
}

resource "aws_ecs_service" "app" {
  name            = "agent7"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.app.arn
  desired_count   = var.desired_count
  launch_type     = "FARGATE"

  network_configuration {
    subnets          = [var.subnet_id]
    security_groups  = [aws_security_group.ecs.id]
    assign_public_ip = true # no NAT gateway in this stack — task needs a public IP for outbound egress
  }

  # No load_balancer block — nothing external needs to reach this service
  # directly; Slack/email are outbound-initiated connections from the task.

  # 100/200 with desired_count=1 is AWS's documented zero-downtime pattern
  # for a single-task service: 200% rounds down to 2, letting ECS start the
  # replacement task alongside the old one; 100% rounds up to 1, so the old
  # task isn't stopped until the new one passes its health check. The
  # previous min=0 removed that guarantee for no benefit over this — it
  # permitted the scheduler to stop the running task before its replacement
  # was healthy, i.e. a real outage window on every deploy.
  deployment_minimum_healthy_percent = 100
  deployment_maximum_percent         = 200
}
