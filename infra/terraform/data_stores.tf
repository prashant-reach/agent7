# Dedicated Aurora PostgreSQL Serverless v2 + dedicated ElastiCache Redis for
# agent7 — not shared with any other project's data plane in this account.
# Both scale to near-zero when idle.

# ---- Aurora PostgreSQL ----

resource "aws_db_subnet_group" "aurora" {
  name       = "${local.name}-aurora"
  subnet_ids = local.db_subnet_ids
}

resource "random_password" "db" {
  length  = 32
  special = false # avoid URL-encoding pain in the DSN
}

resource "aws_rds_cluster" "aurora" {
  cluster_identifier        = "${local.name}-pg"
  engine                    = "aurora-postgresql"
  engine_mode               = "provisioned"
  engine_version            = "16.4"
  database_name             = "agent7"
  master_username           = var.db_username
  master_password           = random_password.db.result
  db_subnet_group_name      = aws_db_subnet_group.aurora.name
  vpc_security_group_ids    = [aws_security_group.db.id]
  storage_encrypted         = true
  backup_retention_period   = 7
  deletion_protection       = true
  skip_final_snapshot       = false
  final_snapshot_identifier = "${local.name}-pg-final"

  serverlessv2_scaling_configuration {
    min_capacity = var.aurora_min_acu
    max_capacity = var.aurora_max_acu
  }
}

resource "aws_rds_cluster_instance" "aurora" {
  identifier         = "${local.name}-pg-1"
  cluster_identifier = aws_rds_cluster.aurora.id
  instance_class     = "db.serverless"
  engine             = aws_rds_cluster.aurora.engine
  engine_version     = aws_rds_cluster.aurora.engine_version
  # Single AZ subnet the ECS task also runs in.
  availability_zone = data.aws_subnet.existing.availability_zone
}

locals {
  # asyncpg driver scheme — matches Agent7Config._normalize_database_url's
  # expected format (agent7/config.py).
  database_url = "postgresql+asyncpg://${var.db_username}:${random_password.db.result}@${aws_rds_cluster.aurora.endpoint}:5432/agent7"
}

# ---- ElastiCache Redis ----

resource "aws_elasticache_subnet_group" "redis" {
  name       = "${local.name}-redis"
  subnet_ids = local.db_subnet_ids
}

resource "aws_elasticache_replication_group" "redis" {
  replication_group_id       = "${local.name}-redis"
  description                = "agent7 sessions/cache/locks"
  node_type                  = var.redis_node_type
  num_cache_clusters         = 1 # single node — one lightweight process, no HA need yet
  automatic_failover_enabled = false
  multi_az_enabled           = false
  engine                     = "redis"
  engine_version             = "7.1"
  port                       = 6379
  parameter_group_name       = "default.redis7"
  subnet_group_name          = aws_elasticache_subnet_group.redis.name
  security_group_ids         = [aws_security_group.redis.id]
  at_rest_encryption_enabled = true
  transit_encryption_enabled = false # matches agent7's current redis:// (non-TLS) client usage
}

locals {
  redis_url = "redis://${aws_elasticache_replication_group.redis.primary_endpoint_address}:6379/0"
}

# ---- S3 archive bucket (mem0 dead-memory archival, per archive_store.py) ----

resource "aws_s3_bucket" "archive" {
  bucket = var.s3_archive_bucket
  lifecycle {
    prevent_destroy = true
  }
}

resource "aws_s3_bucket_versioning" "archive" {
  bucket = aws_s3_bucket.archive.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "archive" {
  bucket = aws_s3_bucket.archive.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "archive" {
  bucket                  = aws_s3_bucket.archive.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# ---- ECR ----

resource "aws_ecr_repository" "app" {
  name                 = var.ecr_repo
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration {
    scan_on_push = true
  }
  lifecycle {
    prevent_destroy = true
  }
}
