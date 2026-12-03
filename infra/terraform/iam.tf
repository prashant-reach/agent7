# Execution role: ECS agent's own identity (pull image, write logs, read the
# two secrets). Task role: the app's own AWS identity — only what agent7's
# code actually calls directly (S3 for archive_store.py's put_object/
# get_object/head_bucket — confirmed by reading the source, not guessed).

data "aws_iam_policy_document" "ecs_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "execution" {
  name               = "${local.name}-exec"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
}

resource "aws_iam_role_policy_attachment" "execution_managed" {
  role       = aws_iam_role.execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_iam_role_policy" "execution_secrets" {
  name = "${local.name}-exec-secrets"
  role = aws_iam_role.execution.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = ["secretsmanager:GetSecretValue"]
      Resource = [
        aws_secretsmanager_secret.infra.arn,
        aws_secretsmanager_secret.app.arn,
      ]
    }]
  })
}

resource "aws_iam_role" "task" {
  name               = "${local.name}-task"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
}

# Scoped to exactly the S3 operations agent7/stores/archive_store.py calls
# (head_bucket, put_object, get_object) and exactly the one archive bucket —
# not a wildcard across all S3.
resource "aws_iam_role_policy" "task_s3_archive" {
  name = "${local.name}-task-s3-archive"
  role = aws_iam_role.task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:ListBucket", "s3:GetBucketLocation"]
        Resource = ["arn:aws:s3:::${var.s3_archive_bucket}"]
      },
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject"]
        Resource = ["arn:aws:s3:::${var.s3_archive_bucket}/*"]
      },
    ]
  })
}

# EFS client permissions for the Qdrant sidecar's persistent volume. Scoped
# to this one filesystem + access point — ClientRootAccess deliberately
# omitted: the qdrant container runs as uid 1000 (confirmed, not root), and
# the access point's posix_user matches, so root access is never needed.
resource "aws_iam_role_policy" "task_efs" {
  name = "${local.name}-task-efs"
  role = aws_iam_role.task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["elasticfilesystem:ClientMount", "elasticfilesystem:ClientWrite"]
      Resource = [aws_efs_file_system.qdrant.arn]
      Condition = {
        StringEquals = { "elasticfilesystem:AccessPointArn" = aws_efs_access_point.qdrant.arn }
      }
    }]
  })
}
