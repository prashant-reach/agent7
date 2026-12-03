# Security groups only — no new VPC/subnets/NAT. agent7 needs zero public
# inbound ports: Slack Socket Mode is an outbound WebSocket, IMAP-style
# connections (if ever added) are outbound polling, and nothing external
# needs to reach /health directly for this deployment.
#
# Note on db/redis SGs below: they deliberately declare NO egress block.
# Terraform treats an absent egress block as authoritative (it revokes
# AWS's default allow-all-outbound rule), so these are fully egress-blocked
# by design, not by omission — that's fine functionally, since security
# groups are stateful and response traffic to the ECS task's inbound
# connections is auto-permitted regardless of egress rules. Don't "fix"
# this by adding an open egress rule; there's nothing these need to
# initiate outbound.

resource "aws_security_group" "ecs" {
  name        = "${local.name}-ecs-sg"
  description = "agent7 ECS task - outbound only, no public inbound ports"
  vpc_id      = data.aws_vpc.existing.id

  egress {
    description = "All outbound (Anthropic/Slack/Composio/mem0/AWS APIs)"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Name = "${local.name}-ecs-sg" }
}

resource "aws_security_group" "db" {
  name        = "${local.name}-db-sg"
  description = "agent7 Aurora Postgres - only reachable from the agent7 ECS task"
  vpc_id      = data.aws_vpc.existing.id

  ingress {
    description     = "Postgres from agent7 ECS task"
    from_port       = 5432
    to_port         = 5432
    protocol        = "tcp"
    security_groups = [aws_security_group.ecs.id]
  }

  tags = { Name = "${local.name}-db-sg" }
}

resource "aws_security_group" "redis" {
  name        = "${local.name}-redis-sg"
  description = "agent7 ElastiCache Redis - only reachable from the agent7 ECS task"
  vpc_id      = data.aws_vpc.existing.id

  ingress {
    description     = "Redis from agent7 ECS task"
    from_port       = 6379
    to_port         = 6379
    protocol        = "tcp"
    security_groups = [aws_security_group.ecs.id]
  }

  tags = { Name = "${local.name}-redis-sg" }
}

resource "aws_security_group" "efs" {
  name        = "${local.name}-efs-sg"
  description = "agent7 EFS mount target (Qdrant storage) - NFS only from the agent7 ECS task"
  vpc_id      = data.aws_vpc.existing.id

  ingress {
    description     = "NFS from agent7 ECS task"
    from_port       = 2049
    to_port         = 2049
    protocol        = "tcp"
    security_groups = [aws_security_group.ecs.id]
  }

  tags = { Name = "${local.name}-efs-sg" }
}
