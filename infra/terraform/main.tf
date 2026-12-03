# agent7 infra — AWS ap-south-1 (Mumbai).
#
# Deliberately simple: ONE ECS Fargate service (agent7 is a single process,
# not a multi-service topology like sibling projects in this account),
# reusing the account's EXISTING default VPC/public subnets rather than
# provisioning a new VPC + NAT gateway. No public inbound access is needed —
# Slack Socket Mode and IMAP-style connections are outbound-only from the
# task, so the only ingress this stack opens is none at all; the task gets
# a public IP for outbound egress but is locked down via security group.
#
# This is a separate, self-contained stack from any other project in this
# account — own state, own lifecycle. Not injected into another project's
# Terraform.

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.40"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
  # Recommended before first real apply: an S3 backend with state locking.
  #   terraform init -backend-config=backend.hcl
  # backend "s3" {}
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      Project = "agent7"
      Env     = var.environment
      Managed = "terraform"
    }
  }
}

locals {
  name = "agent7-${var.environment}"
}

# Reuse the account's existing default VPC and the same public subnet
# your other workloads already use, rather than provisioning new networking.
data "aws_vpc" "existing" {
  id = var.vpc_id
}

data "aws_subnet" "existing" {
  id = var.subnet_id
}

# RDS/ElastiCache subnet groups require subnets spanning at least 2 AZs, even
# for a single-AZ deployment — this is an AWS platform requirement, not a
# choice. The ECS task itself still only runs in var.subnet_id (single AZ,
# matching the existing subnet).
#
# IMPORTANT: a naive "first 2 subnets, sorted by ID" approach does NOT
# guarantee the task's own AZ is one of the two chosen — subnet IDs are
# opaque hex strings with no relationship to AZ, so a plain sort() could
# silently pick two subnets that exclude the AZ the ECS task actually runs
# in, forcing every DB/Redis call cross-AZ (added latency + data-transfer
# cost) with no plan-time warning. Instead: explicitly include the task's
# own subnet, plus exactly one more subnet confirmed to be in a different
# AZ, so the DB subnet group's AZ coverage always includes where the task
# actually lives.
data "aws_subnets" "existing" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.existing.id]
  }
}

data "aws_subnet" "all" {
  for_each = toset(data.aws_subnets.existing.ids)
  id       = each.value
}

locals {
  # Deterministic: `for` over a map iterates in sorted-key order, so this
  # resolves to the same subnet across repeated applies as long as the
  # VPC's subnets don't change.
  other_az_subnet_id = [
    for id, subnet in data.aws_subnet.all : id
    if subnet.availability_zone != data.aws_subnet.existing.availability_zone
  ][0]

  db_subnet_ids = [var.subnet_id, local.other_az_subnet_id]
}
