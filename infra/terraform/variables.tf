variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "environment" {
  type    = string
  default = "prod"
  validation {
    # ElastiCache replication_group_id caps at 40 chars and is the tightest
    # margin in this stack: "agent7-" + environment + "-redis" is 13 chars
    # of fixed overhead, leaving 27 for this value. Catching this at plan
    # time beats another apply-time AWS API surprise (same failure class
    # as the security-group description charset issue).
    condition     = length(var.environment) <= 27
    error_message = "environment must be <= 27 characters — ElastiCache's replication_group_id (\"agent7-<environment>-redis\") caps at 40 chars total."
  }
}

# Networking: this stack deploys into a VPC and public subnet you already
# have (it creates no networking of its own). Both are required.
variable "vpc_id" {
  type        = string
  description = "ID of the existing VPC to deploy into (vpc-...)."
}

variable "subnet_id" {
  type        = string
  description = "ID of a public subnet in that VPC (subnet-...)."
}

variable "operator_cidr" {
  type        = string
  description = "Your IP in CIDR form, for any operator-facing access (e.g. bastion/SSM in future). Not currently used for inbound rules — agent7 needs zero inbound ports — kept for forward compatibility."
  default     = null
}

variable "image_tag" {
  type        = string
  description = "Exact Docker image tag to deploy. Never default to \"latest\" — pin explicitly at apply time."
}

variable "task_cpu" {
  type = number
  # 2 vCPU — bumped from 512 (0.5 vCPU) now that the task holds three
  # containers (agent7, google-workspace-mcp, qdrant) plus Fargate's hidden
  # EFS-mount supervisor container, not just agent7 alone. Untested under
  # real load — load-test the full 3-container task (particularly Qdrant's
  # memory footprint under real embedding volume) before production cutover,
  # not just after Qdrant starts running.
  default = 2048
}

variable "task_memory" {
  type    = number
  default = 4096 # 4 GB — see task_cpu's comment; must stay a valid Fargate CPU/memory pairing.
}

variable "desired_count" {
  type    = number
  default = 1
}

variable "log_retention_days" {
  type    = number
  default = 30
}

variable "aurora_min_acu" {
  type = number
  # Real incident (2026-07-03): a single request's burst of trace/execution
  # writes (one Postgres insert per phase + per tool call) triggered a
  # 0.5->1.0 ACU scale-up mid-request, adding ~27s of latency to that
  # request's reply. Floor raised to 1 so a normal single-request write
  # burst doesn't force a scaling event at all — confirmed via
  # ServerlessDatabaseCapacity CloudWatch metrics correlating exactly with
  # the observed latency gap.
  default = 1
}

variable "aurora_max_acu" {
  type    = number
  default = 2
}

variable "db_username" {
  type    = string
  default = "agent7"
}

variable "redis_node_type" {
  type    = string
  default = "cache.t4g.micro"
}

variable "ecr_repo" {
  type    = string
  default = "agent7"
}

variable "qdrant_image_tag" {
  type        = string
  default     = "v1.18.2-unprivileged"
  description = "Public qdrant/qdrant image from Docker Hub, no ECR mirror needed. The -unprivileged variant runs as uid=1000/gid=1000 (confirmed via `docker run --entrypoint id`), not root — matches the EFS access point's posix_user below. Pin explicitly; don't track \"latest\"."
}

variable "s3_archive_bucket" {
  type        = string
  description = "S3 bucket for mem0 archive storage — must be globally unique; override at apply time if the default is taken."
  default     = "agent7-memory-archive"
}
