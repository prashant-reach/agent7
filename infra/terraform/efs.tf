# Persistent storage for the Qdrant sidecar (agent7/stores/qdrant_store.py's
# backend) — Fargate's default ephemeral storage is wiped on every task
# replacement/redeploy, which would lose all vector data. Confirmed via
# `aws efs describe-file-systems` (2026-07-07): zero EFS filesystems existed
# in this account before this — a clean slate, nothing to reuse or conflict
# with.

resource "aws_efs_file_system" "qdrant" {
  creation_token   = "${local.name}-qdrant"
  encrypted        = true
  performance_mode = "generalPurpose" # correct for a vector DB's small-file random I/O; maxIO is legacy guidance, not appropriate here
  throughput_mode  = "elastic"        # scales automatically with actual load — no manual capacity planning, avoids bursting mode's credit-balance risk under sustained indexing

  tags = { Name = "${local.name}-qdrant" }
}

resource "aws_efs_mount_target" "qdrant" {
  file_system_id  = aws_efs_file_system.qdrant.id
  subnet_id       = var.subnet_id
  security_groups = [aws_security_group.efs.id]
}

# uid/gid 1000 confirmed directly (`docker run --rm --entrypoint id
# qdrant/qdrant:v1.18.2-unprivileged` -> uid=1000(qdrant) gid=1000(qdrant)) —
# not guessed. Using the -unprivileged image + matching non-root access
# point avoids ever needing elasticfilesystem:ClientRootAccess.
resource "aws_efs_access_point" "qdrant" {
  file_system_id = aws_efs_file_system.qdrant.id

  posix_user {
    uid = 1000
    gid = 1000
  }

  root_directory {
    path = "/qdrant-data"
    creation_info {
      owner_uid   = 1000
      owner_gid   = 1000
      permissions = "0755"
    }
  }

  tags = { Name = "${local.name}-qdrant" }
}
