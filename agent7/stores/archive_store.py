"""S3 archive store — cold storage for garbage-collected memories."""

from __future__ import annotations

import json
import logging

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)


class ArchiveStore:
    """Archives decayed memories to S3 before deletion. Never truly lose data."""

    def __init__(self, bucket: str, region: str = "us-east-1"):
        self.bucket = bucket
        self.s3 = boto3.client("s3", region_name=region)
        self._available = False

    async def validate(self) -> bool:
        """Check that the S3 bucket exists and is accessible.

        Called at startup — logs a warning if the bucket doesn't exist
        so the decay sweep job fails gracefully instead of crashing.
        """
        try:
            self.s3.head_bucket(Bucket=self.bucket)
            self._available = True
            logger.info("S3 archive bucket '%s' is accessible", self.bucket)
            return True
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "")
            if error_code == "404":
                logger.warning(
                    "S3 archive bucket '%s' does not exist. "
                    "Decay sweep will skip archiving. Create it with: "
                    "aws s3 mb s3://%s",
                    self.bucket, self.bucket,
                )
            elif error_code == "403":
                logger.warning(
                    "S3 archive bucket '%s' exists but access denied. "
                    "Check AWS credentials and bucket policy.",
                    self.bucket,
                )
            else:
                logger.warning("S3 archive bucket check failed: %s", e)
            return False
        except Exception:
            logger.warning(
                "Could not validate S3 archive bucket '%s' (AWS credentials may not be configured). "
                "Decay sweep will skip archiving.",
                self.bucket,
                exc_info=True,
            )
            return False

    @property
    def is_available(self) -> bool:
        return self._available

    async def archive(self, memory_type: str, memory_id: str, data: dict) -> None:
        """Archive a memory to S3 as JSON. Skips silently if bucket unavailable."""
        if not self._available:
            return

        key = f"archived/{memory_type}/{memory_id}.json"
        self.s3.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=json.dumps(data, default=str),
            ContentType="application/json",
        )

    async def retrieve(self, memory_type: str, memory_id: str) -> dict | None:
        """Retrieve an archived memory (for rare recovery cases)."""
        key = f"archived/{memory_type}/{memory_id}.json"
        try:
            response = self.s3.get_object(Bucket=self.bucket, Key=key)
            return json.loads(response["Body"].read())
        except self.s3.exceptions.NoSuchKey:
            return None
