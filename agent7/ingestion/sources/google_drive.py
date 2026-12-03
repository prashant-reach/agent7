"""Google Drive source — fetches documents from Google Drive for ingestion."""

from __future__ import annotations

import logging

from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# Supported MIME types and their export formats
EXPORT_TYPES = {
    "application/vnd.google-apps.document": "text/plain",
    "application/vnd.google-apps.spreadsheet": "text/csv",
    "application/vnd.google-apps.presentation": "text/plain",
}


class GoogleDriveSource:
    """Fetches documents from Google Drive using a service account.

    Supports Google Docs, Sheets, Slides, and plain text files.
    Binary files (PDF, images) are skipped unless OCR is configured.
    """

    def __init__(self, service_account_info: dict):
        creds = Credentials.from_service_account_info(
            service_account_info, scopes=SCOPES
        )
        self.service = build("drive", "v3", credentials=creds)

    async def list_files(
        self,
        folder_id: str | None = None,
        query: str | None = None,
        max_results: int = 100,
    ) -> list[dict]:
        """List files from Drive, optionally filtered by folder or query."""
        q_parts = ["trashed = false"]
        if folder_id:
            q_parts.append(f"'{folder_id}' in parents")
        if query:
            q_parts.append(f"fullText contains '{query}'")

        results = (
            self.service.files()
            .list(
                q=" and ".join(q_parts),
                pageSize=max_results,
                fields="files(id, name, mimeType, modifiedTime, size, parents)",
                orderBy="modifiedTime desc",
            )
            .execute()
        )

        return results.get("files", [])

    async def fetch_document(self, file_id: str) -> dict | None:
        """Fetch a single document's text content.

        Returns dict with: text, source, source_id, title, metadata.
        """
        try:
            # Get file metadata
            meta = (
                self.service.files()
                .get(fileId=file_id, fields="id,name,mimeType,modifiedTime")
                .execute()
            )

            mime_type = meta.get("mimeType", "")
            title = meta.get("name", "Untitled")

            # Google Workspace documents — export as plain text
            if mime_type in EXPORT_TYPES:
                content = (
                    self.service.files()
                    .export(fileId=file_id, mimeType=EXPORT_TYPES[mime_type])
                    .execute()
                )
                text = content.decode("utf-8") if isinstance(content, bytes) else content

            # Plain text files — download directly
            elif mime_type.startswith("text/"):
                content = (
                    self.service.files()
                    .get_media(fileId=file_id)
                    .execute()
                )
                text = content.decode("utf-8") if isinstance(content, bytes) else content

            else:
                logger.debug("Skipping unsupported MIME type: %s (%s)", mime_type, title)
                return None

            return {
                "text": text,
                "source": "google_drive",
                "source_id": f"gdrive_{file_id}",
                "title": title,
                "metadata": {
                    "mime_type": mime_type,
                    "modified_time": meta.get("modifiedTime", ""),
                    "drive_file_id": file_id,
                },
            }

        except Exception:
            logger.exception("Failed to fetch Drive document %s", file_id)
            return None

    async def fetch_folder(
        self, folder_id: str, max_files: int = 50
    ) -> list[dict]:
        """Fetch all documents from a Drive folder."""
        files = await self.list_files(folder_id=folder_id, max_results=max_files)
        documents = []

        for f in files:
            doc = await self.fetch_document(f["id"])
            if doc:
                documents.append(doc)

        logger.info(
            "Fetched %d documents from Drive folder %s", len(documents), folder_id
        )
        return documents
