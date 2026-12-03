"""Confluence source — fetches wiki pages for ingestion."""

from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)


class ConfluenceSource:
    """Fetches pages from Atlassian Confluence using the REST API.

    Supports both Cloud and Data Center instances.
    Extracts page content as plain text (stripping HTML/wiki markup).
    """

    def __init__(self, base_url: str, username: str, api_token: str):
        """
        Args:
            base_url: Confluence base URL (e.g., https://yourorg.atlassian.net/wiki)
            username: Email address for Confluence Cloud
            api_token: API token (Cloud) or personal access token (Data Center)
        """
        self.base_url = base_url.rstrip("/")
        self.auth = (username, api_token)

    async def search_pages(
        self, query: str = "", space_key: str | None = None, max_results: int = 50
    ) -> list[dict]:
        """Search Confluence for pages matching a query."""
        cql_parts = ["type = page"]
        if query:
            cql_parts.append(f'text ~ "{query}"')
        if space_key:
            cql_parts.append(f'space = "{space_key}"')

        cql = " AND ".join(cql_parts)

        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{self.base_url}/rest/api/content/search",
                params={"cql": cql, "limit": max_results},
                auth=self.auth,
            )
            response.raise_for_status()
            data = response.json()

        return [
            {
                "id": page["id"],
                "title": page["title"],
                "space": page.get("space", {}).get("key", ""),
                "url": f"{self.base_url}{page.get('_links', {}).get('webui', '')}",
            }
            for page in data.get("results", [])
        ]

    async def fetch_page(self, page_id: str) -> dict | None:
        """Fetch a single Confluence page and convert to plain text."""
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{self.base_url}/rest/api/content/{page_id}",
                    params={"expand": "body.storage,space,version"},
                    auth=self.auth,
                )
                response.raise_for_status()
                page = response.json()

            title = page.get("title", "Untitled")
            html_body = page.get("body", {}).get("storage", {}).get("value", "")
            space_key = page.get("space", {}).get("key", "")

            # Strip HTML tags to get plain text
            text = self._html_to_text(html_body)

            if not text.strip():
                return None

            return {
                "text": text,
                "source": "confluence",
                "source_id": f"confluence_{page_id}",
                "title": title,
                "metadata": {
                    "confluence_page_id": page_id,
                    "space_key": space_key,
                    "version": page.get("version", {}).get("number", 1),
                    "url": f"{self.base_url}/pages/{page_id}",
                },
            }

        except Exception:
            logger.exception("Failed to fetch Confluence page %s", page_id)
            return None

    async def fetch_space(
        self, space_key: str, max_pages: int = 100
    ) -> list[dict]:
        """Fetch all pages from a Confluence space."""
        pages = await self.search_pages(space_key=space_key, max_results=max_pages)
        documents = []

        for page_meta in pages:
            doc = await self.fetch_page(page_meta["id"])
            if doc:
                documents.append(doc)

        logger.info(
            "Fetched %d pages from Confluence space %s", len(documents), space_key
        )
        return documents

    @staticmethod
    def _html_to_text(html: str) -> str:
        """Simple HTML → text conversion (strips tags, decodes entities)."""
        import re
        from html import unescape

        # Remove script and style blocks
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.DOTALL)

        # Convert block-level tags to newlines
        text = re.sub(r"<(p|div|br|h[1-6]|li|tr)[^>]*>", "\n", text)

        # Remove all remaining tags
        text = re.sub(r"<[^>]+>", "", text)

        # Decode HTML entities
        text = unescape(text)

        # Clean up whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
