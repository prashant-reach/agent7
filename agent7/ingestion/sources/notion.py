"""Notion source — fetches pages and databases from Notion for ingestion."""

from __future__ import annotations

import logging

from notion_client import AsyncClient

logger = logging.getLogger(__name__)


class NotionSource:
    """Fetches pages and database entries from Notion.

    Uses the Notion API to list pages, read their content as blocks,
    and convert rich text blocks to plain text for embedding.
    """

    def __init__(self, api_key: str):
        self.client = AsyncClient(auth=api_key)

    async def search_pages(
        self, query: str = "", max_results: int = 50
    ) -> list[dict]:
        """Search Notion for pages matching a query."""
        params = {"page_size": min(max_results, 100)}
        if query:
            params["query"] = query

        response = await self.client.search(**params)

        pages = []
        for result in response.get("results", []):
            if result["object"] == "page":
                title = self._extract_title(result)
                pages.append({
                    "id": result["id"],
                    "title": title,
                    "last_edited": result.get("last_edited_time", ""),
                    "url": result.get("url", ""),
                })

        return pages

    async def fetch_page(self, page_id: str) -> dict | None:
        """Fetch a Notion page and convert its blocks to plain text."""
        try:
            # Get page metadata
            page = await self.client.pages.retrieve(page_id=page_id)
            title = self._extract_title(page)

            # Get all blocks (content)
            blocks = await self._get_all_blocks(page_id)
            text = self._blocks_to_text(blocks)

            if not text.strip():
                return None

            return {
                "text": text,
                "source": "notion",
                "source_id": f"notion_{page_id}",
                "title": title,
                "metadata": {
                    "notion_page_id": page_id,
                    "last_edited": page.get("last_edited_time", ""),
                    "url": page.get("url", ""),
                },
            }

        except Exception:
            logger.exception("Failed to fetch Notion page %s", page_id)
            return None

    async def _get_all_blocks(self, block_id: str) -> list[dict]:
        """Recursively fetch all child blocks."""
        blocks = []
        has_more = True
        cursor = None

        while has_more:
            params = {"block_id": block_id}
            if cursor:
                params["start_cursor"] = cursor

            response = await self.client.blocks.children.list(**params)
            blocks.extend(response.get("results", []))
            has_more = response.get("has_more", False)
            cursor = response.get("next_cursor")

        # Recursively fetch children
        for block in blocks:
            if block.get("has_children"):
                children = await self._get_all_blocks(block["id"])
                block["children"] = children

        return blocks

    def _blocks_to_text(self, blocks: list[dict]) -> str:
        """Convert Notion blocks to plain text."""
        lines = []

        for block in blocks:
            block_type = block.get("type", "")
            block_data = block.get(block_type, {})

            # Extract rich text from the block
            rich_texts = block_data.get("rich_text", [])
            text = "".join(rt.get("plain_text", "") for rt in rich_texts)

            if block_type.startswith("heading"):
                level = block_type[-1]  # heading_1 → "1"
                lines.append(f"\n{'#' * int(level)} {text}\n")
            elif block_type == "bulleted_list_item":
                lines.append(f"- {text}")
            elif block_type == "numbered_list_item":
                lines.append(f"1. {text}")
            elif block_type == "to_do":
                checked = block_data.get("checked", False)
                marker = "[x]" if checked else "[ ]"
                lines.append(f"- {marker} {text}")
            elif block_type == "code":
                lang = block_data.get("language", "")
                lines.append(f"\n```{lang}\n{text}\n```\n")
            elif block_type == "divider":
                lines.append("\n---\n")
            elif text:
                lines.append(text)

            # Process children
            children = block.get("children", [])
            if children:
                child_text = self._blocks_to_text(children)
                lines.append(child_text)

        return "\n".join(lines)

    @staticmethod
    def _extract_title(page: dict) -> str:
        """Extract the title from a Notion page object."""
        props = page.get("properties", {})
        for prop in props.values():
            if prop.get("type") == "title":
                title_parts = prop.get("title", [])
                return "".join(t.get("plain_text", "") for t in title_parts)
        return "Untitled"
