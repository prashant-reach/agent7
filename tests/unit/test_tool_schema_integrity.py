"""Structural integrity checks across all native tools agent7 can call
(native Google Workspace tools + web search + internal tools).

Not a live-API test suite — this validates the parts that are checkable
offline and that a typo could silently break: well-formed schemas, method
names that actually exist on the client, no name collisions across tool
sources (which would break ToolRegistry routing), and every internal tool's
handler is actually an awaitable. Approval-policy coverage is locked down in
test_approval_policy_coverage.py — not duplicated here.
"""

from __future__ import annotations

import inspect
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent7.tools.google_workspace import (
    GOOGLE_WORKSPACE_TOOL_NAMES,
    GOOGLE_WORKSPACE_TOOLS,
    GoogleWorkspaceClient,
)
from agent7.tools.mcp_servers.internal_tools import INTERNAL_TOOL_SCHEMAS
from agent7.tools.registry import ToolRegistry
from agent7.tools.web_search import WEB_SEARCH_TOOL_NAME


class TestNativeGoogleToolsIntegrity:
    def test_no_duplicate_tool_names(self):
        names = GOOGLE_WORKSPACE_TOOL_NAMES
        assert len(names) == len(set(names)), "Duplicate native Google tool names"

    def test_all_names_are_lower_snake_case(self):
        for name in GOOGLE_WORKSPACE_TOOL_NAMES:
            assert isinstance(name, str) and name.strip(), f"Invalid name: {name!r}"
            assert name == name.lower(), f"{name!r} is not lower-case"
            assert " " not in name, f"{name!r} contains a space"

    def test_every_spec_maps_to_a_real_client_method(self):
        for spec in GOOGLE_WORKSPACE_TOOLS:
            assert hasattr(GoogleWorkspaceClient, spec.method), (
                f"{spec.name}: GoogleWorkspaceClient has no method {spec.method!r}"
            )

    def test_every_input_schema_is_a_valid_json_schema_object(self):
        for spec in GOOGLE_WORKSPACE_TOOLS:
            schema = spec.input_schema
            assert isinstance(schema, dict), f"{spec.name}: input_schema is not a dict"
            assert schema.get("type") == "object", f"{spec.name}: type must be 'object'"
            assert "properties" in schema, f"{spec.name}: missing 'properties'"


class TestInternalToolSchemasIntegrity:
    def test_every_tool_has_required_keys(self):
        required_keys = {"name", "description", "input_schema", "handler"}
        for tool in INTERNAL_TOOL_SCHEMAS:
            missing = required_keys - tool.keys()
            assert not missing, f"{tool.get('name', '?')} missing keys: {missing}"

    def test_every_tool_name_is_non_empty_and_unique(self):
        names = [t["name"] for t in INTERNAL_TOOL_SCHEMAS]
        assert all(isinstance(n, str) and n.strip() for n in names)
        assert len(names) == len(set(names)), "Duplicate internal tool names"

    def test_every_tool_name_follows_internal_naming_convention(self):
        for tool in INTERNAL_TOOL_SCHEMAS:
            name = tool["name"]
            assert name == name.lower(), f"{name!r} is not lower-case"

    def test_every_input_schema_is_a_valid_json_schema_object(self):
        for tool in INTERNAL_TOOL_SCHEMAS:
            schema = tool["input_schema"]
            assert isinstance(schema, dict), f"{tool['name']}: input_schema is not a dict"
            assert schema.get("type") == "object", f"{tool['name']}: type must be 'object'"
            assert "properties" in schema, f"{tool['name']}: missing 'properties'"

    def test_every_handler_is_a_coroutine_function(self):
        for tool in INTERNAL_TOOL_SCHEMAS:
            assert inspect.iscoroutinefunction(tool["handler"]), (
                f"{tool['name']}: handler must be async — ToolRegistry.execute() awaits it"
            )


class TestNoCrossSourceNameCollisions:
    def test_no_name_collisions_across_tool_sources(self):
        """A collision would mean one tool silently shadows another in the
        registry's single custom-tool namespace."""
        google = set(GOOGLE_WORKSPACE_TOOL_NAMES)
        internal = {t["name"] for t in INTERNAL_TOOL_SCHEMAS}
        web = {WEB_SEARCH_TOOL_NAME}
        assert not (google & internal), f"google/internal collision: {google & internal}"
        assert not (google & web), f"google/web collision: {google & web}"
        assert not (internal & web), f"internal/web collision: {internal & web}"


class TestToolRegistryRouting:
    @pytest.mark.asyncio
    async def test_every_registered_tool_routes_to_custom_provider(self):
        registry = ToolRegistry(
            google_client=MagicMock(),
            web_search_client=MagicMock(),
            postgres=AsyncMock(),
        )
        await registry.initialize()

        expected = (
            set(GOOGLE_WORKSPACE_TOOL_NAMES)
            | {WEB_SEARCH_TOOL_NAME}
            | {t["name"] for t in INTERNAL_TOOL_SCHEMAS}
        )
        registered = set(registry.list_available_tools())
        assert expected <= registered, f"missing from registry: {expected - registered}"
        for name in expected:
            assert registry.get_tool_provider(name) == "custom"
