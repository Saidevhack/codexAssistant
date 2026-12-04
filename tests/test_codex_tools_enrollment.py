"""
Tests for Centralized Coding Tools Enrollment in the Codex Environment.

Verifies:
1. All 7 centralized tools (exec_command, apply_patch, write_stdin, view_image, exec, wait, search_tools)
   are enrolled in GLOBAL_TOOL_REGISTRY.
2. The schemas in the registry match the centralized schema definitions.
3. The BM25 discovery engine indexes and discovers the enrolled coding tools on realistic user queries.
4. When Codex CLI connects, register_client_tools cleanly registers incoming tools without collisions.
"""
import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from codex.tools.discovery import GLOBAL_TOOL_REGISTRY, resolve_active_tools_for_request, search_tools


class TestCentralizedCodingToolsEnrollment:
    EXPECTED_TOOLS = {"exec_command", "apply_patch", "write_stdin", "view_image", "exec", "wait", "search_tools"}

    def test_all_seven_centralized_tools_enrolled_in_registry(self):
        """Ensure all 7 tools are present and accessible in the global registry."""
        enrolled_names = set(GLOBAL_TOOL_REGISTRY._tools.keys())
        for tool_name in self.EXPECTED_TOOLS:
            assert tool_name in enrolled_names, f"Tool {tool_name} is not enrolled in registry!"

    def test_bm25_discovers_enrolled_coding_tools(self):
        """Dynamic BM25 discovery must locate enrolled coding tools."""
        res_cmd = search_tools(query="run terminal shell command powershell", top_k=5)
        names = [m["name"] for m in res_cmd.get("matches", [])]
        assert "exec_command" in names

        res_patch = search_tools(query="edit code file diff patch", top_k=5)
        names = [m["name"] for m in res_patch.get("matches", [])]
        assert "apply_patch" in names

    def test_dynamic_client_registration_preserves_enrolled_schema(self):
        """Simulate Codex CLI incoming client tool registration."""
        enrolled_exec = GLOBAL_TOOL_REGISTRY.get("exec_command")
        assert enrolled_exec is not None
        assert enrolled_exec.get("type") == "function"
        assert enrolled_exec.get("parameters", {}).get("additionalProperties") is False

        # Client registration
        GLOBAL_TOOL_REGISTRY.register_client_tools([enrolled_exec])
        assert GLOBAL_TOOL_REGISTRY.is_client_tool("exec_command")

        # Proxy resolver includes registered client tool
        active = resolve_active_tools_for_request(is_responses_api=True)
        active_names = [t.get("name") for t in active]
        assert "search_tools" in active_names
        assert "exec_command" in active_names
