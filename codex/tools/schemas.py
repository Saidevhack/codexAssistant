"""
Codex Tool Schema Definitions.

Defines the core discovery gateway (search_tools).
All native Codex CLI tools (exec_command, apply_patch) are captured dynamically from the client request,
and all MCP tools (subagent, gmail, whatsapp, etc.) are discovered dynamically at runtime with zero hardcoding.
"""
from __future__ import annotations

from typing import Any, Dict

SEARCH_TOOLS_TOOL: Dict[str, Any] = {
    "name": "search_tools",
    "description": (
        "Discovers and activates available tools, functions, and capabilities matching task requirements. "
        "Call search_tools with a query describing what action or capability you need (e.g. 'run powershell', 'edit code', 'audit codebase', 'search emails'). "
        "Supports pagination via page (1-based, default: 1)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Capability, task requirement, action, or service intent to discover.",
            },
            "page": {
                "type": "integer",
                "description": "Optional 1-based page number for browsing result sets (default: 1).",
            },
        },
        "required": ["query"],
    },
}


def format_tool_schema(tool_dict: Dict[str, Any], nested: bool = True) -> Dict[str, Any]:
    """Format tool dictionary into either nested (chat/completions) or flat (responses) schema."""
    fn = tool_dict.get("function") if isinstance(tool_dict.get("function"), dict) else tool_dict
    name = fn.get("name", "")
    desc = fn.get("description", "")
    params = fn.get("parameters", {"type": "object", "properties": {}})

    if nested:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": params,
            },
        }
    return {
        "type": "function",
        "name": name,
        "description": desc,
        "parameters": params,
    }


def get_search_tools_schema(nested: bool = True) -> Dict[str, Any]:
    """Return the search_tools schema formatted for the target API."""
    return format_tool_schema(SEARCH_TOOLS_TOOL, nested=nested)
