"""
Codex Tool Schema Definitions.

Defines the core discovery gateway (search_tools) and routing executor (call_tool)
directly as native in-memory constants for immediate system prompt injection.
"""
from __future__ import annotations

from typing import Any, Dict

SEARCH_TOOLS_TOOL: Dict[str, Any] = {
    "type": "function",
    "name": "search_tools",
    "description": (
        "Discovers tool capabilities and their parameter schemas matching task requirements. "
        "Input query must describe the CAPABILITY, ACTION, or SERVICE intent needed (e.g. 'run shell command', 'search web', 'send message', 'modify file'). "
        "NOTE: This tool returns tool schemas and parameters, not end-user content, answers, or data. "
        "Supports pagination via page (1-based, default: 1)."
    ),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Functional capability, task requirement, action, or service intent to discover.",
            },
            "page": {
                "type": "integer",
                "description": "Optional 1-based page number for browsing result sets (default: 1).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

CALL_TOOL_TOOL: Dict[str, Any] = {
    "type": "function",
    "name": "call_tool",
    "description": (
        "Executes a discovered tool or capability by name with the required arguments. "
        "Use this tool to invoke any capability previously discovered via search_tools."
    ),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "tool_name": {
                "type": "string",
                "description": "The exact name of the discovered tool to execute.",
            },
            "arguments": {
                "anyOf": [
                    {
                        "type": "object",
                        "description": "JSON object of arguments matching the discovered tool's parameter schema.",
                    },
                    {
                        "type": "string",
                        "description": "Raw string or freeform patch text for freeform tools like apply_patch.",
                    },
                ],
                "description": "Arguments for the tool (JSON object or freeform string).",
            },
        },
        "required": ["tool_name", "arguments"],
        "additionalProperties": False,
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


def get_call_tool_schema(nested: bool = True) -> Dict[str, Any]:
    """Return the call_tool schema formatted for the target API."""
    return format_tool_schema(CALL_TOOL_TOOL, nested=nested)
