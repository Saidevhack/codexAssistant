"""
Codex Tool Schema Definitions.

Defines the core operational tools (search_tools, apply_patch, exec_command).
All dynamic MCP tools (subagent, gmail, whatsapp, etc.) are discovered dynamically
from their respective MCP server definitions at runtime with zero hardcoding.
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

APPLY_PATCH_TOOL: Dict[str, Any] = {
    "name": "apply_patch",
    "description": (
        "Apply a unified diff patch to modify existing files or create new files. "
        "Primary tool for writing code, editing files, refactoring, and fixing bugs."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "patch": {
                "type": "string",
                "description": "Unified diff patch content to apply to the file tree.",
            }
        },
        "required": ["patch"],
    },
}

EXEC_COMMAND_TOOL: Dict[str, Any] = {
    "name": "exec_command",
    "description": (
        "Execute terminal actions and shell commands on Sai's Windows machine using PowerShell or CMD "
        "(e.g. current time, date, Get-Date, git, npm build/test, pip install, running scripts). "
        "STRICTLY FORBIDDEN: Do NOT use this tool to read, display, or inspect source code files "
        "(e.g. cat, type, Get-Content, head, tail, more, Select-String). "
        "For all code reading, file inspections, codebase audits, and finding bugs, you MUST use subagent_delegate or subagent_inspect."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The command string to execute in the terminal (e.g. Get-Date, git status, npm test).",
            },
            "cmd": {
                "type": "string",
                "description": "Alias for command string to execute in the terminal.",
            },
        },
        "required": ["command"],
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
