"""
CodexAssistant Tools Package.
Provides search_tools discovery gateway and ToolRegistry interface.
All operational tools are dynamically read from official Codex CLI at runtime.
"""
from __future__ import annotations

from codex.tools.schemas import (
    SEARCH_TOOLS_TOOL,
    format_tool_schema,
    get_search_tools_schema,
)
from codex.tools.discovery import (
    ToolRegistry,
    GLOBAL_TOOL_REGISTRY,
    score_tool_bm25,
    search_tools,
    resolve_active_tools_for_request,
)

__all__ = [
    "SEARCH_TOOLS_TOOL",
    "ToolRegistry",
    "GLOBAL_TOOL_REGISTRY",
    "score_tool_bm25",
    "format_tool_schema",
    "get_search_tools_schema",
    "search_tools",
    "resolve_active_tools_for_request",
]
