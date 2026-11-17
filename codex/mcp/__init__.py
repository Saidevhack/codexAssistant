"""
CodexAssistant Centralized Modular MCP (Model Context Protocol) Architecture.

Provides an extensible, modular architecture for connecting external MCP servers
(subagent, gmail, whatsapp, telegram, and custom tools) directly to Codex CLI.
"""
from __future__ import annotations

from codex.mcp.registry import MCPRegistry, get_registry

__all__ = ["MCPRegistry", "get_registry"]
