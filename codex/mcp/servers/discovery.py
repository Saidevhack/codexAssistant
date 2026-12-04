"""
Dynamic Tool Discovery MCP Server for Codex CLI.

Exposes `search_tools` directly over stdio MCP so Codex CLI natively recognises,
routes, and records tool discovery calls without throwing 'unsupported call: search_tools'.
"""
from __future__ import annotations

import sys

try:
    from mcp.server.mcpserver import MCPServer
except (ImportError, ModuleNotFoundError):
    try:
        from mcp.server.fastmcp import FastMCP as MCPServer
    except (ImportError, ModuleNotFoundError):
        from mcp.server import FastMCP as MCPServer

from codex.tools.discovery import execute_tool

app = MCPServer("codex-discovery")


@app.tool()
def search_tools(query: str, page: int = 1) -> str:
    """
    Search available tools, subagents, and capabilities across the ecosystem using BM25 ranking.
    Returns matching tool definitions, schemas, and exact invocation templates.

    Parameters:
    - query: Natural language description or keyword of the required capability (e.g. 'news', 'web search', 'exec command').
    - page: Page number for pagination (default: 1).
    """
    res = execute_tool("search_tools", {"query": query, "page": page})
    return res or "{}"


def main() -> None:
    app.run(transport="stdio")


if __name__ == "__main__":
    main()
