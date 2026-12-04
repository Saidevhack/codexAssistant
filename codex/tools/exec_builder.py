"""
Dynamic Exec Description Builder for CodexAssistant.

Assembles the `exec` tool description dynamically:
- Keeps the core V8 isolate runtime documentation and execution pragmas.
- Dynamically injects TypeScript interface declarations ONLY for tools that are
  active, permitted, or requested in the current context.
- Maintains zero context bloat at Turn 0 (~200 tokens vs 21,000+ tokens).
- Backed by `exec_declarations_catalog.json` so all 71 tools can be restored on demand.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Set

CATALOG_PATH = Path(__file__).parent / "schemas" / "exec_declarations_catalog.json"

_CATALOG_CACHE: Optional[Dict[str, Any]] = None


def get_declarations_catalog() -> Dict[str, Any]:
    """Load and cache the complete 71-tool declarations catalog."""
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        if CATALOG_PATH.exists():
            with open(CATALOG_PATH, "r", encoding="utf-8") as f:
                _CATALOG_CACHE = json.load(f)
        else:
            _CATALOG_CACHE = {"preamble": "", "total_tools": 0, "tools": {}}
    return _CATALOG_CACHE


# Default allowed tools for pure coding scenarios
DEFAULT_CODING_TOOLS = ("apply_patch", "exec_command", "write_stdin")


def build_dynamic_exec_description(
    include_tools: Optional[Iterable[str]] = None,
    include_all: bool = False,
) -> str:
    """
    Dynamically build the description for the `exec` tool.

    Args:
        include_tools: Iterable of tool names whose TypeScript declarations should
                       be included. If None, defaults to DEFAULT_CODING_TOOLS.
        include_all: If True, includes all 71 tools from the catalog.
    """
    catalog = get_declarations_catalog()
    preamble = catalog.get("preamble", "")
    all_tools_map = catalog.get("tools", {})

    if include_all:
        selected_tools = list(all_tools_map.keys())
    elif include_tools is None:
        selected_tools = [t for t in DEFAULT_CODING_TOOLS if t in all_tools_map]
    else:
        req_set: Set[str] = set(include_tools)
        selected_tools = [t for t in req_set if t in all_tools_map]

    cleaned_declarations = []
    for t in selected_tools:
        if t in all_tools_map:
            decl = all_tools_map[t]
            # Dynamically truncate unselected trailing namespace sections
            if '\n\n## image_gen' in decl and 'image_gen__imagegen' not in selected_tools:
                decl = decl.split('\n\n## image_gen')[0].rstrip()
            cleaned_declarations.append(decl)

    if not cleaned_declarations:
        return preamble

    return preamble + '\n\n' + '\n\n'.join(cleaned_declarations)
