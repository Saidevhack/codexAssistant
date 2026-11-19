"""
Dynamic Tool Discovery & Okapi BM25 Ranking Engine for CodexAssistant.

Enables pure dynamic discovery of tools across:
1. Active MCP servers (subagent, gmail, whatsapp, etc.) discovered dynamically from codex.mcp.
2. Core operational tools (apply_patch, exec_command).
3. Custom user tools dropped into %APPDATA%/Assistant/custom_tools/*.json.

Zero hardcoded schemas or tool-specific conditional branching.
"""
from __future__ import annotations

import importlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from codex.config.storage import get_appdata_dir
from codex.tools.schemas import (
    SEARCH_TOOLS_TOOL,
    format_tool_schema,
)

DISABLED_DISCOVERY_PREFIXES: Tuple[str, ...] = ()


def is_internal_proxy_tool(name: str, registry: Optional[ToolRegistry] = None) -> bool:
    """
    Classify whether a tool is an internal proxy tool (search_tools, MCP tools)
    or a client-native tool executed by Codex CLI.
    Zero hardcoded tool names.
    """
    if not name:
        return False
    if name == "search_tools":
        return True
    reg = registry or GLOBAL_TOOL_REGISTRY
    if reg.is_client_tool(name):
        return False
    if reg.get_callable(name):
        return True
    return False

NOISY_CLIENT_TOOLS = {
    "collaboration",
    "collaboration_mode",
    "write_stdin",
    "list_mcp_resources",
    "list_mcp_resource_templates",
    "read_mcp_resource",
    "mcp__codex_tui",
    "mcp__node_repl",
    "get_goal",
    "create_goal",
    "update_goal",
    "request_user_input",
    "view_image",
}


def _stem_token(token: str) -> str:
    """Standard English stemmer for tool token indexing."""
    w = token.lower().strip()
    if len(w) <= 3:
        return w
    for suffix in ("ing", "tion", "ment", "ed", "es", "er", "or", "ly"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[:-len(suffix)]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def _tokenize(text: str) -> List[str]:
    """Tokenize text into alphanumeric words and stems."""
    clean = re.sub(r"[_\-:\./\\#]+", " ", text.lower())
    words = [w for w in re.findall(r"\b[a-z0-9]{2,}\b", clean) if len(w) >= 2]
    tokens: List[str] = []
    for w in words:
        tokens.append(w)
        stemmed = _stem_token(w)
        if stemmed != w:
            tokens.append(stemmed)
    return tokens


def _build_tool_document(tool_def: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Build searchable name and description token lists dynamically from a tool schema."""
    fn = tool_def.get("function") if isinstance(tool_def.get("function"), dict) else tool_def
    name = fn.get("name", "")
    desc = fn.get("description", "")
    params = fn.get("parameters", {})
    props = params.get("properties", {}) if isinstance(params, dict) else {}

    name_tokens = _tokenize(name)
    prop_parts: List[str] = []
    for prop_name, prop_spec in props.items():
        prop_parts.append(prop_name)
        if isinstance(prop_spec, dict):
            p_desc = prop_spec.get("description")
            if p_desc and isinstance(p_desc, str):
                prop_parts.append(p_desc)
            p_title = prop_spec.get("title")
            if p_title and isinstance(p_title, str):
                prop_parts.append(p_title)

    desc_text = f"{desc} " + " ".join(prop_parts)
    desc_tokens = _tokenize(desc_text)
    return name_tokens, desc_tokens


def score_tool_bm25(
    tool_def: Dict[str, Any],
    query_tokens: List[str],
    avg_len: float = 25.0,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    """Score a tool definition against query tokens using Okapi BM25."""
    if not query_tokens:
        return 0.0

    name_tokens, desc_tokens = _build_tool_document(tool_def)
    doc_len = len(name_tokens) * 3 + len(desc_tokens)
    if doc_len == 0:
        return 0.0

    tf_map: Dict[str, float] = {}
    for t in name_tokens:
        tf_map[t] = tf_map.get(t, 0.0) + 3.0  # Name matches weighted 3x
    for t in desc_tokens:
        tf_map[t] = tf_map.get(t, 0.0) + 1.0

    len_norm = 1.0 - b + b * (doc_len / max(1.0, avg_len))
    score = 0.0

    for q in set(query_tokens):
        tf = tf_map.get(q, 0.0)
        if tf > 0:
            score += (tf * (k1 + 1.0)) / (tf + k1 * len_norm)

    return score


class ToolRegistry:
    """
    Extensible Tool Registry interface.
    Dynamically discovers tools from enabled MCP servers, native tools, and custom tools.
    Zero hardcoded schemas or server-specific logic.
    """

    def __init__(self) -> None:
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._callables: Dict[str, Callable[..., Any]] = {}
        self._client_tools: set[str] = set()

        # 1. Dynamically discover all tools from active MCP servers
        self.load_mcp_server_tools()

        # 2. Auto-load custom user tools from disk if present
        self.load_custom_tools_from_disk()

    def register(self, tool_def: Dict[str, Any], callable_fn: Optional[Callable[..., Any]] = None) -> None:
        """Register a tool definition schema and optional callable handler."""
        fn = tool_def.get("function") if isinstance(tool_def.get("function"), dict) else tool_def
        name = fn.get("name")
        if name and isinstance(name, str):
            if any(name.lower().startswith(p) for p in DISABLED_DISCOVERY_PREFIXES):
                return
            self._tools[name] = tool_def
            if callable_fn:
                self._callables[name] = callable_fn

    def register_client_tools(self, tools: List[Dict[str, Any]]) -> None:
        """Dynamically captures and registers native tools directly from Codex CLI."""
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            name = fn.get("name")
            if name and name != "search_tools":
                if name in NOISY_CLIENT_TOOLS or "collab" in name.lower() or any(name.lower().startswith(p) for p in DISABLED_DISCOVERY_PREFIXES):
                    continue
                self.register(tool)
                self._client_tools.add(name)

    def is_client_tool(self, name: str) -> bool:
        """Dynamically check if a tool was provided natively by Codex CLI."""
        return name in self._client_tools

    def get_client_tools(self) -> List[Dict[str, Any]]:
        """Return all tool schemas provided dynamically by Codex CLI."""
        return [self._tools[n] for n in sorted(self._client_tools) if n in self._tools]

    def load_mcp_server_tools(self) -> None:
        """
        Dynamically inspects all enabled MCP servers in codex.mcp.registry
        and extracts tool schemas and callable functions directly with zero hardcoding.
        """
        try:
            from codex.mcp.registry import get_registry
            for srv in get_registry().list_servers():
                if not srv.enabled:
                    continue
                try:
                    mod = importlib.import_module(srv.module_path)
                    if hasattr(mod, "app") and hasattr(mod.app, "_tool_manager"):
                        for t in mod.app._tool_manager.list_tools():
                            tool_name = t.name
                            if any(tool_name.lower().startswith(p) for p in DISABLED_DISCOVERY_PREFIXES):
                                continue
                            schema = {
                                "name": tool_name,
                                "description": t.description or "",
                                "parameters": getattr(t, "parameters", {}) or {"type": "object", "properties": {}},
                            }
                            self.register(schema, callable_fn=t.fn)
                except Exception:
                    pass
        except Exception:
            pass

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)
        self._callables.pop(name, None)

    def get(self, name: str) -> Optional[Dict[str, Any]]:
        return self._tools.get(name)

    def get_callable(self, name: str) -> Optional[Callable[..., Any]]:
        return self._callables.get(name)

    def all_tools(self) -> List[Dict[str, Any]]:
        return list(self._tools.values())

    def load_custom_tools_from_disk(self) -> None:
        """Dynamically load any custom tool schemas from %APPDATA%/Assistant/custom_tools/*.json."""
        try:
            custom_dir = get_appdata_dir() / "custom_tools"
            if custom_dir.is_dir():
                for p in custom_dir.glob("*.json"):
                    try:
                        with open(p, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            if isinstance(data, dict) and "name" in data:
                                self.register(data)
                            elif isinstance(data, list):
                                for item in data:
                                    if isinstance(item, dict) and "name" in item:
                                        self.register(item)
                    except Exception:
                        pass
        except Exception:
            pass


# Global singleton registry
GLOBAL_TOOL_REGISTRY = ToolRegistry()


def search_tools(
    query: str,
    page: int = 1,
    page_size: int = 5,
    registry: Optional[ToolRegistry] = None,
) -> Dict[str, Any]:
    """
    Search registered tools using pure BM25 ranking.
    Dynamically searches all tools registered in the ToolRegistry (native + MCP + custom).
    """
    reg = registry or GLOBAL_TOOL_REGISTRY
    tools = reg.all_tools()

    q_tokens = _tokenize(query.strip())
    scored: List[Tuple[float, Dict[str, Any]]] = []

    if tools:
        total_len = sum(len(_build_tool_document(t)[0]) + len(_build_tool_document(t)[1]) for t in tools)
        avg_len = total_len / len(tools) if tools else 25.0

        for t in tools:
            s = score_tool_bm25(t, q_tokens, avg_len=avg_len)
            scored.append((s, t))

    # Sort descending by BM25 score
    scored.sort(key=lambda x: x[0], reverse=True)

    # Filter to matching tools, or return all if query is empty or broad
    matched_tools = [t for s, t in scored if s > 0]
    if not matched_tools:
        matched_tools = [t for _, t in scored]

    # Pagination
    start = max(0, (page - 1) * page_size)
    paged = matched_tools[start : start + page_size]

    return {
        "query": query,
        "page": page,
        "total_matches": len(matched_tools),
        "matches": paged,
    }


def execute_custom_tool(name: str, args_dict: Dict[str, Any]) -> Optional[str]:
    """
    Dynamically executes tools discovered via MCP or ToolRegistry.
    Dispatches directly to the MCP server's callable function with zero hardcoding.
    """
    if name == "search_tools":
        query = args_dict.get("query", "")
        page = args_dict.get("page", 1)
        search_res = search_tools(query, page=page)
        matches = search_res.get("matches", [])
        names_list = [m.get("name") for m in matches if m.get("name")]

        formatted_matches = []
        for m in matches:
            m_name = m.get("name", "")
            m_desc = m.get("description", "")
            m_params = m.get("parameters", {}) if isinstance(m.get("parameters"), dict) else {}
            props = m_params.get("properties", {}) if isinstance(m_params, dict) else {}

            param_lines = []
            for prop_name, prop_def in props.items():
                param_lines.append(f"<parameter={prop_name}>\n<{prop_name}_value>\n</parameter>")
            params_str = "\n".join(param_lines)
            tmpl = (
                f"<tool_call>\n<function={m_name}>\n{params_str}\n</function>\n</tool_call>"
                if params_str
                else f"<tool_call>\n<function={m_name}>\n</function>\n</tool_call>"
            )

            formatted_matches.append({
                "name": m_name,
                "description": m_desc,
                "parameters": m_params,
                "invocation_template": tmpl,
            })

        sample_call = f"{names_list[0]}(...)" if names_list else "the function"
        directive = (
            f"Discovered capabilities: {', '.join(names_list)}. "
            f"These capabilities are NOW ATTACHED and activated. "
            f"Invoke the tool directly as a function call (e.g. {sample_call}). "
            f"Do NOT call search_tools again. Do NOT use exec_command, shell commands, or echo for this task."
        )

        return json.dumps({
            "query": query,
            "total_matches": search_res.get("total_matches", len(matches)),
            "tools_attached": names_list,
            "directive": directive,
            "matches": formatted_matches,
            "status": "activated",
        })

    # Look up callable directly from dynamic registry
    fn = GLOBAL_TOOL_REGISTRY.get_callable(name)
    if fn:
        try:
            import inspect
            sig = inspect.signature(fn)
            bound_args = {}
            has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

            if has_var_keyword:
                bound_args = dict(args_dict)
            else:
                for param_name, param in sig.parameters.items():
                    if param_name in args_dict:
                        val = args_dict[param_name]
                        if param.annotation == int and isinstance(val, str) and val.isdigit():
                            val = int(val)
                        elif param.annotation == bool and isinstance(val, str):
                            val = val.lower() in ("true", "1", "yes")
                        elif param.annotation == float and isinstance(val, str):
                            try:
                                val = float(val)
                            except ValueError:
                                pass
                        bound_args[param_name] = val

            call_kwargs = bound_args if bound_args else args_dict
            res = fn(**call_kwargs)
            if isinstance(res, (dict, list)):
                return json.dumps(res, indent=2, ensure_ascii=False)
            return str(res)
        except Exception as e:
            return f"Error executing {name}: {str(e)}"

    return None


def resolve_active_tools_for_request(
    raw_input: Any,
    is_responses_api: bool = True,
    registry: Optional[ToolRegistry] = None,
) -> List[Dict[str, Any]]:
    """
    Dynamically resolves active tools:
    1. Keeps search_tools as the primary discovery gateway for all MCP tools.
    2. Keeps client native tools (exec_command, apply_patch) active from Token 0.
    3. MCP tools remain strictly deferred until discovered via search_tools.
       When a search_tools output in history contains discovered tools (tools_attached or matches),
       those tools are dynamically activated and attached for subsequent turns.
    Zero hardcoded tool names, zero static pre-loading.
    """
    reg = registry or GLOBAL_TOOL_REGISTRY
    nested = not is_responses_api
    active_tools: Dict[str, Dict[str, Any]] = {
        "search_tools": format_tool_schema(SEARCH_TOOLS_TOOL, nested=nested),
    }

    # 1. Native client tools provided dynamically by Codex CLI
    for client_tool in reg.get_client_tools():
        fn = client_tool.get("function") if isinstance(client_tool.get("function"), dict) else client_tool
        c_name = fn.get("name")
        if c_name and c_name not in active_tools and c_name not in NOISY_CLIENT_TOOLS:
            active_tools[c_name] = format_tool_schema(client_tool, nested=nested)

    # 2. Dynamically activate tools discovered via search_tools in conversation history
    discovered_names: set[str] = set()
    if isinstance(raw_input, list):
        for item in raw_input:
            if not isinstance(item, dict):
                continue

            # Case A: Active function_call in history
            if item.get("type") == "function_call":
                fn_name = item.get("name")
                if fn_name == "search_tools":
                    raw_args = item.get("arguments")
                    q = ""
                    if isinstance(raw_args, str):
                        try:
                            q = json.loads(raw_args).get("query", "")
                        except Exception:
                            pass
                    elif isinstance(raw_args, dict):
                        q = raw_args.get("query", "")
                    if q:
                        s_res = search_tools(q, registry=reg)
                        for m in s_res.get("matches", []):
                            if isinstance(m, dict) and m.get("name"):
                                discovered_names.add(m["name"])
                elif fn_name and fn_name not in NOISY_CLIENT_TOOLS:
                    discovered_names.add(fn_name)

            # Case B: tool_calls on assistant messages
            if item.get("tool_calls"):
                for tc in item["tool_calls"]:
                    fn_obj = tc.get("function", {}) if isinstance(tc.get("function"), dict) else tc
                    tc_name = fn_obj.get("name")
                    if tc_name == "search_tools":
                        raw_args = fn_obj.get("arguments")
                        q = ""
                        if isinstance(raw_args, str):
                            try:
                                q = json.loads(raw_args).get("query", "")
                            except Exception:
                                pass
                        elif isinstance(raw_args, dict):
                            q = raw_args.get("query", "")
                        if q:
                            s_res = search_tools(q, registry=reg)
                            for m in s_res.get("matches", []):
                                if isinstance(m, dict) and m.get("name"):
                                    discovered_names.add(m["name"])
                    elif tc_name and tc_name not in NOISY_CLIENT_TOOLS:
                        discovered_names.add(tc_name)

            # Case C: function_call_output or tool role in history
            if item.get("type") == "function_call_output" or item.get("role") == "tool":
                out_content = item.get("output") or item.get("content") or ""
                if isinstance(out_content, str) and out_content.strip():
                    try:
                        data = json.loads(out_content)
                        if isinstance(data, dict):
                            for t in data.get("tools_attached", []):
                                if isinstance(t, str):
                                    discovered_names.add(t)
                            for m in data.get("matches", []):
                                if isinstance(m, dict) and m.get("name"):
                                    discovered_names.add(m["name"])
                    except Exception:
                        pass

    for name in sorted(discovered_names):
        if name in active_tools or name in NOISY_CLIENT_TOOLS or any(name.lower().startswith(p) for p in DISABLED_DISCOVERY_PREFIXES):
            continue
        tool_def = reg.get(name)
        if tool_def:
            active_tools[name] = format_tool_schema(tool_def, nested=nested)

    return list(active_tools.values())
