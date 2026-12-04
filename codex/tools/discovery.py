"""
CodexAssistant Dynamic Tool Execution and Registry.

Maintains active execution callables (such as MCP tools and client tools)
while search discovery returns empty results until explicitly connected.
"""
from __future__ import annotations

import importlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from codex.tools.schemas import (
    SEARCH_TOOLS_TOOL,
    CALL_TOOL_TOOL,
    format_tool_schema,
)


def is_custom_tool(name: Optional[str], registry: Optional[ToolRegistry] = None) -> bool:
    """
    Check if a tool is a wire-level custom tool in Codex CLI (v0.170.0 protocol).
    In Codex CLI, custom tools are tools with type="custom" or grammar formats
    (such as 'exec' and 'apply_patch') that receive raw unescaped input on the wire
    and are executed exclusively by the client runtime, never on the server.
    """
    if not name or not isinstance(name, str):
        return False
    if name in ("exec", "apply_patch"):
        return True
    reg = registry if registry is not None else GLOBAL_TOOL_REGISTRY
    tool_def = reg.get(name)
    if not tool_def:
        tool_def = _load_core_tools_catalog().get(name)
    if tool_def and isinstance(tool_def, dict):
        if tool_def.get("type") == "custom":
            return True
        fmt = tool_def.get("format")
        if isinstance(fmt, dict) and fmt.get("type") == "grammar":
            return True
    return False


def is_internal_proxy_tool(name: str, registry: Optional[ToolRegistry] = None) -> bool:
    """Classify whether a tool is an internal proxy tool or a client-native tool."""
    if not name:
        return False
    if is_custom_tool(name, registry=registry):
        return False
    if name in ("search_tools", "call_tool", "skill_search", "skill_read"):
        return True
    norm = name.removeprefix("collaboration__").removeprefix("collaboration_").removeprefix("collaboration.")
    if f"collaboration__{norm}" in _load_core_tools_catalog():
        return True
    reg = registry or GLOBAL_TOOL_REGISTRY
    if reg.is_client_tool(name):
        return False
    if reg.get_callable(name):
        return True
    return False


class ToolRegistry:
    """
    Registry for managing active execution callables (MCP servers and client tools).
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._callables: Dict[str, Callable[..., Any]] = {}
        self._client_tools: set[str] = set()
        self._client_namespaces: set[str] = set()

        # Load active MCP server callable handlers
        self.load_mcp_server_tools()

    def register(self, tool_def: Dict[str, Any], callable_fn: Optional[Callable[..., Any]] = None) -> None:
        """Register a tool definition schema and optional callable handler."""
        fn = tool_def.get("function") if isinstance(tool_def.get("function"), dict) else tool_def
        name = fn.get("name")
        if name and isinstance(name, str):
            with self._lock:
                self._tools[name] = tool_def
                if callable_fn:
                    self._callables[name] = callable_fn

    def register_client_tools(self, tools: List[Dict[str, Any]]) -> None:
        """Dynamically captures and registers native tools directly from client requests."""
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            name = fn.get("name")
            if not name and fn.get("type") == "tool_search":
                base_desc = fn.get(
                    "description",
                    "Searches over deferred tool metadata with BM25 and exposes matching tools for the next model call.",
                )
                ts_schema = {
                    "type": "function",
                    "name": "tool_search",
                    "description": (
                        "Codex CLI native deferred-tool loader — invoke via "
                        "call_tool(tool_name='tool_search', arguments={'query': '...'}) "
                        "(do NOT call search_tools again). " + str(base_desc)
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query for deferred tools (e.g. 'node_repl')."},
                            "limit": {"type": "integer", "description": "Maximum number of tools to return."},
                        },
                        "required": ["query"],
                    },
                }
                self.register(ts_schema)
                self._client_tools.add("tool_search")
                continue
            if name and name not in ("search_tools", "call_tool"):
                self.register(tool)
                self._client_tools.add(name)

    def register_tool_search_output_tools(self, tools_list: Any) -> List[str]:
        """Register deferred tools returned inside a Codex CLI tool_search_output item."""
        registered: List[str] = []
        if not isinstance(tools_list, list):
            return registered
        for entry in tools_list:
            if not isinstance(entry, dict):
                continue
            if entry.get("type") == "namespace" and isinstance(entry.get("tools"), list):
                ns = str(entry.get("name") or "").strip()
                if ns:
                    with self._lock:
                        self._client_namespaces.add(ns)
                for sub in entry["tools"]:
                    if not isinstance(sub, dict):
                        continue
                    sub_name = str(sub.get("name") or "").strip()
                    if not sub_name:
                        continue
                    full_name = f"{ns}__{sub_name}" if ns and not sub_name.startswith(f"{ns}__") else sub_name
                    norm = dict(sub)
                    norm["name"] = full_name
                    norm.pop("defer_loading", None)
                    self.register(norm)
                    self._client_tools.add(full_name)
                    registered.append(full_name)
            elif entry.get("name"):
                full_name = str(entry["name"]).strip()
                norm = dict(entry)
                norm.pop("defer_loading", None)
                self.register(norm)
                self._client_tools.add(full_name)
                registered.append(full_name)
        return registered

    def is_client_tool(self, name: str) -> bool:
        """Check if a tool was provided natively by the client."""
        return name in self._client_tools

    def get_client_tools(self) -> List[Dict[str, Any]]:
        """Return all tool schemas provided dynamically by the client."""
        return [self._tools[n] for n in sorted(self._client_tools) if n in self._tools]

    def load_mcp_server_tools(self) -> None:
        """Inspect enabled MCP servers and register their callable functions."""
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


# Global singleton registry
GLOBAL_TOOL_REGISTRY = ToolRegistry()


_CORE_SCHEMA_FILE = Path(__file__).resolve().parent / "schemas" / "codex_core_coding_tools_schema.json"


def _load_core_tools_catalog() -> Dict[str, Dict[str, Any]]:
    """Load core coding tools catalog directly from codex_core_coding_tools_schema.json."""
    tools: Dict[str, Dict[str, Any]] = {}
    if _CORE_SCHEMA_FILE.exists():
        try:
            with open(_CORE_SCHEMA_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                tools.update(data.get("tools", {}))
        except Exception:
            pass
    return tools


def search_tools(
    query: str,
    page: int = 1,
    page_size: int = 5,
    top_k: Optional[int] = None,
    registry: Optional[ToolRegistry] = None,
) -> Dict[str, Any]:
    """
    Search core tools catalog (codex_core_coding_tools_schema.json) and registry matching query.
    Uses multi-phrase and multi-token relevance scoring to rank best matches at the top.
    Punctuation-tolerant: handles quotes, commas, brackets, and multi-term queries seamlessly.
    """
    if top_k is not None:
        page_size = top_k

    if isinstance(query, (list, tuple)):
        query = " ".join(str(q) for q in query)
    elif not isinstance(query, str):
        query = str(query) if query is not None else ""

    tools_catalog = _load_core_tools_catalog()
    reg = registry or GLOBAL_TOOL_REGISTRY
    combined = dict(tools_catalog)
    for name, tool in reg._tools.items():
        if name not in combined:
            combined[name] = tool

    q_tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9]+", query) if len(t) >= 2]
    if not q_tokens:
        matches = list(combined.values())
    else:
        q_clean = " ".join(q_tokens)
        scored_matches: List[Tuple[float, Dict[str, Any]]] = []
        for name, tool in combined.items():
            t_name = name.lower()
            short_name = t_name.split("__")[-1]
            t_tokens = set(re.findall(r"[a-z0-9]+", t_name))
            desc = str(tool.get("description", "")).lower()
            d_tokens = set(re.findall(r"[a-z0-9]+", desc))

            score = 0.0
            # Exact or substring match on tool name or short name
            if q_clean in (short_name, t_name, short_name.replace("_", " ")):
                score += 100.0
            elif q_clean in short_name.replace("_", " ") or short_name.replace("_", " ") in q_clean:
                score += 30.0

            # Term overlap in tool name (weighted 10x)
            score += sum(10.0 for tok in q_tokens if tok in t_tokens)
            # Term overlap in description (weighted 1x)
            score += sum(1.0 for tok in q_tokens if tok in d_tokens)

            if score > 0.0:
                scored_matches.append((score, tool))

        scored_matches.sort(key=lambda x: x[0], reverse=True)
        matches = [m[1] for m in scored_matches]

        # Dynamically check installed skills so queries naming a skill (e.g. control-chrome)
        # immediately surface skill_read / skill_search without any hardcoded skill list.
        matching_skills: List[str] = []
        try:
            from codex.tools.skills import search_skills
            skill_res = search_skills(query, limit=3)
            q_token_set = set(q_tokens)
            for sk in skill_res.get("skills", []):
                sk_name = sk.get("name", "")
                sk_tokens = set(re.findall(r"[a-z0-9]+", f"{sk_name} {sk.get('folder', '')}".lower()))
                if sk_tokens and sk_tokens.issubset(q_token_set):
                    matching_skills.append(sk_name)
            if matching_skills:
                for sk_tool_name in ("skill_read", "skill_search"):
                    if sk_tool_name in combined and combined[sk_tool_name] not in matches[:2]:
                        matches = [m for m in matches if m is not combined[sk_tool_name]]
                        matches.insert(0, combined[sk_tool_name])
        except Exception:
            pass

        if "tool_search" in combined and combined["tool_search"] not in matches:
            if not scored_matches or scored_matches[0][0] < 20.0:
                matches.insert(0, combined["tool_search"])

    start = max(0, (page - 1) * page_size)
    paged = matches[start : start + page_size]

    out = {
        "query": query,
        "page": page,
        "total_matches": len(matches),
        "tools": paged,
        "matches": paged,
    }
    if q_tokens and matching_skills:
        out["matching_skills"] = matching_skills
    return out


import threading
from codex.tools.subagent_state import GLOBAL_SUBAGENT_STORE, SubagentStatus


def execute_collaboration_tool(action: str, args: Dict[str, Any]) -> str:
    """
    Executes official Codex CLI collaboration tools locally with true background concurrency:
    - spawn_agent: Runs an isolated worker subagent on Kaggle GPU Slot 1 in a background daemon thread
    - send_message: Queues or delivers an update to an agent's inbox
    - wait_agent: Non-blocking mailbox wait for subagent completion or timeout
    - list_agents: Lists currently spawned agents and their live statuses
    - followup_task: Continues execution on an existing subagent with new guidance
    - interrupt_agent: Cancels an active subagent task cleanly
    """
    if action == "spawn_agent":
        task_name = (
            args.get("task_name")
            or args.get("description")
            or args.get("name")
            or f"subtask_{len(GLOBAL_SUBAGENT_STORE._agents) + 1}"
        )
        message = (
            args.get("message")
            or args.get("task")
            or args.get("goal")
            or args.get("prompt")
            or args.get("description")
            or ""
        )
        ctx = GLOBAL_SUBAGENT_STORE.create_agent(task_name=task_name, message=message)

        # Lazy import to avoid circular dependency
        from codex.tools.subagent_runner import execute_subagent_loop

        worker_thread = threading.Thread(
            target=execute_subagent_loop,
            args=(ctx.agent_id,),
            daemon=True,
            name=f"SubagentWorker-{ctx.agent_id}",
        )
        worker_thread.start()

        return json.dumps({
            "status": "created",
            "agent_id": ctx.agent_id,
            "task_name": ctx.task_name,
            "message": f"Agent {ctx.agent_id} initialized and running in background on Slot 1.",
        }, indent=2, ensure_ascii=False)

    elif action == "send_message":
        target = args.get("target") or ""
        message = args.get("message") or ""
        agent = GLOBAL_SUBAGENT_STORE.get_agent(target)
        if agent:
            agent.inbox.append(message)
            agent.last_message = message
            return json.dumps({"status": "sent", "target": target, "delivered": True}, indent=2)
        return json.dumps({"status": "error", "message": f"Agent {target} not found."}, indent=2)

    elif action == "followup_task":
        target = args.get("target") or ""
        message = args.get("message") or ""
        agent = GLOBAL_SUBAGENT_STORE.get_agent(target)
        if agent:
            agent.inbox.append(message)
            agent.last_message = message
            if agent.status == SubagentStatus.COMPLETED:
                agent.status = SubagentStatus.IN_PROGRESS
                agent.completion_event.clear()
                from codex.tools.subagent_runner import execute_subagent_loop
                worker_thread = threading.Thread(
                    target=execute_subagent_loop,
                    args=(agent.agent_id,),
                    daemon=True,
                    name=f"SubagentFollowup-{agent.agent_id}",
                )
                worker_thread.start()
            return json.dumps({
                "status": "accepted",
                "target": target,
                "message": f"Task assigned to {target}",
            }, indent=2, ensure_ascii=False)
        return json.dumps({"status": "error", "message": f"Agent {target} not found."}, indent=2)

    elif action == "list_agents":
        path_prefix = args.get("path_prefix") or ""
        agents_list = GLOBAL_SUBAGENT_STORE.list_agents(path_prefix=path_prefix)
        has_in_progress = any(a.get("status") == "in_progress" for a in agents_list)
        resp: Dict[str, Any] = {"agents": agents_list}
        if has_in_progress:
            resp["directive"] = "Workers are running in the background. Do NOT repeatedly poll list_agents in a loop. Call collaboration__wait_agent to wait for worker completion."
        return json.dumps(resp, indent=2)

    elif action == "wait_agent":
        timeout_ms = args.get("timeout_ms")
        try:
            timeout_sec = float(timeout_ms) / 1000.0 if timeout_ms is not None else None
        except (ValueError, TypeError):
            timeout_sec = None

        completed = GLOBAL_SUBAGENT_STORE.wait_any(timeout_seconds=timeout_sec)
        if completed:
            return json.dumps({
                "status": "completed",
                "completed_agent": {
                    "id": completed.agent_id,
                    "task_name": completed.task_name,
                    "status": completed.status.value,
                    "result": completed.result,
                },
                "active_agents": len([a for a in GLOBAL_SUBAGENT_STORE._agents.values() if a.status == SubagentStatus.IN_PROGRESS]),
            }, indent=2, ensure_ascii=False)

        return json.dumps({
            "status": "timeout",
            "message": "Worker agent is actively running in background on Slot 1. Call collaboration__wait_agent again to await its completion.",
            "active_agents": len([a for a in GLOBAL_SUBAGENT_STORE._agents.values() if a.status == SubagentStatus.IN_PROGRESS]),
        }, indent=2, ensure_ascii=False)

    elif action == "interrupt_agent":
        target = args.get("target") or ""
        agent = GLOBAL_SUBAGENT_STORE.get_agent(target)
        if agent:
            GLOBAL_SUBAGENT_STORE.update_status(agent.agent_id, SubagentStatus.INTERRUPTED)
            return json.dumps({"status": "interrupted", "target": target}, indent=2)
        return json.dumps({"status": "error", "message": f"Agent {target} not found."}, indent=2)

    return json.dumps({"error": f"Unknown collaboration action: {action}"})


def execute_tool(name: str, args_dict: Dict[str, Any]) -> Optional[str]:
    """
    Executes tools discovered via MCP or ToolRegistry.
    Dispatches directly to the MCP server's callable function or local tool handlers.
    """
    if name == "call_tool":
        inner_tool = args_dict.get("tool_name") or args_dict.get("name")
        inner_args = args_dict.get("arguments") or args_dict.get("args") or {}
        if isinstance(inner_args, str):
            try:
                inner_args = json.loads(inner_args)
            except Exception:
                inner_args = {"input": inner_args}
        if inner_tool:
            return execute_tool(str(inner_tool), inner_args)
        return json.dumps({"error": "call_tool missing tool_name argument"})

    norm_name = name.removeprefix("collaboration__").removeprefix("collaboration_").removeprefix("collaboration.")
    if f"collaboration__{norm_name}" in _load_core_tools_catalog():
        return execute_collaboration_tool(norm_name, args_dict)
    if name == "search_tools":
        query = args_dict.get("query", "")
        page = args_dict.get("page", 1)
        search_res = search_tools(query, page=page)
        # Omit duplicate 'matches' array from serialized wire output to save ~50% tokens
        compact_res = {k: v for k, v in search_res.items() if k != "matches"}
        return json.dumps(compact_res, indent=2, ensure_ascii=False)

    if name == "skill_search":
        from codex.tools.skills import search_skills
        query = str(args_dict.get("query") or args_dict.get("q") or "")
        limit = args_dict.get("limit", 5)
        try:
            limit = int(limit)
        except (ValueError, TypeError):
            limit = 5
        return json.dumps(search_skills(query=query, limit=limit), indent=2, ensure_ascii=False)

    if name == "skill_read":
        from codex.tools.skills import read_skill
        skill = str(args_dict.get("skill") or args_dict.get("name") or args_dict.get("path") or "")
        file_arg = args_dict.get("file")
        query_arg = args_dict.get("query")
        start_arg = args_dict.get("start_line")
        end_arg = args_dict.get("end_line")
        res = read_skill(
            skill=skill,
            file=str(file_arg) if file_arg else None,
            query=str(query_arg) if query_arg else None,
            start_line=int(start_arg) if start_arg is not None else None,
            end_line=int(end_arg) if end_arg is not None else None,
        )
        if res.get("mode") == "grep":
            res = {k: v for k, v in res.items() if k != "matches"}
        return json.dumps(res, indent=2, ensure_ascii=False)

    if name in ("clock__curr_time", "curr_time"):
        import datetime
        return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if name in ("clock__sleep", "sleep"):
        import time
        ms = args_dict.get("duration_ms", 1000)
        try:
            ms = float(ms)
        except (ValueError, TypeError):
            ms = 1000.0
        time.sleep(min(ms / 1000.0, 30.0))
        return f'{{"elapsed_ms": {ms}}}'

    if name in ("web_search", "search"):
        from codex.proxy.web_search import execute_web_search, format_search_results_markdown
        query = args_dict.get("query") or args_dict.get("q") or ""
        engine = args_dict.get("engine", "auto")
        results = execute_web_search(str(query), engine=str(engine))
        return format_search_results_markdown(results)

    if name in ("web_fetch", "open_page"):
        from codex.proxy.web_search import fetch_webpage_content
        url = args_dict.get("url") or args_dict.get("target") or ""
        max_chars = args_dict.get("max_chars", 8000)
        try:
            max_chars = int(max_chars)
        except (ValueError, TypeError):
            max_chars = 8000
        try:
            return fetch_webpage_content(str(url), max_chars=max_chars)
        except Exception as exc:
            return f"[Error executing web_fetch: {exc}]"

    if name == "exec_command":
        cmd = args_dict.get("command") or args_dict.get("cmd") or ""
        from codex.mcp.base import run_workspace_command
        code, out, err = run_workspace_command(str(cmd))
        output_parts = []
        if out:
            output_parts.append(out)
        if err:
            output_parts.append(f"[stderr]\n{err}")
        if not output_parts and code == 0:
            output_parts.append("[Command executed successfully with no output]")
        elif not output_parts:
            output_parts.append(f"[Command exited with code {code}]")
        return "\n".join(output_parts)

    if name == "wait":
        has_active = any(a.status == SubagentStatus.IN_PROGRESS for a in GLOBAL_SUBAGENT_STORE._agents.values())
        if has_active or not args_dict.get("cell_id"):
            return execute_collaboration_tool("wait_agent", args_dict)

    if name == "apply_patch":
        patch_text = args_dict.get("input") or args_dict.get("patch") or ""
        if not patch_text and isinstance(args_dict, dict) and "arguments" in args_dict:
            patch_text = args_dict["arguments"]
        if isinstance(patch_text, dict):
            patch_text = patch_text.get("input") or patch_text.get("patch") or ""
        from codex.tools.patch_engine import apply_codex_patch
        workspace = os.environ.get("ASSISTANT_WORKSPACE") or os.environ.get("CALLER_DIR") or os.getcwd()
        success, msg = apply_codex_patch(str(patch_text), base_dir=workspace)
        return msg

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
    raw_input: Any = None,
    is_responses_api: bool = True,
    registry: Optional[ToolRegistry] = None,
) -> List[Dict[str, Any]]:
    """
    Resolves active gateway tools for the request.
    By default, permanently blocks all built-in core coding tools from Token 0,
    injecting only the discovery gateway tools (search_tools and call_tool).
    Preserves 100% KV cache prefix across all turns and saves ~2,000 to ~2,700 tokens
    of schema overhead on every turn. Discovered tools are invoked via call_tool.
    """
    nested = not is_responses_api
    return [
        format_tool_schema(SEARCH_TOOLS_TOOL, nested=nested),
        format_tool_schema(CALL_TOOL_TOOL, nested=nested),
    ]
