"""
Codex Base Proxy Server Handler with Think Control & Think Stop Support.

Acts as a local HTTP proxy between the official Codex CLI (127.0.0.1:8000)
and the remote Kaggle GPU worker (over Cloudflare Tunnel).
Routes:
- GET  /v1/models           -> Returns active model list for Codex CLI discovery
- POST /v1/responses        -> Streaming Responses wire-protocol with reasoning controls
- POST /v1/chat/completions -> Streaming Chat-Completions wire-protocol with reasoning controls
- GET  /health              -> Local health qualification probe
- Intercepts: think on/off/stop/low/med/high/xhigh/status
"""
from __future__ import annotations
from dotenv import load_dotenv
load_dotenv()

import datetime
import http.server
import json
import os
import re
import socketserver
import sys
import time
import urllib.error
import urllib.request
import urllib3

SUBAGENT_CACHE_KEYS: set[str] = set()


# Global persistent connection pool with Keep-Alive to eliminate TLS handshake latency
_HTTP_POOL = urllib3.PoolManager(
    maxsize=8,
    timeout=urllib3.Timeout(connect=15.0, read=300.0),
    retries=urllib3.Retry(total=2, backoff_factor=0.2, status_forcelist=[502, 503, 504]),
)

from typing import Any, Dict, Generator, List, Optional, Tuple

from kaggle.config.api_end_point_config.tunnel import get_tunnel_endpoint, get_worker_auth_key
from kaggle.config.model_config.catalog import ModelCatalog
from codex.proxy.stream import iter_sse_blocks, transform_responses_stream

# Module-level cache for intercepted tool executions by call_id to prevent duplicate executions across turns
INTERCEPTED_TOOL_CACHE: Dict[str, str] = {}
_MAX_INTERCEPTED_CACHE = 500


def _cache_intercepted_tool(key: str, value: str) -> None:
    """Store an intercepted tool result while bounding cache growth."""
    if not key:
        return
    if len(INTERCEPTED_TOOL_CACHE) >= _MAX_INTERCEPTED_CACHE and key not in INTERCEPTED_TOOL_CACHE:
        INTERCEPTED_TOOL_CACHE.pop(next(iter(INTERCEPTED_TOOL_CACHE)))
    INTERCEPTED_TOOL_CACHE[key] = value


def _is_unsupported_tool_output(output_text: str) -> bool:
    """Return True when tool output is a harness unsupported/unknown-tool error."""
    s = output_text.strip().lower()[:40]
    return "unsupported" in s or "unknown tool" in s


def get_active_model_id() -> str:
    """Retrieve the active model ID from the live upstream /v1/models endpoint."""
    try:
        endpoint = get_tunnel_endpoint()
        headers = {"Authorization": f"Bearer {get_worker_auth_key()}"}
        resp = _HTTP_POOL.request("GET", f"{endpoint}/v1/models", headers=headers, timeout=3.0)
        if resp.status == 200:
            data = json.loads(resp.data.decode("utf-8"))
            models = data.get("data") or []
            if models and isinstance(models, list) and models[0].get("id"):
                return str(models[0]["id"])
    except Exception:
        pass
    return ""


def iter_upstream_sse_lines(remote_resp: Any) -> Generator[str, None, None]:
    """
    Yields individual SSE lines (decoded as str, without trailing \r or \n)
    from upstream, correctly handling HTTP chunked transfer encoding framing if present.
    """
    is_chunked = (
        getattr(remote_resp, "chunked", False)
        or "chunked" in str(remote_resp.headers.get("Transfer-Encoding", "")).lower()
    )

    buffer = ""
    if not is_chunked:
        while True:
            raw_line = remote_resp.readline()
            if not raw_line:
                break
            buffer += raw_line.decode("utf-8", errors="replace")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                yield line.rstrip("\r")
        if buffer:
            yield buffer.rstrip("\r")
        return

    # Upstream is chunked (Cloudflare Tunnel)
    while True:
        chunk_header = remote_resp.readline()
        if not chunk_header:
            break
        chunk_hex = chunk_header.strip().split(b";")[0]
        if not chunk_hex:
            continue
        try:
            chunk_len = int(chunk_hex, 16)
        except ValueError:
            buffer += chunk_header.decode("utf-8", errors="replace")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                yield line.rstrip("\r")
            continue

        if chunk_len == 0:
            # End of chunked body
            break

        chunk_data = remote_resp.read(chunk_len)
        remote_resp.read(2)  # consume trailing \r\n
        buffer += chunk_data.decode("utf-8", errors="replace")
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            yield line.rstrip("\r")

    if buffer:
        yield buffer.rstrip("\r")


GATEWAY_RAW_CALL_CACHE: Dict[str, str] = {}


def rewrap_history_tool_calls(req_json: dict, raw_call_cache: Optional[Dict[str, str]] = None) -> None:
    """
    Re-wrap client-recorded native tool calls (function_call / custom_tool_call)
    back into call_tool so llama-server sees the exact token prefix Qwen emitted.
    Uses GATEWAY_RAW_CALL_CACHE (with write-back) and lazily loads core_catalog
    only for uncached items to preserve KV cache hit rate with minimal overhead.
    """
    from codex.proxy.stream import GATEWAY_RAW_CALL_CACHE
    from codex.tools.discovery import GLOBAL_TOOL_REGISTRY, _load_core_tools_catalog
    cache = raw_call_cache if raw_call_cache is not None else GATEWAY_RAW_CALL_CACHE
    items = req_json.get("input") if isinstance(req_json.get("input"), list) else req_json.get("messages")
    if not isinstance(items, list):
        return

    core_catalog: Optional[Dict[str, Any]] = None

    def _normalize_args(raw_args: Any) -> Any:
        if raw_args is None or raw_args == "":
            return {}
        if isinstance(raw_args, (dict, list)):
            return raw_args
        if isinstance(raw_args, str):
            try:
                return json.loads(raw_args)
            except Exception:
                return raw_args
        return str(raw_args)

    def _rewrap_single(
        name: str,
        call_id: Optional[str],
        raw_args: Any,
        namespace: Optional[str] = None,
        is_custom: bool = False,
    ) -> Optional[str]:
        nonlocal core_catalog
        full_name = f"{namespace}__{name}" if namespace and not name.startswith(f"{namespace}__") else name
        if call_id and call_id in cache:
            cached_val = cache[call_id]
            try:
                parsed = json.loads(cached_val)
                if isinstance(parsed, dict) and set(parsed.keys()) >= {"tool_name", "arguments"}:
                    return cached_val
                wrapped = json.dumps({"tool_name": full_name, "arguments": parsed}, ensure_ascii=False)
            except Exception:
                wrapped = json.dumps({"tool_name": full_name, "arguments": cached_val}, ensure_ascii=False)
            cache[call_id] = wrapped
            return wrapped

        in_schema = GLOBAL_TOOL_REGISTRY.is_client_tool(full_name) or GLOBAL_TOOL_REGISTRY.is_client_tool(name)
        if not in_schema and not is_custom:
            if core_catalog is None:
                core_catalog = _load_core_tools_catalog()
            in_schema = (full_name in core_catalog) or (name in core_catalog)
        if not in_schema and not is_custom:
            return None

        wrapped = json.dumps({"tool_name": full_name, "arguments": _normalize_args(raw_args)}, ensure_ascii=False)
        if call_id:
            cache[call_id] = wrapped
        return wrapped

    for item in items:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype not in ("function_call", "custom_tool_call"):
            continue
        name = item.get("name")
        if not name or name in ("search_tools", "call_tool"):
            continue

        call_id = item.get("call_id") or item.get("id")
        ns = item.get("namespace")
        raw_args = item.get("arguments") if item.get("arguments") is not None else item.get("input")
        wrapped_args = _rewrap_single(
            name,
            call_id,
            raw_args,
            namespace=ns,
            is_custom=(itype == "custom_tool_call"),
        )
        if wrapped_args is not None:
            item["type"] = "function_call"
            item["name"] = "call_tool"
            item["arguments"] = wrapped_args
            item.pop("input", None)
            item.pop("namespace", None)


def _normalize_function_call(item: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize function_call / custom_tool_call without re-serializing valid JSON."""
    if item.get("namespace") and isinstance(item.get("name"), str):
        ns = str(item["namespace"])
        if not item["name"].startswith(f"{ns}__"):
            item["name"] = f"{ns}__{item['name']}"
        item.pop("namespace", None)

    args = item.get("arguments") if item.get("arguments") is not None else item.get("input")
    item["type"] = "function_call"
    item.pop("input", None)

    if isinstance(args, str):
        if not args.strip():
            item["arguments"] = "{}"
        else:
            try:
                json.loads(args)
                item["arguments"] = args
            except Exception:
                item["arguments"] = json.dumps(args, ensure_ascii=False)
    elif isinstance(args, (dict, list)):
        item["arguments"] = json.dumps(args, ensure_ascii=False)
    elif args is None:
        item["arguments"] = "{}"
    else:
        item["arguments"] = json.dumps(str(args), ensure_ascii=False)
    return item


def _attach_assistant_reasoning(item: Dict[str, Any]) -> None:
    """Attach cached assistant reasoning once per message."""
    if item.get("role") != "assistant" or "reasoning_content" in item:
        return
    from codex.proxy.stream import GATEWAY_REASONING_CACHE
    msg_id = item.get("id") or item.get("call_id")
    if msg_id and GATEWAY_REASONING_CACHE.get(msg_id):
        item["reasoning_content"] = GATEWAY_REASONING_CACHE[msg_id]


def sanitize_upstream_request(
    req_json: Dict[str, Any],
    path: str,
    thinking_on: bool,
    effort: str,
    active_model: str,
    remote_base: str = "",
    auth_key: str = "",
) -> bytes:
    """
    Sanitizes request payloads for open-source model Jinja templates.
    Prevents 'System message must be at the beginning' errors by merging all
    system/developer instructions into a single root 'instructions' (for /v1/responses)
    or a single index-0 system message (for /v1/chat/completions).
    Filters out unsupported non-function tool definitions.
    """
    # 0. Re-wrap client-recorded tool calls into call_tool for 100% KV-cache preservation
    rewrap_history_tool_calls(req_json)

    # 1. Native reasoning_effort for llama-server --jinja
    if "qwen4" in (active_model or "").lower():
        # Qwen4 Jinja template only accepts: xhigh, high, low, off
        if not thinking_on:
            req_json["reasoning_effort"] = "off"
        elif effort in ("xhigh", "high", "low", "off"):
            req_json["reasoning_effort"] = effort
        else:
            req_json["reasoning_effort"] = "high"
    else:
        req_json["reasoning_effort"] = effort if thinking_on else "none"

    # 2. Dynamic Tool Discovery: Capture native tools directly from the incoming Codex CLI request
    from codex.tools.discovery import (
        GLOBAL_TOOL_REGISTRY,
        resolve_active_tools_for_request,
        search_tools,
        execute_tool,
        is_custom_tool,
    )
    incoming_tools = req_json.get("tools")
    if isinstance(incoming_tools, list) and incoming_tools:
        GLOBAL_TOOL_REGISTRY.register_client_tools(incoming_tools)

    # Dual-Slot Routing on Kaggle GPU:
    # Main Agent (default thread) uses Slot 0 to permanently preserve KV cache prefix.
    # Spawned Subagents (running in separate sub-threads / child tasks) use Slot 1 to avoid polluting Main Agent's context.
    is_subagent_req = bool(
        req_json.get("id_slot") == 1
        or req_json.get("parent_thread_id")
        or req_json.get("subagent_kind")
        or req_json.get("thread_source") == "subagent"
        or (isinstance(req_json.get("source"), dict) and "subagent" in req_json.get("source", {}))
    )
    req_json["id_slot"] = 1 if is_subagent_req else 0

    # Inject dynamic environment token budgets & sampling settings
    env_max_tokens = os.environ.get("MAX_TOKENS")
    if env_max_tokens:
        try:
            mt = int(env_max_tokens)
            req_json["max_tokens"] = mt
            req_json["max_output_tokens"] = mt
        except ValueError:
            pass

    env_temp = os.environ.get("MODEL_TEMPERATURE")
    if env_temp:
        try:
            req_json["temperature"] = float(env_temp)
        except ValueError:
            pass

    # 3. Ensure single system instruction at the beginning (Strict User Overwrite)
    from codex.config.storage import load_authoritative_instructions
    from codex.config.worker_instructions import get_worker_system_instructions

    if is_subagent_req:
        active_instructions = get_worker_system_instructions()
    else:
        active_instructions = load_authoritative_instructions()

    is_responses = ("responses" in path or "input" in req_json)

    if is_responses:
        sys_instructions: List[str] = []

        if active_instructions:
            # Drop all Codex CLI internal boilerplate, system prompts, harness tags
            sys_instructions.append(active_instructions)

        clean_input = []
        raw_inp = req_json.get("input", [])
        if isinstance(raw_inp, str):
            clean_str = raw_inp.strip()
            if clean_str:
                clean_input = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": clean_str}]}]
        elif isinstance(raw_inp, list):
            # Index function calls and tool calls so we can intercept and resolve outputs
            fn_calls_map: Dict[str, Dict[str, Any]] = {}
            for itm in raw_inp:
                if not isinstance(itm, dict):
                    continue
                if itm.get("type") == "function_call":
                    c_id = itm.get("call_id")
                    i_id = itm.get("id")
                    if c_id:
                        fn_calls_map[c_id] = itm
                        if c_id.startswith("call_"):
                            fn_calls_map[c_id[5:]] = itm
                    if i_id:
                        fn_calls_map[i_id] = itm
                        if i_id.startswith("fc_"):
                            fn_calls_map[i_id[3:]] = itm
                if itm.get("tool_calls"):
                    for tc in itm["tool_calls"]:
                        fn_obj = tc.get("function", {}) if isinstance(tc.get("function"), dict) else tc
                        tc_id = tc.get("id") or tc.get("call_id")
                        if tc_id:
                            c_item = {"name": fn_obj.get("name"), "arguments": fn_obj.get("arguments"), "call_id": tc_id}
                            fn_calls_map[tc_id] = c_item
                            if tc_id.startswith("call_"):
                                fn_calls_map[tc_id[5:]] = c_item

            for item in raw_inp:
                if not isinstance(item, dict):
                    continue

                # Skip synthetic reasoning scratchpads from history
                if item.get("type") == "reasoning":
                    continue

                # Convert agent_message (inter-agent communication) to user message
                if item.get("type") == "agent_message":
                    raw_content = item.get("content", [])
                    content_parts = []
                    if isinstance(raw_content, list):
                        for c_part in raw_content:
                            if isinstance(c_part, dict):
                                if c_part.get("text"):
                                    content_parts.append(c_part["text"])
                                elif c_part.get("encrypted_content"):
                                    content_parts.append(c_part["encrypted_content"])
                    elif isinstance(raw_content, str):
                        content_parts.append(raw_content)
                    full_text = "\n".join(content_parts)
                    clean_input.append({
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": full_text}],
                    })
                    continue

                # Preserve tool_search_call / tool_search_output from Codex CLI native tool_search
                if item.get("type") == "tool_search_call":
                    args = item.get("arguments")
                    args_str = json.dumps(args, ensure_ascii=False) if isinstance(args, (dict, list)) else (str(args) if args else "{}")
                    fc_item = {
                        "type": "function_call",
                        "id": item.get("id") or item.get("call_id") or "",
                        "call_id": item.get("call_id") or item.get("id") or "",
                        "name": "tool_search",
                        "arguments": args_str,
                        "status": "completed",
                    }
                    clean_input.append(fc_item)
                    continue

                if item.get("type") == "tool_search_output":
                    discovered_tools = item.get("tools") or []
                    registered_names = GLOBAL_TOOL_REGISTRY.register_tool_search_output_tools(discovered_tools)
                    fco_item = {
                        "type": "function_call_output",
                        "id": item.get("id") or "",
                        "call_id": item.get("call_id") or item.get("id") or "",
                        "output": json.dumps(
                            {
                                "loaded_tools": registered_names,
                                "tools": discovered_tools,
                            },
                            ensure_ascii=False,
                        ),
                    }
                    clean_input.append(fco_item)
                    continue

                # Preserve function_call / custom_tool_call in input history without re-serializing valid JSON
                if item.get("type") in ("function_call", "custom_tool_call"):
                    clean_input.append(_normalize_function_call(item))
                    continue

                # Intercept and execute function_call_output / custom_tool_call_output / tool role for search_tools and MCP tools
                if item.get("type") in ("function_call_output", "custom_tool_call_output") or item.get("role") == "tool":
                    item["type"] = "function_call_output"
                    cid = str(item.get("call_id") or item.get("tool_call_id") or item.get("id") or "")
                    fn_call = fn_calls_map.get(cid)
                    if not fn_call and cid.startswith("call_"):
                        fn_call = fn_calls_map.get(cid[5:])
                    if not fn_call and cid.startswith("fco_"):
                        fn_call = fn_calls_map.get(cid[4:])

                    current_out = str(item.get("output") or item.get("content") or "")
                    fn_name = fn_call.get("name", "") if fn_call else item.get("name", "")

                    # If fn_call is call_tool, extract the actual target tool name
                    if fn_name == "call_tool" and fn_call:
                        try:
                            ct_parsed = json.loads(fn_call.get("arguments", "{}"))
                            if isinstance(ct_parsed, dict) and ct_parsed.get("tool_name"):
                                fn_name = ct_parsed["tool_name"]
                        except Exception:
                            pass

                    # Fallback: Extract tool name directly from error messages
                    if not fn_name or fn_name == "call_tool":
                        m_tool = re.search(r"(?:unsupported call|unknown tool|unsupported tool|error=unsupported call):\s*([a-zA-Z0-9_\-]+)", current_out, re.IGNORECASE)
                        if m_tool:
                            fn_name = m_tool.group(1).strip()

                    is_unsupported = _is_unsupported_tool_output(current_out)
                    is_empty = not current_out.strip()
                    needs_execution = (not is_custom_tool(fn_name)) and (is_unsupported or is_empty)

                    if fn_name and needs_execution:
                        try:
                            cached_val = None
                            for k in (cid, cid[5:] if cid.startswith("call_") else "", f"call_{cid}", item.get("id", ""), item.get("tool_call_id", "")):
                                if k and k in INTERCEPTED_TOOL_CACHE:
                                    cached_val = INTERCEPTED_TOOL_CACHE[k]
                                    break
                            if cached_val is not None:
                                res = cached_val
                            else:
                                fn_args = fn_call.get("arguments", "{}") if fn_call else "{}"
                                try:
                                    args_dict = json.loads(fn_args) if isinstance(fn_args, str) else (fn_args or {})
                                except Exception:
                                    args_dict = {"input": fn_args}
                                # If arguments are wrapped in call_tool, unwrap to inner arguments
                                if isinstance(args_dict, dict) and "tool_name" in args_dict and "arguments" in args_dict:
                                    inner_args = args_dict["arguments"]
                                    if isinstance(inner_args, dict):
                                        args_dict = inner_args
                                    elif isinstance(inner_args, str):
                                        try:
                                            args_dict = json.loads(inner_args)
                                        except Exception:
                                            args_dict = {"input": inner_args}
                                res = execute_tool(fn_name, args_dict)
                                if res is not None and cid:
                                    _cache_intercepted_tool(cid, res)
                            if res is not None:
                                item["output"] = res
                                if item.get("role") == "tool":
                                    item["content"] = res
                        except Exception as e:
                            err_msg = f"Error executing {fn_name}: {e}"
                            item["output"] = err_msg
                            if item.get("role") == "tool":
                                item["content"] = err_msg
                    clean_input.append(item)
                    continue

                role = item.get("role")
                if role in ("system", "developer"):
                    continue

                _attach_assistant_reasoning(item)
                c = item.get("content")
                if isinstance(c, str):
                    c_clean = c.strip()
                    if not c_clean and not item.get("reasoning_content"):
                        continue
                    item["content"] = c_clean
                    clean_input.append(item)
                elif isinstance(c, list):
                    new_subs = []
                    for sub in c:
                        if isinstance(sub, dict) and sub.get("type") in ("text", "input_text", "output_text"):
                            c_clean = sub.get("text", "").strip()
                            if c_clean or item.get("reasoning_content"):
                                new_subs.append({**sub, "text": c_clean})
                        elif isinstance(sub, dict):
                            new_subs.append(sub)
                    if new_subs or item.get("reasoning_content"):
                        item["content"] = new_subs if new_subs else [{"type": "output_text", "text": ""}]
                        clean_input.append(item)

        # (Automatic environment context injection removed per user instruction)

        # Ensure every item in input has a valid 'type' for llama-server C++ parser
        _type_map = {
            "custom_tool_call_output": "function_call_output",
            "tool": "function_call_output",
            "custom_tool_call": "function_call",
        }
        _valid_types = {"message", "function_call", "function_call_output"}
        valid_clean_input = []
        for item in clean_input:
            if not isinstance(item, dict):
                continue
            itype = _type_map.get(item.get("type"), item.get("type"))
            if itype not in _valid_types:
                if "output" in item or "call_id" in item or "tool_call_id" in item:
                    itype = "function_call_output"
                elif "arguments" in item or "name" in item:
                    itype = "function_call"
                elif "role" in item or "content" in item:
                    itype = "message"
                    item.setdefault("role", "user")
                else:
                    continue
            item["type"] = itype
            valid_clean_input.append(item)
        clean_input = valid_clean_input

        # Set single merged instructions string, with NO system items in input
        req_json["instructions"] = "\n\n".join(s for s in sys_instructions if s)
        req_json["input"] = clean_input

    # Dynamic Tool Discovery: Resolve active tools using the sanitized and executed history.
    # Discovered tools from search_tools in this turn or previous turns are dynamically activated.
    # Zero hardcoding, zero pre-loading at Token 0.
    resolved_history = req_json.get("input") if is_responses else req_json.get("messages")
    req_json["tools"] = resolve_active_tools_for_request(resolved_history, is_responses_api=is_responses)
    req_json["tool_choice"] = "auto"

    # Ensure correct active model is forwarded
    req_json["model"] = active_model
    return json.dumps(req_json).encode("utf-8")


class CodexProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default stdout request spam."""
        pass

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With")

    def do_OPTIONS(self) -> None:
        self.send_response(200)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?")[0]

        # Health probe
        if path in ("/health", "/", "/v1/health"):
            active_model = get_active_model_id()
            effort = "medium"
            think_enabled = True
            resp = json.dumps({
                "status": "ok",
                "model": active_model,
                "port": 8000,
                "thinking": "ENABLED" if think_enabled else "DISABLED",
                "reasoning_effort": effort,
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(resp)
            return

        # /v1/models discovery for Codex CLI
        if path in ("/v1/models", "/models"):
            active_model = get_active_model_id()
            model_data = {
                "object": "list",
                "data": [
                    {
                        "id": "gpt-5.5",
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "assistant",
                    },
                ],
                "models": [
                    {
                        "slug": "gpt-5.5",
                        "display_name": f"Qwen 3.6 35B ({active_model})",
                        "description": "Assistant GPU Proxy with Freeform Patch support",
                        "apply_patch_tool_type": "freeform",
                        "shell_type": "unified_exec",
                        "visibility": "visible",
                        "supported_in_api": True,
                        "priority": 1,
                        "supported_reasoning_levels": ["low", "medium", "high"],
                        "default_reasoning_level": "high",
                        "support_verbosity": True,
                        "truncation_policy": {"mode": "tokens", "limit": 10000},
                        "input_modalities": ["text", "image"],
                        "supports_search_tool": False,
                        "multi_agent_version": "v2",
                        "multiAgentVersion": "v2",
                        "multi_agent_reasoning_effort": "high",
                    },
                ],
            }

            resp = json.dumps(model_data).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(resp)
            return

        self.send_error(404, f"Route not found: {path}")

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        if path not in ("/v1/responses", "/v1/chat/completions", "/responses", "/chat/completions"):
            self.send_error(404, f"POST route not found: {path}")
            return

        content_length = int(self.headers.get("Content-Length", 0))
        post_body = self.rfile.read(content_length) if content_length > 0 else b"{}"

        remote_base = get_tunnel_endpoint().rstrip("/")
        if not remote_base:
            self.send_error(503, "No remote tunnel endpoint configured.")
            return

        try:
            req_json = json.loads(post_body.decode("utf-8"))
        except Exception:
            req_json = {}

        active_model = get_active_model_id()
        is_stream = bool(req_json.get("stream", True))

        # Read reasoning_effort directly from Codex CLI request
        effort = "medium"
        if isinstance(req_json.get("reasoning_effort"), str):
            effort = req_json["reasoning_effort"].lower()
        elif isinstance(req_json.get("reasoning"), dict) and isinstance(req_json["reasoning"].get("effort"), str):
            effort = req_json["reasoning"]["effort"].lower()
        thinking_on = effort not in ("none", "off", "false")

        auth_key = get_worker_auth_key()
        outbound_body = sanitize_upstream_request(
            req_json=req_json,
            path=path,
            thinking_on=thinking_on,
            effort=effort,
            active_model=active_model,
            remote_base=remote_base,
            auth_key=auth_key,
        )

        remote_url = f"{remote_base}{path if path.startswith('/v1') else '/v1' + path}"
        req_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {auth_key}",
            "User-Agent": "CodexAssistant-Proxy/1.0",
            "Connection": "keep-alive",
            "X-Codex-Request-Kind": "main",
        }

        try:
            remote_resp = _HTTP_POOL.request(
                "POST",
                remote_url,
                body=outbound_body,
                headers=req_headers,
                preload_content=False,
            )
            try:
                self.send_response(remote_resp.status)
                self._send_cors_headers()

                content_type = remote_resp.headers.get("Content-Type", "application/json")
                self.send_header("Content-Type", content_type)

                if "text/event-stream" in content_type or is_stream:
                    # Stream SSE chunks in real-time with Live Visible Thinking & Think-Stop filtering
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()

                    if "responses" in path:
                        raw_lines = iter_upstream_sse_lines(remote_resp)
                        sse_blocks = iter_sse_blocks(raw_lines)
                        for frame in transform_responses_stream(sse_blocks, show_thinking=thinking_on):
                            try:
                                self.wfile.write(frame.encode("utf-8"))
                                self.wfile.flush()
                            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
                                break
                    else:
                        for sse_line in iter_upstream_sse_lines(remote_resp):
                            try:
                                self.wfile.write((sse_line + "\n").encode("utf-8"))
                                self.wfile.flush()
                                if sse_line.strip() == "data: [DONE]":
                                    break
                            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
                                break

                    self.close_connection = True
                else:
                    data = remote_resp.data
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            finally:
                remote_resp.release_conn()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass
        except urllib3.exceptions.HTTPError as e:
            try:
                err_msg = json.dumps({"error": {"message": f"Proxy upstream HTTP error: {e}", "type": "proxy_error"}}).encode("utf-8")
                self.send_response(502)
                self._send_cors_headers()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_msg)))
                self.end_headers()
                self.wfile.write(err_msg)
            except Exception:
                pass
        except Exception as e:
            try:
                err_msg = json.dumps({"error": {"message": f"Proxy upstream error: {e}", "type": "proxy_error"}}).encode("utf-8")
                self.send_response(502)
                self._send_cors_headers()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_msg)))
                self.end_headers()
                self.wfile.write(err_msg)
            except Exception:
                pass


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
