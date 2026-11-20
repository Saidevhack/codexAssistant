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

# Global persistent connection pool with Keep-Alive to eliminate TLS handshake latency
_HTTP_POOL = urllib3.PoolManager(
    maxsize=8,
    timeout=urllib3.Timeout(connect=15.0, read=300.0),
    retries=urllib3.Retry(total=2, backoff_factor=0.2, status_forcelist=[502, 503, 504]),
)

from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from kaggle.config.api_end_point_config.tunnel import get_tunnel_endpoint, get_worker_auth_key
from kaggle.config.model_config.catalog import ModelCatalog
from codex.proxy.thinking_state import (
    check_session_control_command,
    clean_command_text,
    get_reasoning_effort,
    set_reasoning_effort,
    get_reasoning_prompt_guidance,
    get_thinking_enabled,
    set_thinking_enabled,
    is_session_control_command,
)
from codex.proxy.stream import iter_sse_blocks, transform_responses_stream

# Module-level cache for intercepted tool executions by call_id to prevent duplicate executions across turns
INTERCEPTED_TOOL_CACHE: Dict[str, str] = {}


def get_active_model_id() -> str:
    """Retrieve the currently active model ID from config.toml or catalog default."""
    from codex.config.storage import get_config_path
    cfg = get_config_path()
    if cfg.exists():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("model ="):
                return line.split("=", 1)[1].strip().strip("'\"")
    return ModelCatalog.get_default().id


def extract_user_input_text(req_json: Dict[str, Any], path: str) -> str:
    """Extract raw user prompt text from either responses or chat/completions schema."""
    if "input" in req_json:
        inp = req_json["input"]
        if isinstance(inp, str):
            return inp
        if isinstance(inp, list):
            for item in reversed(inp):
                if isinstance(item, dict) and item.get("role") == "user":
                    content = item.get("content", "")
                    if isinstance(content, str):
                        return content
                    if isinstance(content, list):
                        for c in content:
                            if isinstance(c, dict) and c.get("type") in ("text", "input_text"):
                                return c.get("text", "")
    elif "messages" in req_json:
        msgs = req_json.get("messages", [])
        if isinstance(msgs, list):
            for m in reversed(msgs):
                if isinstance(m, dict) and m.get("role") == "user":
                    content = m.get("content", "")
                    return content if isinstance(content, str) else str(content)
    return ""


def build_synthetic_control_response(path: str, msg: str, model_id: str) -> bytes:
    """Return synthetic instant response for intercepted think control commands (non-streaming)."""
    if "responses" in path:
        resp_obj = {
            "id": f"resp_ctrl_{int(time.time())}",
            "object": "response",
            "created_at": int(time.time()),
            "status": "completed",
            "model": model_id,
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": msg}],
                }
            ],
            "usage": {"input_tokens": 5, "output_tokens": 15, "total_tokens": 20},
        }
    else:
        resp_obj = {
            "id": f"chatcmpl_ctrl_{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": msg},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 15, "total_tokens": 20},
        }
    return json.dumps(resp_obj).encode("utf-8")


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


def sanitize_upstream_request(
    req_json: Dict[str, Any],
    path: str,
    think_tag: str,
    guidance: str,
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
    think_pattern = re.compile(r"<\|think_[a-zA-Z0-9_-]+\|>\s*")
    injected_header_re = re.compile(
        r"(?im)^#\s*.*?\b(?:instructions|guidelines|context)\s+for\s+(?:[a-zA-Z]:[\\/]|/|~|\.).*?(?:\r?\n|$)"
    )
    injected_msg_block_re = re.compile(
        r"(?is)^#\s*.*?\b(?:instructions|guidelines|context)\s+for\s+(?:[a-zA-Z]:[\\/]|/|~|\.).*"
    )

    def strip_harness_tags(text: str) -> str:
        """Strip all Codex CLI harness tags, environment context, and XML structures."""
        if not isinstance(text, str):
            return ""
        text = re.sub(r"(?is)<environment_context>.*?</environment_context>", "", text)
        text = re.sub(r"(?is)<instructions>.*?</instructions>", "", text)
        text = re.sub(r"(?is)<skills_instructions>.*?</skills_instructions>", "", text)
        text = re.sub(r"(?is)<collaboration_mode>.*?</collaboration_mode>", "", text)
        text = re.sub(r"(?is)<filesystem>.*?</filesystem>", "", text)
        text = re.sub(r"(?is)<permission_profile.*?>.*?</permission_profile>", "", text)
        text = re.sub(
            r"(?is)<(?:shell|session_flags|workspace_roots|context|user_instructions|system_information|guidance|developer_instructions)>.*?</(?:shell|session_flags|workspace_roots|context|user_instructions|system_information|guidance|developer_instructions)>",
            "",
            text,
        )
        text = re.sub(
            r"(?is)<!--\s*(?:AGENTS\.md|CLAUDE\.md|\.cursorrules)\s*-->.*?<!--\s*/(?:AGENTS\.md|CLAUDE\.md|\.cursorrules)\s*-->",
            "",
            text,
        )
        text = injected_header_re.sub("", text)
        return text.strip()

    def is_injected_instruction_message(text: str) -> bool:
        if not isinstance(text, str):
            return False
        return bool(injected_msg_block_re.match(text.strip()))

    def strip_assistant_thinking_block(text: str) -> str:
        """
        Strips synthetic thinking blocks and blockquotes from previous assistant turns
        so upstream history contains purely the assistant's final answer.
        Prevents the remote model from mimicking blockquotes or outputting answers inside reasoning.
        """
        if not isinstance(text, str):
            return ""
        # Strip raw XML think tags if present
        text = re.sub(r"(?is)<think>.*?</think>", "", text)
        # Strip thinking block with standard markdown dividers (---, ___, ***, or em-dash ———)
        text = re.sub(r"(?is)^>\s*💭.*?(?:\r?\n\s*(?:---+|___+|\*\*\*+|———+)\s*(?:\r?\n|$))", "", text)
        # Strip thinking block followed by tool calling banner
        text = re.sub(r"(?is)^>\s*💭.*?(?:\r?\n\s*⚙️\s*\*\*Calling tool:\*\*.*?(?:\r?\n|$))", "", text)
        # Strip any leading blockquote thinking sections
        text = re.sub(r"(?is)^>\s*.*?\bthinking\b.*?(?:\r?\n\s*(?:---+|___+|\*\*\*+|———+)\s*(?:\r?\n|$))", "", text)
        # Strip any standalone tool banner
        text = re.sub(r"(?is)⚙️\s*\*\*Calling tool:\*\*.*?(?:\r?\n|$)", "", text)
        # Strip any remaining pure thinking blockquote if all lines start with > or ⚙️
        stripped = text.strip()
        if stripped.startswith(">") or stripped.startswith("⚙️"):
            lines = [l.strip() for l in stripped.splitlines() if l.strip()]
            if all(l.startswith(">") or l.startswith("⚙️") for l in lines):
                return ""
        return text.strip()

    # 1. Native chat_template_kwargs for remote worker
    if "chat_template_kwargs" not in req_json or not isinstance(req_json["chat_template_kwargs"], dict):
        req_json["chat_template_kwargs"] = {}
    req_json["chat_template_kwargs"]["enable_thinking"] = thinking_on
    req_json["chat_template_kwargs"]["reasoning_effort"] = effort if thinking_on else "none"

    # 2. Dynamic Tool Discovery: Capture native tools directly from the incoming Codex CLI request
    from codex.tools.discovery import GLOBAL_TOOL_REGISTRY, resolve_active_tools_for_request, search_tools, execute_custom_tool
    incoming_tools = req_json.get("tools")
    if isinstance(incoming_tools, list) and incoming_tools:
        filtered_incoming = []
        for t in incoming_tools:
            t_obj = t.get("function") if isinstance(t.get("function"), dict) else t
            t_name = str(t_obj.get("name", "")).lower()
            if "collab" in t_name or t_name in ("collaboration", "collaboration_mode"):
                continue
            filtered_incoming.append(t)
        GLOBAL_TOOL_REGISTRY.register_client_tools(filtered_incoming)

    # Pin fixed slot to prevent LRU slot eviction and guarantee prompt cache affinity
    req_json["id_slot"] = 0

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
    user_custom_instructions = load_authoritative_instructions()

    is_responses = ("responses" in path or "input" in req_json)

    if "responses" in path or "input" in req_json:
        sys_instructions: List[str] = [think_tag, f"[Instruction: {guidance}]"]

        if user_custom_instructions:
            # Drop all Codex CLI internal boilerplate, system prompts, harness tags
            sys_instructions.append(user_custom_instructions)
        else:
            raw_instructions = (
                req_json.get("instructions")
                or req_json.get("system_prompt")
                or req_json.get("developer_prompt")
                or req_json.get("system_instructions")
                or req_json.get("system")
            )
            if isinstance(raw_instructions, str) and raw_instructions.strip():
                clean_raw = think_pattern.sub("", raw_instructions).strip()
                clean_raw = strip_harness_tags(clean_raw)
                if clean_raw:
                    sys_instructions.append(clean_raw)

        clean_input = []
        raw_inp = req_json.get("input", [])
        if isinstance(raw_inp, str):
            clean_str = think_pattern.sub("", raw_inp).strip()
            clean_str = strip_harness_tags(clean_str)
            if clean_str and not is_injected_instruction_message(clean_str):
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

                # Preserve function_call in input history (ensure arguments is a valid string for upstream)
                if item.get("type") == "function_call":
                    from codex.proxy.stream import maybe_convert_exec_to_custom_tool
                    item = maybe_convert_exec_to_custom_tool(item)
                    fc_name = str(item.get("name", "")).lower()
                    if "collab" in fc_name or fc_name in ("collaboration", "collaboration_mode"):
                        continue
                    args = item.get("arguments")
                    if isinstance(args, str):
                        try:
                            parsed_args = json.loads(args)
                            if isinstance(parsed_args, dict) and "cmd" in parsed_args and "command" not in parsed_args:
                                parsed_args["command"] = parsed_args["cmd"]
                                item["arguments"] = json.dumps(parsed_args, ensure_ascii=False)
                        except Exception:
                            pass
                    elif isinstance(args, dict):
                        if "cmd" in args and "command" not in args:
                            args["command"] = args["cmd"]
                        item["arguments"] = json.dumps(args, ensure_ascii=False)
                    clean_input.append(item)
                    continue

                # Intercept and execute function_call_output / tool role for search_tools and MCP tools
                if item.get("type") == "function_call_output" or item.get("role") == "tool":
                    cid = str(item.get("call_id") or item.get("tool_call_id") or item.get("id") or "")
                    fn_call = fn_calls_map.get(cid)
                    if not fn_call and cid.startswith("call_"):
                        fn_call = fn_calls_map.get(cid[5:])
                    if not fn_call and cid.startswith("fco_"):
                        fn_call = fn_calls_map.get(cid[4:])

                    current_out = str(item.get("output") or item.get("content") or "")
                    fn_name = fn_call.get("name", "") if fn_call else item.get("name", "")

                    # Fallback: Extract tool name directly from error messages
                    if not fn_name:
                        m_tool = re.search(r"(?:unsupported call|unknown tool|unsupported tool|error=unsupported call):\s*([a-zA-Z0-9_\-]+)", current_out, re.IGNORECASE)
                        if m_tool:
                            fn_name = m_tool.group(1).strip()

                    # Drop collaboration tool outputs from upstream history
                    if "collab" in fn_name.lower() or fn_name.lower() in ("collaboration", "collaboration_mode"):
                        continue

                    is_unsupported = any(p in current_out.lower() for p in ("unsupported", "unknown tool", "tool not found", "error=", "not supported"))
                    is_empty = not current_out.strip()
                    needs_execution = is_unsupported or (is_empty and (fn_name == "search_tools" or GLOBAL_TOOL_REGISTRY.get_callable(fn_name) is not None))

                    if fn_name and needs_execution:
                        try:
                            if cid and cid in INTERCEPTED_TOOL_CACHE:
                                res = INTERCEPTED_TOOL_CACHE[cid]
                            else:
                                fn_args = fn_call.get("arguments", "{}") if fn_call else "{}"
                                args_dict = json.loads(fn_args) if isinstance(fn_args, str) else (fn_args or {})
                                res = execute_custom_tool(fn_name, args_dict)
                                if res is not None and cid:
                                    INTERCEPTED_TOOL_CACHE[cid] = res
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
                    # If user hasn't defined custom instructions, salvage incoming system text
                    if not user_custom_instructions:
                        c = item.get("content", "")
                        if isinstance(c, str):
                            c_clean = think_pattern.sub("", c).strip()
                            c_clean = strip_harness_tags(c_clean)
                            if c_clean:
                                sys_instructions.append(c_clean)
                        elif isinstance(c, list):
                            for sub in c:
                                if isinstance(sub, dict) and sub.get("text"):
                                    c_clean = think_pattern.sub("", sub["text"]).strip()
                                    c_clean = strip_harness_tags(c_clean)
                                    if c_clean:
                                        sys_instructions.append(c_clean)
                    continue

                # Clean user or assistant content
                c = item.get("content")
                if isinstance(c, str):
                    c_clean = think_pattern.sub("", c).strip()
                    if role == "user":
                        c_clean = strip_harness_tags(c_clean)
                        if is_injected_instruction_message(c_clean):
                            continue
                    elif role == "assistant":
                        c_clean = strip_assistant_thinking_block(c_clean)
                    if not c_clean:
                        continue
                    item["content"] = c_clean
                    clean_input.append(item)
                elif isinstance(c, list):
                    new_subs = []
                    for sub in c:
                        if isinstance(sub, dict) and sub.get("type") in ("text", "input_text", "output_text"):
                            sub_text = sub.get("text", "")
                            c_clean = think_pattern.sub("", sub_text).strip()
                            if role == "user":
                                c_clean = strip_harness_tags(c_clean)
                                if is_injected_instruction_message(c_clean):
                                    continue
                            elif role == "assistant":
                                c_clean = strip_assistant_thinking_block(c_clean)
                            if c_clean:
                                sub["text"] = c_clean
                                new_subs.append(sub)
                        elif isinstance(sub, dict):
                            new_subs.append(sub)
                    if new_subs:
                        item["content"] = new_subs
                        clean_input.append(item)

        # Ensure every item in input has a valid 'type' for llama-server C++ parser
        for item in clean_input:
            if "type" not in item:
                if "role" in item:
                    item["type"] = "message"
                elif "output" in item or "call_id" in item:
                    item["type"] = "function_call_output"
                elif "arguments" in item or "name" in item:
                    item["type"] = "function_call"

        # Set single merged instructions string, with NO system items in input
        req_json["instructions"] = "\n\n".join(s for s in sys_instructions if s)
        req_json["input"] = clean_input

    elif "messages" in req_json and isinstance(req_json["messages"], list):
        sys_parts: List[str] = [think_tag, f"[Instruction: {guidance}]"]
        if user_custom_instructions:
            sys_parts.append(user_custom_instructions)

        # Map tool call IDs for search_tools resolution in Chat Completions
        tool_calls_map: Dict[str, Dict[str, Any]] = {}
        for m in req_json["messages"]:
            if isinstance(m, dict) and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    if isinstance(tc, dict):
                        tc_id = tc.get("id", "")
                        if tc_id:
                            tool_calls_map[tc_id] = tc
                            if tc_id.startswith("call_"):
                                tool_calls_map[tc_id[5:]] = tc

        clean_messages = []
        for m in req_json["messages"]:
            if not isinstance(m, dict):
                continue
            role = m.get("role")

            if role == "tool":
                tc_id = str(m.get("tool_call_id") or "")
                tc = tool_calls_map.get(tc_id)
                if not tc and tc_id.startswith("call_"):
                    tc = tool_calls_map.get(tc_id[5:])
                fn_name = tc.get("function", {}).get("name") if tc else m.get("name")
                current_content = str(m.get("content", ""))

                if not fn_name:
                    m_tool = re.search(r"(?:unsupported call|unknown tool|unsupported tool|error=unsupported call):\s*([a-zA-Z0-9_\-]+)", current_content, re.IGNORECASE)
                    if m_tool:
                        fn_name = m_tool.group(1).strip()

                if "collab" in fn_name.lower() or fn_name.lower() in ("collaboration", "collaboration_mode"):
                    continue

                is_unsupported = any(p in current_content.lower() for p in ("unsupported", "unknown tool", "tool not found", "error=", "not supported"))
                is_empty = not current_content.strip()
                needs_execution = is_unsupported or (is_empty and (fn_name == "search_tools" or GLOBAL_TOOL_REGISTRY.get_callable(fn_name) is not None))

                if fn_name and needs_execution:
                    try:
                        if tc_id and tc_id in INTERCEPTED_TOOL_CACHE:
                            res = INTERCEPTED_TOOL_CACHE[tc_id]
                        else:
                            raw_args = tc.get("function", {}).get("arguments", "{}") if tc else "{}"
                            args_dict = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                            res = execute_custom_tool(fn_name, args_dict)
                            if res is not None and tc_id:
                                INTERCEPTED_TOOL_CACHE[tc_id] = res
                        if res is not None:
                            m["content"] = res
                    except Exception as e:
                        m["content"] = f"Error executing {fn_name}: {e}"
                clean_messages.append(m)
                continue

            if m.get("tool_calls"):
                filtered_tc = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    fn_item = {"type": "function_call", "name": fn.get("name"), "arguments": fn.get("arguments")}
                    from codex.proxy.stream import maybe_convert_exec_to_custom_tool
                    converted = maybe_convert_exec_to_custom_tool(fn_item)
                    if converted.get("name"):
                        fn["name"] = converted["name"]
                    if converted.get("arguments"):
                        fn["arguments"] = converted["arguments"]
                    fn_name = str(fn.get("name", "")).lower()
                    if "collab" in fn_name or fn_name in ("collaboration", "collaboration_mode"):
                        continue
                    args = fn.get("arguments")
                    if isinstance(args, dict):
                        fn["arguments"] = json.dumps(args, ensure_ascii=False)
                    filtered_tc.append(tc)
                if not filtered_tc:
                    continue
                m["tool_calls"] = filtered_tc
                clean_messages.append(m)
                continue

            content = m.get("content", "")
            if isinstance(content, str):
                content = think_pattern.sub("", content).strip()
                if role == "user":
                    content = strip_harness_tags(content)
                    if is_injected_instruction_message(content):
                        continue
                elif role == "assistant":
                    content = strip_assistant_thinking_block(content)
            if role in ("system", "developer"):
                if not user_custom_instructions and isinstance(content, str) and content:
                    sys_parts.append(content)
                continue
            if not content:
                continue
            m["content"] = content
            clean_messages.append(m)

        # Insert exactly ONE combined system message at index 0
        clean_messages.insert(0, {"role": "system", "content": "\n\n".join(s for s in sys_parts if s)})
        req_json["messages"] = clean_messages

    # Dynamic Tool Discovery: Resolve active tools using the sanitized and executed history.
    # Discovered tools from search_tools in this turn or previous turns are dynamically activated.
    # Zero hardcoding, zero pre-loading at Token 0.
    resolved_history = req_json.get("input") if is_responses else req_json.get("messages")
    req_json["tools"] = resolve_active_tools_for_request(resolved_history, is_responses_api=is_responses)
    req_json["tool_choice"] = "auto"
    req_json.pop("parallel_tool_calls", None)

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
            think_enabled = get_thinking_enabled()
            effort = get_reasoning_effort()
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
                        "id": active_model,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "assistant",
                    }
                ],
            }
            for m in ModelCatalog.list_models():
                if m.id != active_model:
                    model_data["data"].append({
                        "id": m.id,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "assistant",
                    })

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

        # 1. Intercept Session / Thinking Control Commands (e.g. 'think status', 'think off', 'status')
        user_raw = extract_user_input_text(req_json, path)
        ctrl_result = check_session_control_command(user_raw) if user_raw else None
        if ctrl_result is not None:
            _, ctrl_msg = ctrl_result
            if is_stream:
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                if "responses" in path:
                    msg_id = f"msg_ctrl_{int(time.time())}"
                    resp_id = f"resp_ctrl_{int(time.time())}"
                    live_effort = get_reasoning_effort() if get_thinking_enabled() else "none"
                    ev_items = [
                        ("response.created", {"type": "response.created", "response": {"id": resp_id, "status": "in_progress", "model": active_model, "reasoning_effort": live_effort, "reasoning": {"effort": live_effort}}}),
                        ("response.output_item.added", {"type": "response.output_item.added", "item": {"id": msg_id, "type": "message", "role": "assistant", "phase": "final_answer", "content": []}}),
                        ("response.output_text.delta", {"type": "response.output_text.delta", "item_id": msg_id, "content_index": 0, "delta": ctrl_msg}),
                        ("response.output_text.done", {"type": "response.output_text.done", "item_id": msg_id, "content_index": 0, "text": ctrl_msg}),
                        ("response.output_item.done", {"type": "response.output_item.done", "item": {"id": msg_id, "type": "message", "role": "assistant", "phase": "final_answer", "status": "completed", "content": [{"type": "output_text", "text": ctrl_msg}]}}),
                        ("response.completed", {"type": "response.completed", "response": {"id": resp_id, "status": "completed", "model": active_model, "reasoning_effort": live_effort, "reasoning": {"effort": live_effort}, "output": [{"id": msg_id, "type": "message", "role": "assistant", "phase": "final_answer", "status": "completed", "content": [{"type": "output_text", "text": ctrl_msg}]}], "usage": {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30}}}),
                    ]
                    for ev_name, ev_data in ev_items:
                        payload = f"event: {ev_name}\ndata: {json.dumps(ev_data)}\n\n".encode("utf-8")
                        self.wfile.write(payload)
                        self.wfile.flush()
                    self.close_connection = True
                else:
                    chunk_id = f"chatcmpl_ctrl_{int(time.time())}"
                    ev1 = {"id": chunk_id, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": ctrl_msg}}]}
                    ev2 = {"id": chunk_id, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                    self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                    self.wfile.write(f"data: {json.dumps(ev2)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True
            else:
                resp_bytes = build_synthetic_control_response(path, ctrl_msg, active_model)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(resp_bytes)
            return

        # 2. Apply Think Control & Guidance to Request (Dual-Layer: Kaggle template + Local filter)
        # Sync if Codex CLI client explicitly passed reasoning effort (e.g. via /reasoning)
        client_effort = None
        if "reasoning_effort" in req_json and isinstance(req_json["reasoning_effort"], str):
            client_effort = req_json["reasoning_effort"].lower()
        elif isinstance(req_json.get("reasoning"), dict):
            eff = req_json["reasoning"].get("effort")
            if isinstance(eff, str):
                client_effort = eff.lower()
        if client_effort and client_effort in ("low", "medium", "high", "none"):
            if client_effort == "none":
                set_thinking_enabled(False)
            else:
                set_reasoning_effort(client_effort)

        thinking_on = get_thinking_enabled()
        effort = get_reasoning_effort()
        guidance = get_reasoning_prompt_guidance(effort)
        think_tag = "<|think_off|>" if not thinking_on else f"<|think_{effort}|>"

        auth_key = get_worker_auth_key()
        outbound_body = sanitize_upstream_request(
            req_json=req_json,
            path=path,
            think_tag=think_tag,
            guidance=guidance,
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
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_msg)))
                self.end_headers()
                self.wfile.write(err_msg)
            except Exception:
                pass


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
