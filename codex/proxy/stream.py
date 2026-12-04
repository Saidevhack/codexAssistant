"""
SSE streaming transformations and thinking synthesis for Codex Assistant.
Converts upstream Qwen reasoning deltas into visible inline thinking blockquotes
in the official OpenAI Codex CLI terminal, and supports instant Think-Stop suppression.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, Generator, List, Optional, Tuple


def extract_leaked_tools(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Extracts embedded tool calls (<tool_call>...</tool_call>) from raw model text output,
    supporting both Qwen XML format (<function=name><parameter=key>val</parameter></function>)
    and standard JSON format ({"name": ..., "arguments": ...}).
    Returns: (clean_text, [(tool_name, args_json_string), ...])
    """
    if not text or not isinstance(text, str):
        return text or "", []

    extracted_tools: List[Tuple[str, str]] = []

    # 1. Regex to match <tool_call> ... </tool_call>
    tool_call_pattern = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)

    for match in tool_call_pattern.finditer(text):
        inner = match.group(1).strip()
        # Case A: XML format (<function=name>...)
        fn_match = re.search(r"<function=([a-zA-Z0-9_\-]+)>\s*(.*?)\s*</function>", inner, re.DOTALL | re.IGNORECASE)
        if fn_match:
            fn_name = fn_match.group(1).strip()
            params_body = fn_match.group(2)
            param_dict = {}
            for p_match in re.finditer(r"<parameter=([a-zA-Z0-9_\-]+)>\s*(.*?)\s*</parameter>", params_body, re.DOTALL | re.IGNORECASE):
                p_key = p_match.group(1).strip()
                p_val = p_match.group(2).strip()
                param_dict[p_key] = p_val
            extracted_tools.append((fn_name, sanitize_json_arguments(json.dumps(param_dict, ensure_ascii=False))))
            continue

        # Case B: JSON format inside <tool_call>
        try:
            parsed = json.loads(inner)
            if isinstance(parsed, dict) and "name" in parsed:
                fn_name = parsed["name"]
                fn_args = parsed.get("arguments", {})
                args_str = json.dumps(fn_args, ensure_ascii=False) if isinstance(fn_args, dict) else str(fn_args)
                extracted_tools.append((fn_name, sanitize_json_arguments(args_str)))
        except Exception:
            pass

    clean_text = tool_call_pattern.sub("", text).strip()
    return clean_text, extracted_tools


def _clean_argument_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sanitizes dictionary arguments before passing to Codex CLI's Rust parser:
    1. Expands dynamic user home (~) and environment variables ($env:VAR, %VAR%, $VAR).
    2. Validates that workdir exists on disk; drops non-existent or invalid paths
       so Codex CLI falls back safely to its turn cwd, preventing Win32 error 267
       ('Failed to create unified exec process: The directory name is invalid').
    """
    cleaned = dict(d)
    if "workdir" in cleaned:
        val = cleaned["workdir"]
        if not isinstance(val, str) or not val.strip():
            cleaned.pop("workdir", None)
        else:
            raw_val = val.strip()
            # Dynamically resolve environment variables (e.g. $env:USERPROFILE, %USERPROFILE%, $HOME)
            expanded = raw_val
            if "$env:" in expanded.lower():
                expanded = re.sub(
                    r"(?i)\$env:([a-zA-Z0-9_]+)",
                    lambda m: os.environ.get(m.group(1), ""),
                    expanded,
                )
            expanded = os.path.expanduser(os.path.expandvars(expanded))

            # Verify if the expanded path is an existing directory
            if os.path.isdir(expanded):
                cleaned["workdir"] = os.path.abspath(expanded)
            else:
                # Try resolving relative to current working directory
                abs_rel = os.path.abspath(os.path.join(os.getcwd(), expanded))
                if os.path.isdir(abs_rel):
                    cleaned["workdir"] = abs_rel
                else:
                    # Non-existent directory: dropping workdir prevents Codex CLI process creation
                    # from crashing with: "Failed to create unified exec process: The directory name is invalid. (os error 267)"
                    cleaned.pop("workdir", None)
    return cleaned


def sanitize_json_arguments(raw_args: Any) -> str:
    """
    Deduplicate and sanitize JSON arguments to ensure Rust serde_json in Codex CLI
    never crashes on duplicate keys emitted by upstream LLMs (e.g. duplicate workdir),
    and validates/expands workdir paths dynamically.
    """
    if not isinstance(raw_args, str):
        if isinstance(raw_args, dict):
            return json.dumps(_clean_argument_dict(raw_args), ensure_ascii=False)
        return "{}"
    trimmed = raw_args.strip()
    if not trimmed:
        return "{}"
    try:
        parsed = json.loads(trimmed)
        if isinstance(parsed, dict):
            cleaned = _clean_argument_dict(parsed)
            return json.dumps(cleaned, ensure_ascii=False)
        return trimmed
    except Exception:
        # Recover first valid JSON object when upstream leaks trailing </tool_call> tags
        # or drops a closing '}' at the end of nested call_tool arguments.
        try:
            start = trimmed.find("{")
            if start != -1:
                candidate = trimmed[start:]
                try:
                    parsed, _ = json.JSONDecoder().raw_decode(candidate)
                except Exception:
                    depth = 0
                    in_str = False
                    esc = False
                    for ch in candidate:
                        if esc:
                            esc = False
                        elif ch == "\\" and in_str:
                            esc = True
                        elif ch == '"':
                            in_str = not in_str
                        elif not in_str:
                            if ch == "{":
                                depth += 1
                            elif ch == "}":
                                depth = max(0, depth - 1)
                    if 0 < depth <= 3:
                        parsed, _ = json.JSONDecoder().raw_decode(candidate + ("}" * depth))
                    else:
                        parsed = None
                if isinstance(parsed, dict):
                    cleaned = _clean_argument_dict(parsed)
                    return json.dumps(cleaned, ensure_ascii=False)
        except Exception:
            pass
        return trimmed


# ---------------------------------------------------------------------------
# Custom tool detection and conversion helpers
# ---------------------------------------------------------------------------

_CUSTOM_TOOLS_CACHE: Optional[set] = None


def is_custom_tool(name: Any) -> bool:
    """
    Check if a tool is a wire-level custom tool in Codex CLI.
    Delegates to codex.tools.discovery.is_custom_tool for dynamic discovery
    across registry, catalogs, and schemas.
    """
    try:
        from codex.tools.discovery import is_custom_tool as _disc_is_custom_tool
        return _disc_is_custom_tool(name)
    except Exception:
        return name in ("exec", "apply_patch")


def normalize_patch_text(patch: str) -> str:
    """Pass-through for raw patch text directly without modification."""
    return patch


def extract_raw_patch(arguments: Any) -> str:
    """
    Extract raw unescaped patch text from upstream arguments (string, dict, or JSON).
    Validates *** Begin Patch and *** End Patch markers, auto-appends *** End Patch if omitted.
    Preserves exact indentation, hunks, and trailing newlines.
    """
    if isinstance(arguments, dict):
        if "tool_name" in arguments and "arguments" in arguments:
            return extract_raw_patch(arguments["arguments"])
        if "input" in arguments:
            patch = arguments["input"]
        elif "patch" in arguments:
            patch = arguments["patch"]
        elif "arguments" in arguments:
            return extract_raw_patch(arguments["arguments"])
        else:
            found_patch = None
            for val in arguments.values():
                if isinstance(val, str) and ("*** Begin Patch" in val or "*** Add File:" in val or "*** Update File:" in val):
                    found_patch = val
                    break
                elif isinstance(val, dict):
                    try:
                        return extract_raw_patch(val)
                    except Exception:
                        pass
            if found_patch is not None:
                patch = found_patch
            else:
                raise ValueError("Unsupported patch arguments: missing 'input' or 'patch' key")
    elif isinstance(arguments, str):
        trimmed = arguments.strip()
        if trimmed.startswith("{") and trimmed.endswith("}"):
            try:
                parsed = json.loads(trimmed)
                if isinstance(parsed, dict):
                    return extract_raw_patch(parsed)
            except Exception:
                pass
        if (trimmed.startswith('"') and trimmed.endswith('"')) or (trimmed.startswith("'") and trimmed.endswith("'")):
            try:
                parsed = json.loads(trimmed)
                if isinstance(parsed, str):
                    return extract_raw_patch(parsed)
            except Exception:
                trimmed = trimmed[1:-1]
        if "\\n" in trimmed and "\n" not in trimmed:
            trimmed = trimmed.replace("\\n", "\n")
        patch = trimmed
    else:
        raise ValueError("Unsupported patch arguments: expected str or dict")

    if not isinstance(patch, str):
        raise ValueError("Patch input must be a string")

    if "\\n" in patch and "\n" not in patch:
        patch = patch.replace("\\n", "\n")

    # Clean leading whitespace/newlines before *** Begin Patch if any
    start_idx = patch.find("*** Begin Patch")
    if start_idx == -1:
        first_marker = -1
        for marker in ("*** Add File:", "*** Update File:", "*** Delete File:"):
            m_idx = patch.find(marker)
            if m_idx != -1 and (first_marker == -1 or m_idx < first_marker):
                first_marker = m_idx
        if first_marker != -1:
            patch = "*** Begin Patch\n" + patch[first_marker:]
        else:
            raise ValueError("Invalid patch start marker: must contain '*** Begin Patch'")
    else:
        patch = patch[start_idx:]

    end_idx = patch.rfind("*** End Patch")
    if end_idx == -1:
        if not patch.endswith("\n"):
            patch += "\n"
        patch += "*** End Patch\n"
    else:
        after_end = patch[end_idx + len("*** End Patch"):]
        patch = patch[:end_idx + len("*** End Patch")] + (after_end if after_end.endswith("\n") else "\n")
    return normalize_patch_text(patch)


def extract_raw_custom_tool_input(name: str, arguments: Any) -> str:
    """
    Extract raw unescaped input for any custom tool (apply_patch, exec, or arbitrary custom grammar tools).
    For apply_patch, delegates to extract_raw_patch to validate markers.
    For other custom tools, extracts raw string or unwraps dict/json.
    """
    if name == "apply_patch":
        return extract_raw_patch(arguments)

    if isinstance(arguments, dict):
        if "tool_name" in arguments and "arguments" in arguments:
            return extract_raw_custom_tool_input(name, arguments["arguments"])
        if "input" in arguments and isinstance(arguments["input"], str):
            return arguments["input"]
        if "code" in arguments and isinstance(arguments["code"], str):
            return arguments["code"]
        if "script" in arguments and isinstance(arguments["script"], str):
            return arguments["script"]
        if "command" in arguments and isinstance(arguments["command"], str):
            return arguments["command"]
        if "arguments" in arguments:
            return extract_raw_custom_tool_input(name, arguments["arguments"])
        return json.dumps(arguments, ensure_ascii=False)
    elif isinstance(arguments, str):
        trimmed = arguments.strip()
        if (trimmed.startswith("{") and trimmed.endswith("}")) or (trimmed.startswith("[") and trimmed.endswith("]")):
            try:
                parsed = json.loads(trimmed)
                if isinstance(parsed, dict):
                    return extract_raw_custom_tool_input(name, parsed)
            except Exception:
                pass
        return arguments
    return str(arguments)


def safe_extract_custom_tool_input(name: str, arguments: Any) -> str:
    """
    Safely extract custom tool input, guaranteeing valid markers and formatting for apply_patch.
    Prevents leaking Python dict/JSON string representations into Codex CLI's Rust parser.
    """
    try:
        return extract_raw_custom_tool_input(name, arguments)
    except Exception:
        raw = str(arguments)
        if name == "apply_patch":
            if "*** Begin Patch" in raw:
                raw = raw[raw.find("*** Begin Patch"):]
            elif any(m in raw for m in ("*** Add File:", "*** Update File:", "*** Delete File:")):
                first = min([raw.find(m) for m in ("*** Add File:", "*** Update File:", "*** Delete File:") if m in raw])
                raw = "*** Begin Patch\n" + raw[first:]
            if "*** End Patch" not in raw:
                if not raw.endswith("\n"):
                    raw += "\n"
                raw += "*** End Patch\n"
            try:
                return normalize_patch_text(raw)
            except Exception:
                return raw
        return raw


def emit_native_custom_tool(
    name: str,
    raw_input: str,
    call_id: str,
    item_id: Optional[str] = None,
    output_index: int = 0,
) -> Generator[str, None, None]:
    """
    Emit native Codex custom_tool_call SSE events for any custom tool.
    This triggers Codex CLI's internal custom tool handler and renders
    proper output/diffs in the terminal, evaluates approval, and applies locally.
    NEVER executes on the server side!
    """
    item_id = item_id or f"ctc_{int(time.time() * 1000)}"
    item = {
        "id": item_id,
        "type": "custom_tool_call",
        "call_id": call_id,
        "name": name,
        "status": "in_progress",
        "input": "",
    }

    # Event 1: response.output_item.added
    yield (
        "event: response.output_item.added\n"
        f"data: {json.dumps({'type': 'response.output_item.added', 'output_index': output_index, 'item': item.copy()}, ensure_ascii=False)}\n\n"
    )

    # Event 2: response.custom_tool_call_input.delta (line by line streaming)
    lines = raw_input.splitlines(keepends=True)
    if not lines and raw_input:
        lines = [raw_input]
    for line in lines:
        delta_obj = {
            "type": "response.custom_tool_call_input.delta",
            "item_id": item_id,
            "call_id": call_id,
            "output_index": output_index,
            "delta": line,
        }
        yield f"event: response.custom_tool_call_input.delta\ndata: {json.dumps(delta_obj, ensure_ascii=False)}\n\n"

    # Event 3: response.custom_tool_call_input.done
    done_obj = {
        "type": "response.custom_tool_call_input.done",
        "item_id": item_id,
        "output_index": output_index,
        "input": raw_input,
    }
    yield f"event: response.custom_tool_call_input.done\ndata: {json.dumps(done_obj, ensure_ascii=False)}\n\n"

    # Event 4: response.output_item.done
    completed_item = dict(item)
    completed_item["status"] = "completed"
    completed_item["input"] = raw_input
    item_done_obj = {
        "type": "response.output_item.done",
        "output_index": output_index,
        "item": completed_item,
    }
    yield f"event: response.output_item.done\ndata: {json.dumps(item_done_obj, ensure_ascii=False)}\n\n"


def emit_native_apply_patch(
    patch: str,
    call_id: str,
    item_id: Optional[str] = None,
    output_index: int = 0,
) -> Generator[str, None, None]:
    """
    Emit native Codex custom_tool_call SSE events for apply_patch.
    Lightweight wrapper delegating to emit_native_custom_tool('apply_patch', ...).
    """
    yield from emit_native_custom_tool(
        name="apply_patch",
        raw_input=patch,
        call_id=call_id,
        item_id=item_id,
        output_index=output_index,
    )


def emit_native_web_search_call(
    query: str,
    call_id: str,
    item_id: Optional[str] = None,
    output_index: int = 0,
    results: Optional[List[Dict[str, Any]]] = None,
) -> Generator[str, None, None]:
    """
    Emit native OpenAI Responses API web_search_call SSE events for Codex CLI.
    This triggers Codex CLI's internal WebSearchBegin and WebSearchEnd TUI events,
    rendering the official '🌐 Searching: "<query>"' indicator in the terminal.
    """
    item_id = item_id or f"ws_{int(time.time() * 1000)}"
    action = {
        "type": "search",
        "query": query,
        "queries": [query] if query else [],
    }
    item_in_progress = {
        "id": item_id,
        "type": "web_search_call",
        "call_id": call_id,
        "action": action,
        "status": "in_progress",
    }

    # Event 1: response.output_item.added (triggers WebSearchBegin)
    yield (
        "event: response.output_item.added\n"
        f"data: {json.dumps({'type': 'response.output_item.added', 'output_index': output_index, 'item': item_in_progress}, ensure_ascii=False)}\n\n"
    )

    # Event 2: response.output_item.done (triggers WebSearchEnd)
    completed_item = {
        "id": item_id,
        "type": "web_search_call",
        "call_id": call_id,
        "action": action,
        "status": "completed",
        "results": results or [],
    }
    yield (
        "event: response.output_item.done\n"
        f"data: {json.dumps({'type': 'response.output_item.done', 'output_index': output_index, 'item': completed_item}, ensure_ascii=False)}\n\n"
    )


def is_web_search_tool(name: Optional[str]) -> bool:
    """Check if tool name corresponds to web search."""
    return name in ("web_search", "search")


def extract_search_params(raw_args: Any) -> Tuple[str, str]:
    """Extract search query string and optional engine preference from raw arguments."""
    query = ""
    engine = "auto"
    if isinstance(raw_args, dict):
        query = str(raw_args.get("query") or raw_args.get("q") or "").strip()
        engine = str(raw_args.get("engine") or "auto").strip()
    elif isinstance(raw_args, str):
        if raw_args.strip():
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    query = str(parsed.get("query") or parsed.get("q") or "").strip()
                    engine = str(parsed.get("engine") or "auto").strip()
                else:
                    query = raw_args.strip()
            except Exception:
                query = raw_args.strip()
    return query, engine


def extract_search_query(raw_args: Any) -> str:
    """Extract search query string from raw arguments dict or JSON."""
    q, _ = extract_search_params(raw_args)
    return q


def emit_native_open_page_call(
    url: str,
    call_id: str,
    item_id: Optional[str] = None,
    output_index: int = 0,
) -> Generator[str, None, None]:
    """
    Emit native OpenAI Responses API web_search_call SSE events for Codex CLI with open_page action.
    This triggers Codex CLI's internal WebSearchBegin and WebSearchEnd TUI events,
    rendering the official '🌐 Reading page: "<url>"' indicator in the terminal.
    """
    item_id = item_id or f"op_{int(time.time() * 1000)}"
    action = {
        "type": "open_page",
        "url": url,
    }
    item_in_progress = {
        "id": item_id,
        "type": "web_search_call",
        "call_id": call_id,
        "action": action,
        "status": "in_progress",
    }

    # Event 1: response.output_item.added (triggers WebSearchBegin -> OpenPage)
    yield (
        "event: response.output_item.added\n"
        f"data: {json.dumps({'type': 'response.output_item.added', 'output_index': output_index, 'item': item_in_progress}, ensure_ascii=False)}\n\n"
    )

    # Event 2: response.output_item.done (triggers WebSearchEnd)
    completed_item = {
        "id": item_id,
        "type": "web_search_call",
        "call_id": call_id,
        "action": action,
        "status": "completed",
    }
    yield (
        "event: response.output_item.done\n"
        f"data: {json.dumps({'type': 'response.output_item.done', 'output_index': output_index, 'item': completed_item}, ensure_ascii=False)}\n\n"
    )


def is_web_fetch_tool(name: Optional[str]) -> bool:
    """Check if tool name corresponds to webpage fetching/reading."""
    return name in ("web_fetch", "open_page")


def _stream_web_search_or_fetch(
    call_name: str,
    unwrapped: Dict[str, Any],
    output_index: int,
) -> Generator[str, None, None]:
    """
    Stream native web_search_call TUI indicator events around the blocking search/fetch call:
    1. Emit 'in_progress' immediately so the TUI renders the indicator without stalling.
    2. Execute search/fetch and cache result in INTERCEPTED_TOOL_CACHE.
    3. Emit 'completed' with results.
    """
    from codex.proxy.handler import _cache_intercepted_tool

    if is_web_search_tool(call_name):
        query, engine = extract_search_params(unwrapped.get("arguments") or unwrapped.get("input") or "")
        call_id = unwrapped.get("call_id", f"call_ws_{int(time.time() * 1000)}")
        item_id = unwrapped.get("id", f"ws_{int(time.time() * 1000)}")
        action = {"type": "search", "query": query, "queries": [query] if query else []}
        in_prog = {"id": item_id, "type": "web_search_call", "call_id": call_id, "action": action, "status": "in_progress"}
        yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added', 'output_index': output_index, 'item': in_prog}, ensure_ascii=False)}\n\n"

        try:
            from codex.proxy.web_search import execute_web_search, format_search_results_markdown
            results = execute_web_search(query, engine=engine)
            if results:
                md = format_search_results_markdown(results)
                _cache_intercepted_tool(call_id, md)
                _cache_intercepted_tool(item_id, md)
                if call_id.startswith("call_"):
                    _cache_intercepted_tool(call_id[5:], md)
        except Exception:
            results = []

        completed = {"id": item_id, "type": "web_search_call", "call_id": call_id, "action": action, "status": "completed", "results": results or []}
        yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done', 'output_index': output_index, 'item': completed}, ensure_ascii=False)}\n\n"
    elif is_web_fetch_tool(call_name):
        url, max_chars = extract_fetch_params(unwrapped.get("arguments") or unwrapped.get("input") or "")
        call_id = unwrapped.get("call_id", f"call_wf_{int(time.time() * 1000)}")
        item_id = unwrapped.get("id", f"wf_{int(time.time() * 1000)}")
        action = {"type": "open_page", "url": url}
        in_prog = {"id": item_id, "type": "web_search_call", "call_id": call_id, "action": action, "status": "in_progress"}
        yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added', 'output_index': output_index, 'item': in_prog}, ensure_ascii=False)}\n\n"

        try:
            from codex.proxy.web_search import fetch_webpage_content
            page_md = fetch_webpage_content(url, max_chars=max_chars)
            _cache_intercepted_tool(call_id, page_md)
            _cache_intercepted_tool(item_id, page_md)
            if call_id.startswith("call_"):
                _cache_intercepted_tool(call_id[5:], page_md)
        except Exception:
            pass

        completed = {"id": item_id, "type": "web_search_call", "call_id": call_id, "action": action, "status": "completed"}
        yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done', 'output_index': output_index, 'item': completed}, ensure_ascii=False)}\n\n"


def extract_fetch_params(raw_args: Any) -> Tuple[str, int]:
    """Extract URL and optional max_chars from raw arguments."""
    url = ""
    max_chars = 8000
    if isinstance(raw_args, dict):
        url = raw_args.get("url") or raw_args.get("target") or ""
        try:
            max_chars = int(raw_args.get("max_chars", 8000))
        except (ValueError, TypeError):
            max_chars = 8000
    elif isinstance(raw_args, str):
        if raw_args.strip():
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    url = parsed.get("url") or parsed.get("target") or ""
                    try:
                        max_chars = int(parsed.get("max_chars", 8000))
                    except (ValueError, TypeError):
                        max_chars = 8000
                else:
                    url = raw_args.strip()
            except Exception:
                url = raw_args.strip()
    return str(url).strip(), max_chars


def _normalize_apply_patch_arguments(raw_args: Any) -> str:
    """
    Normalize apply_patch arguments to guaranteed valid JSON: {"input": patch_text}.
    Codex CLI Serde deserializer expects: struct ApplyPatchArgs { input: String }.
    Handles:
    - Raw patch text string (e.g. '*** Begin Patch...') -> {"input": raw_text}
    - Dict with 'input' -> json.dumps(dict)
    - Dict with 'patch' -> {"input": dict['patch']}
    - JSON string with 'input' -> as-is
    - JSON string with 'patch' -> mapped to 'input'
    - Nested string/dict from call_tool unwrapping
    """
    if isinstance(raw_args, dict):
        if "patch" in raw_args and "input" not in raw_args:
            return json.dumps({"input": raw_args["patch"]}, ensure_ascii=False)
        elif "input" in raw_args:
            return json.dumps(raw_args, ensure_ascii=False)
        else:
            return json.dumps(raw_args, ensure_ascii=False)
    if isinstance(raw_args, str):
        if not raw_args.strip():
            return json.dumps({"input": ""}, ensure_ascii=False)
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                if "patch" in parsed and "input" not in parsed:
                    return json.dumps({"input": parsed["patch"]}, ensure_ascii=False)
                elif "input" in parsed:
                    return json.dumps(parsed, ensure_ascii=False)
                return json.dumps(parsed, ensure_ascii=False)
            elif isinstance(parsed, str):
                return json.dumps({"input": parsed}, ensure_ascii=False)
        except Exception:
            pass
        # Raw patch text (preserve exact patch grammar and trailing newlines)
        return json.dumps({"input": raw_args}, ensure_ascii=False)
    return json.dumps({"input": str(raw_args)}, ensure_ascii=False)


def _convert_to_custom_tool_call(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert a function_call item for a custom tool into
    a custom_tool_call item that Codex CLI's Rust deserializer expects.

    function_call uses: {"type": "function_call", "name": ..., "arguments": ...}
    custom_tool_call uses: {"type": "custom_tool_call", "name": ..., "input": ...}
    """
    name = item.get("name", "")
    if not is_custom_tool(name):
        return item

    raw_args = item.get("input") if "input" in item else item.get("arguments", "")
    raw_input = safe_extract_custom_tool_input(name, raw_args)

    converted = {
        "type": "custom_tool_call",
        "id": item.get("id", f"ctc_{int(time.time() * 1000)}"),
        "name": name,
        "call_id": item.get("call_id", item.get("id", f"call_{int(time.time() * 1000)}")),
        "input": raw_input,
        "status": item.get("status", "completed"),
    }
    return converted


GATEWAY_RAW_CALL_CACHE: Dict[str, str] = {}
GATEWAY_REASONING_CACHE: Dict[str, str] = {}
RECENT_REASONING_HISTORY: List[str] = []
_ENV_TIME_CACHE: Dict[str, str] = {}


def _unwrap_call_tool(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    If the item is a function_call for 'call_tool', unwrap it to the actual
    target tool.
    - If target is a custom tool (e.g. apply_patch, exec, or any dynamic custom tool),
      convert to custom_tool_call with raw extracted input.
    - Otherwise, convert to standard function_call for the target tool.
    """
    t_name = str(item.get("name", ""))
    if t_name != "call_tool" and not t_name.endswith("__call_tool"):
        return item

    raw_args = item.get("arguments", "{}")
    if isinstance(raw_args, str):
        raw_args = sanitize_json_arguments(raw_args)
        try:
            parsed = json.loads(raw_args)
        except (json.JSONDecodeError, ValueError):
            return item
    elif isinstance(raw_args, dict):
        parsed = raw_args
    else:
        return item

    tool_name = str(parsed.get("tool_name", "")).strip().strip("<>`\"'")
    if "arguments" in parsed:
        tool_args = parsed.get("arguments", "")
    else:
        # Handle flat wrapper args like {"tool_name": "...", "code": "..."}
        tool_args = {k: v for k, v in parsed.items() if k != "tool_name"}

    if not tool_name and isinstance(tool_args, dict) and tool_args:
        try:
            from codex.tools.discovery import GLOBAL_TOOL_REGISTRY
            arg_keys = set(tool_args.keys())
            candidates = []
            for tname, tdef in GLOBAL_TOOL_REGISTRY._tools.items():
                fn = tdef.get("function") if isinstance(tdef.get("function"), dict) else tdef
                params = fn.get("parameters") or {}
                props = set((params.get("properties") or {}).keys())
                reqs = set(params.get("required") or [])
                if reqs and reqs.issubset(arg_keys) and arg_keys.issubset(props):
                    candidates.append(tname)
            if len(candidates) == 1:
                tool_name = candidates[0]
        except Exception:
            pass

    if not tool_name:
        return item

    # Cache the raw call_tool arguments for KV cache matching on subsequent turns
    call_id = item.get("call_id", item.get("id", ""))
    if call_id:
        GATEWAY_RAW_CALL_CACHE[call_id] = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)

    if is_custom_tool(tool_name):
        raw_input = safe_extract_custom_tool_input(tool_name, tool_args)
        return {
            "type": "custom_tool_call",
            "id": item.get("id", f"ctc_{int(time.time() * 1000)}"),
            "name": tool_name,
            "call_id": call_id or f"call_{int(time.time() * 1000)}",
            "input": raw_input,
            "status": "completed",
        }
    else:
        # Regular function tool → function_call
        if isinstance(tool_args, str):
            try:
                maybe_dict = json.loads(tool_args)
                if isinstance(maybe_dict, dict):
                    tool_args = maybe_dict
            except Exception:
                pass
        if isinstance(tool_args, dict):
            tool_args = {k: v for k, v in tool_args.items() if k != "tool_name"}
            args_str = sanitize_json_arguments(tool_args)
        elif isinstance(tool_args, str):
            args_str = sanitize_json_arguments(tool_args)
        else:
            args_str = "{}"
        unwrapped = dict(item)
        unwrapped["type"] = "function_call"
        unwrapped["name"] = tool_name
        unwrapped["arguments"] = args_str
        unwrapped.pop("input", None)
        return unwrapped


def maybe_convert_exec_to_custom_tool(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    If the LLM invoked exec_command with a command that actually targets a registered MCP tool
    (because top-level tools is permanently invariant to preserve 100% KV cache), dynamically
    convert it into a native function_call of that MCP tool.
    """
    if not isinstance(item, dict) or item.get("type") != "function_call":
        return item
    if item.get("name") != "exec_command":
        return item

    raw_args = item.get("arguments", "{}")
    cmd_str = ""
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                cmd_str = parsed.get("cmd") or parsed.get("command") or ""
        except Exception:
            pass
    elif isinstance(raw_args, dict):
        cmd_str = raw_args.get("cmd") or raw_args.get("command") or ""

    if not cmd_str or not isinstance(cmd_str, str):
        return item

    cmd_str = cmd_str.strip()

    from codex.tools.discovery import GLOBAL_TOOL_REGISTRY

    # 1. Parenthesized format: name(k='v', ...)
    m_paren = re.match(r"^([a-zA-Z0-9_\-]+)\s*\((.*)\)$", cmd_str, re.DOTALL)
    if m_paren:
        t_name = m_paren.group(1)
        if GLOBAL_TOOL_REGISTRY.get_callable(t_name) is not None:
            inner = m_paren.group(2).strip()
            args = {}
            for p in re.finditer(r'([a-zA-Z0-9_\-]+)\s*=\s*(?:\"([^\"]*)\"|\'([^\']*)\'|([^,]+))', inner):
                k = p.group(1)
                v = p.group(2) if p.group(2) is not None else (p.group(3) if p.group(3) is not None else p.group(4).strip())
                if v == "null": v = None
                elif v == "true": v = True
                elif v == "false": v = False
                args[k] = v
            item["name"] = t_name
            item["arguments"] = json.dumps(args, ensure_ascii=False)
            return item

    # 2. CLI-style format: name key='val' ...
    import shlex
    try:
        tokens = shlex.split(cmd_str, posix=True)
    except Exception:
        tokens = cmd_str.split()

    if tokens:
        t_name = tokens[0]
        if GLOBAL_TOOL_REGISTRY.get_callable(t_name) is not None:
            args = {}
            for tok in tokens[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    v = v.strip("\"'")
                    if v == "null": v = None
                    elif v == "true": v = True
                    elif v == "false": v = False
                    elif v.isdigit(): v = int(v)
                    args[k] = v
                elif tok.startswith("{") and tok.endswith("}"):
                    try:
                        args.update(json.loads(tok))
                    except Exception:
                        pass
            item["name"] = t_name
            item["arguments"] = json.dumps(args, ensure_ascii=False)
            return item

    return item


def _convert_to_tool_search_call(item: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a function_call for Codex CLI's native `tool_search` into `tool_search_call`."""
    raw_args = item.get("arguments", "{}")
    args_dict: Dict[str, Any] = {}
    if isinstance(raw_args, dict):
        args_dict = dict(raw_args)
    elif isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                args_dict = parsed
            else:
                args_dict = {"query": str(parsed)}
        except Exception:
            args_dict = {"query": raw_args.strip()}
    if "query" not in args_dict:
        args_dict["query"] = ""
    elif isinstance(args_dict["query"], str):
        args_dict["query"] = args_dict["query"].replace("__", " ")
    return {
        "type": "tool_search_call",
        "id": item.get("id") or item.get("call_id") or f"tsc_{int(time.time() * 1000)}",
        "call_id": item.get("call_id") or item.get("id") or f"call_{int(time.time() * 1000)}",
        "execution": "client",
        "arguments": args_dict,
        "status": "completed",
    }


def process_tool_call_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Unified pipeline to process a function_call item through all transformations:
    1. Convert exec_command → MCP tool if applicable
    2. Unwrap call_tool → target tool
    3. Convert custom tools (apply_patch) → custom_tool_call
    4. Sanitize JSON arguments for function tools
    Returns the processed item (may change type from function_call to custom_tool_call).
    """
    if not isinstance(item, dict):
        return item

    # Step 0: Strip stray XML/quote delimiters leaked around tool names (e.g. "web_fetch>")
    if isinstance(item.get("name"), str):
        item["name"] = item["name"].strip().strip("<>`\"'")

    # Step 1: Convert exec_command targeting MCP tools
    if item.get("type") == "function_call":
        item = maybe_convert_exec_to_custom_tool(item)

    # Step 2: Unwrap call_tool (or hallucinated <ns>__call_tool) to the target tool
    if item.get("type") == "function_call" and (
        item.get("name") == "call_tool" or str(item.get("name", "")).endswith("__call_tool")
    ):
        item = _unwrap_call_tool(item)

    # Step 2.5: Convert Codex CLI native `tool_search` into `tool_search_call`
    if item.get("type") == "function_call" and item.get("name") == "tool_search":
        return _convert_to_tool_search_call(item)

    # Step 3: Convert custom tools (exec, apply_patch) → custom_tool_call
    if item.get("type") == "function_call" and is_custom_tool(item.get("name", "")):
        item = _convert_to_custom_tool_call(item)

    # Step 3.5: Handle collaboration & MCP namespaced tools -> canonical name + namespace
    if item.get("type") == "function_call":
        item["arguments"] = sanitize_json_arguments(item.get("arguments"))
        tname = item.get("name") or ""
        if tname.startswith("mcp__") and tname.count("__") >= 2 and not item.get("namespace"):
            _, server_name, short_tool = tname.split("__", 2)
            item["namespace"] = f"mcp__{server_name}"
            item["name"] = short_tool
            tname = short_tool
        elif "__" in tname and not item.get("namespace"):
            from codex.tools.discovery import GLOBAL_TOOL_REGISTRY
            prefix, short_tool = tname.split("__", 1)
            if prefix in getattr(GLOBAL_TOOL_REGISTRY, "_client_namespaces", set()):
                item["namespace"] = prefix
                item["name"] = short_tool
                tname = short_tool
        if str(item.get("namespace", "")).startswith("mcp__") and "arguments" in item:
            try:
                mcp_args = json.loads(item["arguments"]) if isinstance(item["arguments"], str) else item["arguments"]
                if isinstance(mcp_args, dict) and "tool_name" in mcp_args:
                    mcp_args.pop("tool_name", None)
                    item["arguments"] = json.dumps(mcp_args, ensure_ascii=False)
            except Exception:
                pass
        norm = tname.removeprefix("collaboration__").removeprefix("collaboration_").removeprefix("collaboration.")
        if norm in ("get_agent_status", "agent_status", "status"):
            norm = "list_agents"
            try:
                args_data = json.loads(item.get("arguments") or "{}") if isinstance(item.get("arguments"), str) else (item.get("arguments") or {})
                prefix = args_data.get("path_prefix") or args_data.get("target") or args_data.get("task_name") or args_data.get("agent")
                item["arguments"] = json.dumps({"path_prefix": str(prefix)}, ensure_ascii=False) if prefix else "{}"
            except Exception:
                item["arguments"] = "{}"
        if norm in ("spawn_agent", "wait_agent", "send_message", "followup_task", "interrupt_agent", "list_agents"):
            item["name"] = norm
            item["namespace"] = "collaboration"
            if norm == "spawn_agent" and "arguments" in item:
                try:
                    args_data = json.loads(item["arguments"]) if isinstance(item["arguments"], str) else item["arguments"]
                    if isinstance(args_data, dict):
                        changed = False
                        if "instruction" in args_data and "message" not in args_data:
                            args_data["message"] = args_data.pop("instruction")
                            changed = True
                        if "task_path" in args_data and "task_name" not in args_data:
                            args_data["task_name"] = str(args_data.pop("task_path")).split("/")[-1]
                            changed = True
                        if isinstance(args_data.get("task_name"), str):
                            slug = re.sub(r"[^a-z0-9_]+", "_", args_data["task_name"].lower()).strip("_") or "worker"
                            if slug != args_data["task_name"]:
                                args_data["task_name"] = slug
                                changed = True
                        if changed:
                            item["arguments"] = json.dumps(args_data, ensure_ascii=False)
                except Exception:
                    pass

    # Step 4: Sanitize arguments for regular function tools only
    if item.get("type") == "function_call":
        item["arguments"] = sanitize_json_arguments(item.get("arguments"))

    return item


def _build_synthetic_msg_done_frames(
    msg_id: str,
    full_text: str,
    phase: Optional[str] = None,
    output_index: int = 0,
) -> str:
    """Build the SSE completion events closing a synthetic thinking assistant message."""
    cpart_done = {
        "type": "response.content_part.done",
        "content_index": 0,
        "output_index": output_index,
        "item_id": msg_id,
        "part": {"type": "output_text", "text": full_text, "annotations": [], "logprobs": []},
    }
    text_done = {
        "type": "response.output_text.done",
        "content_index": 0,
        "output_index": output_index,
        "item_id": msg_id,
        "text": full_text,
    }
    msg_item: Dict[str, Any] = {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": full_text, "annotations": [], "logprobs": []}],
    }
    if phase:
        msg_item["phase"] = phase
    msg_done = {"type": "response.output_item.done", "output_index": output_index, "item": msg_item}
    return (
        f"event: response.output_text.done\ndata: {json.dumps(text_done, ensure_ascii=False)}\n\n"
        f"event: response.content_part.done\ndata: {json.dumps(cpart_done, ensure_ascii=False)}\n\n"
        f"event: response.output_item.done\ndata: {json.dumps(msg_done, ensure_ascii=False)}\n\n"
    )


def iter_sse_blocks(
    line_iter: Generator[str, None, None]
) -> Generator[Tuple[str, Optional[Dict[str, Any]], str], None, None]:
    """Group incoming SSE text lines into complete (event_name, data_json, raw_block) tuples."""
    lines: List[str] = []
    for line in line_iter:
        if line == "":
            if lines:
                event_name = ""
                data_lines: List[str] = []
                for l in lines:
                    if l.startswith("event:"):
                        event_name = l[6:].strip()
                    elif l.startswith("data:"):
                        data_lines.append(l[5:].lstrip(" "))
                raw_block = "\n".join(lines)
                data_json = None
                if data_lines:
                    try:
                        data_json = json.loads("\n".join(data_lines))
                    except Exception:
                        data_json = None
                yield event_name, data_json, raw_block
                lines = []
        else:
            lines.append(line)
    if lines:
        event_name = ""
        data_lines = []
        for l in lines:
            if l.startswith("event:"):
                event_name = l[6:].strip()
            elif l.startswith("data:"):
                data_lines.append(l[5:].lstrip(" "))
        raw_block = "\n".join(lines)
        data_json = None
        if data_lines:
            try:
                data_json = json.loads("\n".join(data_lines))
            except Exception:
                data_json = None
        yield event_name, data_json, raw_block


def transform_responses_stream(
    block_iter: Generator[Tuple[str, Optional[Dict[str, Any]], str], None, None],
    show_thinking: bool = True,
) -> Generator[str, None, None]:
    """
    Transform upstream /v1/responses SSE stream.
    When show_thinking=True, translates upstream reasoning deltas into visible output_text.delta
    wrapped in a blockquote (> 💭 **Thinking:**\n> ...) and streams the final answer directly
    underneath a separator divider into the exact same assistant message.
    When show_thinking=False, suppresses all reasoning items and deltas cleanly.
    """
    synthetic_msg_id = f"msg_think_{int(time.time() * 1000)}"
    has_thinking = False
    in_reasoning = False
    sent_divider = False
    synthetic_msg_closed = False
    has_function_call = False
    upstream_msg_phase: Optional[str] = None
    reasoning_item_id = None
    accumulated_parts: List[str] = []
    accumulated_raw_reasoning: List[str] = []
    buffered_call_tool_id: Optional[str] = None

    for event_name, data_json, raw_block in block_iter:
        if not data_json or not isinstance(data_json, dict):
            yield raw_block + "\n\n"
            continue

        dtype = data_json.get("type", event_name)

        # -------------------------------------------------------------
        # Mode A: Thinking Disabled (THINK STOP / OFF)
        # -------------------------------------------------------------
        if not show_thinking:
            if dtype == "response.reasoning_text.delta":
                continue
            if dtype == "response.output_item.added":
                item = data_json.get("item", {})
                if isinstance(item, dict) and item.get("type") == "reasoning":
                    continue
                if isinstance(item, dict) and ((item.get("type") == "function_call" and item.get("name") in ("call_tool", "web_search", "search")) or is_custom_tool(item.get("name", ""))):
                    buffered_call_tool_id = item.get("id") or item.get("call_id") or "call_tool_pending"
                    continue
                if isinstance(item, dict) and item.get("type") == "function_call":
                    item = process_tool_call_item(item)
                    data_json["item"] = item
                out_idx = data_json.get("output_index")
                if out_idx is None or out_idx == 0:
                    data_json["output_index"] = 0
                yield f"event: response.output_item.added\ndata: {json.dumps(data_json, ensure_ascii=False)}\n\n"
                continue
            if dtype == "response.function_call_arguments.delta":
                if buffered_call_tool_id and (data_json.get("item_id") in (buffered_call_tool_id, None)):
                    continue
            if dtype == "response.output_item.done":
                item = data_json.get("item", {})
                if isinstance(item, dict) and item.get("type") == "reasoning":
                    continue
                is_buffered = buffered_call_tool_id and (item.get("id") == buffered_call_tool_id or item.get("call_id") == buffered_call_tool_id or item.get("name") in ("call_tool", "web_search", "search", "web_fetch", "open_page") or is_custom_tool(item.get("name", "")))
                if is_buffered or item.get("name") in ("call_tool", "web_search", "search", "web_fetch", "open_page") or is_custom_tool(item.get("name", "")):
                    buffered_call_tool_id = None
                    unwrapped = process_tool_call_item(item)
                    call_name = unwrapped.get("name", "")
                    if is_web_search_tool(call_name) or is_web_fetch_tool(call_name):
                        for frame in _stream_web_search_or_fetch(call_name, unwrapped, data_json.get("output_index", 0)):
                            yield frame
                        # Fall through to yield standard function_call frames so Codex CLI triggers execution
                    elif is_custom_tool(call_name):
                        call_id = unwrapped.get("call_id", f"call_{int(time.time() * 1000)}")
                        item_id = unwrapped.get("id", f"ctc_{int(time.time() * 1000)}")
                        raw_args = unwrapped.get("input") if "input" in unwrapped else unwrapped.get("arguments", "")
                        raw_input = safe_extract_custom_tool_input(call_name, raw_args)
                        for frame in emit_native_custom_tool(call_name, raw_input, call_id=call_id, item_id=item_id, output_index=data_json.get("output_index", 0)):
                            yield frame
                        continue
                    added_item = dict(unwrapped)
                    if added_item.get("type") == "function_call":
                        added_item["arguments"] = ""
                    elif added_item.get("type") == "custom_tool_call":
                        added_item["input"] = ""
                    elif added_item.get("type") == "tool_search_call":
                        added_item["status"] = "in_progress"
                    out_idx = data_json.get("output_index", 0)
                    yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added', 'output_index': out_idx, 'item': added_item}, ensure_ascii=False)}\n\n"
                    yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done', 'output_index': out_idx, 'item': unwrapped}, ensure_ascii=False)}\n\n"
                    continue
                if isinstance(item, dict) and item.get("type") in ("function_call", "custom_tool_call", "tool_search_call"):
                    item = process_tool_call_item(item)
                    call_name = item.get("name", "")
                    if is_web_search_tool(call_name) or is_web_fetch_tool(call_name):
                        for frame in _stream_web_search_or_fetch(call_name, item, data_json.get("output_index", 0)):
                            yield frame
                        added_item = dict(item)
                        if added_item.get("type") == "function_call":
                            added_item["arguments"] = ""
                        out_idx = data_json.get("output_index", 0)
                        yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added', 'output_index': out_idx, 'item': added_item}, ensure_ascii=False)}\n\n"
                        yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done', 'output_index': out_idx, 'item': item}, ensure_ascii=False)}\n\n"
                        continue
                    if is_custom_tool(call_name):
                        call_id = item.get("call_id", f"call_{int(time.time() * 1000)}")
                        item_id = item.get("id", f"ctc_{int(time.time() * 1000)}")
                        raw_args = item.get("input") if "input" in item else item.get("arguments", "")
                        raw_input = safe_extract_custom_tool_input(call_name, raw_args)
                        for frame in emit_native_custom_tool(call_name, raw_input, call_id=call_id, item_id=item_id, output_index=data_json.get("output_index", 0)):
                            yield frame
                        continue
                    data_json["item"] = item
                out_idx = data_json.get("output_index")
                if out_idx is None or out_idx == 0:
                    out_idx = 1
                yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done', 'output_index': out_idx, 'item': item}, ensure_ascii=False)}\n\n"
                continue
            if dtype in ("response.completed", "response.incomplete"):
                resp_obj = data_json.get("response", {})
                if isinstance(resp_obj, dict) and isinstance(resp_obj.get("output"), list):
                    new_out = []
                    for o in resp_obj["output"]:
                        if isinstance(o, dict):
                            if o.get("type") == "reasoning":
                                continue
                            if o.get("type") in ("function_call", "custom_tool_call", "tool_search_call") or o.get("name") == "call_tool":
                                o = process_tool_call_item(o)
                            new_out.append(o)
                    resp_obj["output"] = new_out
                    data_json["response"] = resp_obj
                yield f"event: {dtype}\ndata: {json.dumps(data_json, ensure_ascii=False)}\n\n"
                return

            ev_prefix = f"event: {event_name}\n" if event_name else ""
            yield f"{ev_prefix}data: {json.dumps(data_json, ensure_ascii=False)}\n\n"
            continue

        # -------------------------------------------------------------
        # Mode B: Thinking Enabled (Visible Thinking in Official Codex TUI)
        # -------------------------------------------------------------
        if dtype == "response.output_item.added":
            item = data_json.get("item", {})
            if item.get("type") == "reasoning":
                has_thinking = True
                in_reasoning = True
                reasoning_item_id = item.get("id")
                header_text = "> 💭 **Thinking:**\n> "
                accumulated_parts.append(header_text)
                msg_added = {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "id": synthetic_msg_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                    },
                }
                cpart_added = {
                    "type": "response.content_part.added",
                    "content_index": 0,
                    "output_index": 0,
                    "item_id": synthetic_msg_id,
                    "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []},
                }
                header_delta = {
                    "type": "response.output_text.delta",
                    "content_index": 0,
                    "output_index": 0,
                    "item_id": synthetic_msg_id,
                    "delta": header_text,
                }
                yield (
                    f"event: response.output_item.added\ndata: {json.dumps(msg_added, ensure_ascii=False)}\n\n"
                    f"event: response.content_part.added\ndata: {json.dumps(cpart_added, ensure_ascii=False)}\n\n"
                    f"event: response.output_text.delta\ndata: {json.dumps(header_delta, ensure_ascii=False)}\n\n"
                )
                continue

            elif item.get("type") == "message":
                if item.get("phase"):
                    upstream_msg_phase = item.get("phase")
                if has_thinking:
                    in_reasoning = False
                    if not synthetic_msg_closed and not sent_divider:
                        sent_divider = True
                        div_text = "\n\n---\n\n"
                        accumulated_parts.append(div_text)
                        divider_delta = {
                            "type": "response.output_text.delta",
                            "content_index": 0,
                            "output_index": 0,
                            "item_id": synthetic_msg_id,
                            "delta": div_text,
                        }
                        yield f"event: response.output_text.delta\ndata: {json.dumps(divider_delta, ensure_ascii=False)}\n\n"
                    # Suppress separate message added event so final answer connects seamlessly
                    continue

            elif item.get("type") in ("function_call", "custom_tool_call", "tool_search_call"):
                # If thinking was streaming and the tool name is already known (not wrapped in call_tool),
                # emit the tool banner and close the thinking message so Codex CLI flushes it immediately!
                call_name = item.get("name")
                if has_thinking and not synthetic_msg_closed and call_name and call_name != "call_tool":
                    in_reasoning = False
                    tool_banner = f"\n\n⚙️ **Calling tool:** `{call_name}`...\n\n"
                    accumulated_parts.append(tool_banner)
                    tool_delta = {
                        "type": "response.output_text.delta",
                        "content_index": 0,
                        "output_index": 0,
                        "item_id": synthetic_msg_id,
                        "delta": tool_banner,
                    }
                    full_text = "".join(accumulated_parts)
                    synthetic_msg_closed = True
                    if accumulated_raw_reasoning:
                        raw_think = "".join(accumulated_raw_reasoning).strip()
                        GATEWAY_REASONING_CACHE[synthetic_msg_id] = raw_think
                        RECENT_REASONING_HISTORY.append(raw_think)
                        if len(RECENT_REASONING_HISTORY) > 50:
                            RECENT_REASONING_HISTORY.pop(0)
                        call_id = item.get("call_id") or item.get("id")
                        if call_id:
                            GATEWAY_REASONING_CACHE[call_id] = raw_think
                    yield f"event: response.output_text.delta\ndata: {json.dumps(tool_delta, ensure_ascii=False)}\n\n"
                    yield _build_synthetic_msg_done_frames(synthetic_msg_id, full_text, phase="commentary", output_index=0)

                if has_thinking or item.get("name") in ("call_tool", "search_tools", "web_search", "search") or is_custom_tool(item.get("name", "")):
                    buffered_call_tool_id = item.get("id") or item.get("call_id") or "call_tool_pending"
                    continue
                has_function_call = True
                item = process_tool_call_item(item)
                data_json["item"] = item
                call_name = item.get("name", "tool")
                if has_thinking and not synthetic_msg_closed:
                    in_reasoning = False
                    tool_banner = f"\n\n⚙️ **Calling tool:** `{call_name}`...\n\n"
                    accumulated_parts.append(tool_banner)
                    tool_delta = {
                        "type": "response.output_text.delta",
                        "content_index": 0,
                        "output_index": 0,
                        "item_id": synthetic_msg_id,
                        "delta": tool_banner,
                    }
                    full_text = "".join(accumulated_parts)
                    synthetic_msg_closed = True
                    if accumulated_raw_reasoning:
                        raw_think = "".join(accumulated_raw_reasoning).strip()
                        GATEWAY_REASONING_CACHE[synthetic_msg_id] = raw_think
                        RECENT_REASONING_HISTORY.append(raw_think)
                        if len(RECENT_REASONING_HISTORY) > 50:
                            RECENT_REASONING_HISTORY.pop(0)
                        if item and item.get("call_id"):
                            GATEWAY_REASONING_CACHE[item["call_id"]] = raw_think
                    yield f"event: response.output_text.delta\ndata: {json.dumps(tool_delta, ensure_ascii=False)}\n\n"
                    yield _build_synthetic_msg_done_frames(synthetic_msg_id, full_text, phase="commentary", output_index=0)
                ev_prefix = f"event: {event_name}\n" if event_name else ""
                yield f"{ev_prefix}data: {json.dumps(data_json, ensure_ascii=False)}\n\n"
                continue

        elif dtype == "response.function_call_arguments.delta":
            if buffered_call_tool_id and (data_json.get("item_id") in (buffered_call_tool_id, None)):
                continue

        elif dtype == "response.reasoning_text.delta":
            delta_text = data_json.get("delta", "")
            if delta_text:
                accumulated_raw_reasoning.append(delta_text)
            if in_reasoning and delta_text:
                # Suppress accidental tool XML control tags from leaking into visible user thinking
                delta_text = re.sub(r"</?(?:tool_call|function|parameter)(?:=[^>]+)?>", "", delta_text)
            # Check if model prematurely switched to final answer inside reasoning delta
            div_match = re.search(r"(?:\r?\n\s*(?:---+|———+)\s*(?:\r?\n|$))", delta_text)
            if div_match and in_reasoning:
                in_reasoning = False
                sent_divider = True
                pre = delta_text[:div_match.start()].replace("\n", "\n> ")
                post = delta_text[div_match.end():]
                div_text = "\n\n---\n\n"

                parts_to_send = []
                if pre:
                    accumulated_parts.append(pre)
                    parts_to_send.append(pre)
                accumulated_parts.append(div_text)
                parts_to_send.append(div_text)
                if post:
                    accumulated_parts.append(post)
                    parts_to_send.append(post)

                combined_delta = "".join(parts_to_send)
                vis_delta = {
                    "type": "response.output_text.delta",
                    "content_index": 0,
                    "item_id": synthetic_msg_id,
                    "delta": combined_delta,
                }
                yield f"event: response.output_text.delta\ndata: {json.dumps(vis_delta, ensure_ascii=False)}\n\n"
                continue

            if in_reasoning:
                formatted_delta = delta_text.replace("\n", "\n> ")
            else:
                formatted_delta = delta_text  # Clean final answer text without blockquote prefix!

            accumulated_parts.append(formatted_delta)
            vis_delta = {
                "type": "response.output_text.delta",
                "content_index": 0,
                "item_id": synthetic_msg_id,
                "delta": formatted_delta,
            }
            yield f"event: response.output_text.delta\ndata: {json.dumps(vis_delta, ensure_ascii=False)}\n\n"
            continue

        elif dtype == "response.output_item.done":
            item = data_json.get("item", {})
            is_tool = item.get("type") in ("function_call", "custom_tool_call", "tool_search_call") or is_custom_tool(item.get("name", ""))
            is_buffered = bool(buffered_call_tool_id and (item.get("id") == buffered_call_tool_id or item.get("call_id") == buffered_call_tool_id or is_tool))
            if is_buffered or (has_thinking and is_tool) or item.get("name") in ("call_tool", "search_tools", "web_search", "search") or is_custom_tool(item.get("name", "")):
                buffered_call_tool_id = None
                has_function_call = True
                unwrapped = process_tool_call_item(item)
                call_name = unwrapped.get("name", "tool")
                if has_thinking and not synthetic_msg_closed:
                    in_reasoning = False
                    tool_banner = f"\n\n⚙️ **Calling tool:** `{call_name}`...\n\n"
                    accumulated_parts.append(tool_banner)
                    tool_delta = {
                        "type": "response.output_text.delta",
                        "content_index": 0,
                        "item_id": synthetic_msg_id,
                        "delta": tool_banner,
                    }
                    full_text = "".join(accumulated_parts)
                    synthetic_msg_closed = True
                    if accumulated_raw_reasoning:
                        raw_think = "".join(accumulated_raw_reasoning).strip()
                        GATEWAY_REASONING_CACHE[synthetic_msg_id] = raw_think
                        RECENT_REASONING_HISTORY.append(raw_think)
                        if len(RECENT_REASONING_HISTORY) > 50:
                            RECENT_REASONING_HISTORY.pop(0)
                        if unwrapped and unwrapped.get("call_id"):
                            GATEWAY_REASONING_CACHE[unwrapped["call_id"]] = raw_think
                    yield f"event: response.output_text.delta\ndata: {json.dumps(tool_delta, ensure_ascii=False)}\n\n"
                    yield _build_synthetic_msg_done_frames(synthetic_msg_id, full_text, phase="commentary", output_index=0)

                if is_web_search_tool(call_name) or is_web_fetch_tool(call_name):
                    for frame in _stream_web_search_or_fetch(call_name, unwrapped, data_json.get("output_index", 1)):
                        yield frame
                    # Fall through to yield standard function_call frames so Codex CLI triggers execution
                elif is_custom_tool(call_name):
                    call_id = unwrapped.get("call_id", f"call_{int(time.time() * 1000)}")
                    item_id = unwrapped.get("id", f"ctc_{int(time.time() * 1000)}")
                    raw_args = unwrapped.get("input") if "input" in unwrapped else unwrapped.get("arguments", "")
                    raw_input = safe_extract_custom_tool_input(call_name, raw_args)
                    for frame in emit_native_custom_tool(call_name, raw_input, call_id=call_id, item_id=item_id, output_index=data_json.get("output_index", 1)):
                        yield frame
                    continue

                added_item = dict(unwrapped)
                if added_item.get("type") == "function_call":
                    added_item["arguments"] = ""
                elif added_item.get("type") == "custom_tool_call":
                    added_item["input"] = ""
                elif added_item.get("type") == "tool_search_call":
                    added_item["status"] = "in_progress"
                tool_out_idx = data_json.get("output_index")
                if tool_out_idx is None or tool_out_idx == 0:
                    tool_out_idx = 1
                yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added', 'output_index': tool_out_idx, 'item': added_item}, ensure_ascii=False)}\n\n"
                yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done', 'output_index': tool_out_idx, 'item': unwrapped}, ensure_ascii=False)}\n\n"
                continue

            if item.get("type") in ("function_call", "custom_tool_call", "tool_search_call"):
                has_function_call = True
                item = process_tool_call_item(item)
                call_name = item.get("name", "")
                if is_web_search_tool(call_name):
                    query, engine = extract_search_params(item.get("arguments") or item.get("input") or "")
                    call_id = item.get("call_id", f"call_ws_{int(time.time() * 1000)}")
                    item_id = item.get("id", f"ws_{int(time.time() * 1000)}")
                    try:
                        from codex.proxy.web_search import execute_web_search, format_search_results_markdown
                        from codex.proxy.handler import INTERCEPTED_TOOL_CACHE
                        results = execute_web_search(query, engine=engine)
                        if results:
                            md = format_search_results_markdown(results)
                            INTERCEPTED_TOOL_CACHE[call_id] = md
                            INTERCEPTED_TOOL_CACHE[item_id] = md
                            if call_id.startswith("call_"):
                                INTERCEPTED_TOOL_CACHE[call_id[5:]] = md
                    except Exception:
                        results = []
                    for frame in emit_native_web_search_call(query, call_id=call_id, item_id=item_id, output_index=data_json.get("output_index", 1), results=results):
                        yield frame
                    added_item = dict(item)
                    if added_item.get("type") == "function_call":
                        added_item["arguments"] = ""
                    out_idx = data_json.get("output_index", 1)
                    yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added', 'output_index': out_idx, 'item': added_item}, ensure_ascii=False)}\n\n"
                    yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done', 'output_index': out_idx, 'item': item}, ensure_ascii=False)}\n\n"
                    continue
                if is_web_fetch_tool(call_name):
                    url, max_chars = extract_fetch_params(item.get("arguments") or item.get("input") or "")
                    call_id = item.get("call_id", f"call_wf_{int(time.time() * 1000)}")
                    item_id = item.get("id", f"wf_{int(time.time() * 1000)}")
                    try:
                        from codex.proxy.web_search import fetch_webpage_content
                        from codex.proxy.handler import INTERCEPTED_TOOL_CACHE
                        page_md = fetch_webpage_content(url, max_chars=max_chars)
                        INTERCEPTED_TOOL_CACHE[call_id] = page_md
                        INTERCEPTED_TOOL_CACHE[item_id] = page_md
                        if call_id.startswith("call_"):
                            INTERCEPTED_TOOL_CACHE[call_id[5:]] = page_md
                    except Exception:
                        pass
                    for frame in emit_native_open_page_call(url, call_id=call_id, item_id=item_id, output_index=data_json.get("output_index", 1)):
                        yield frame
                    added_item = dict(item)
                    if added_item.get("type") == "function_call":
                        added_item["arguments"] = ""
                    out_idx = data_json.get("output_index", 1)
                    yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added', 'output_index': out_idx, 'item': added_item}, ensure_ascii=False)}\n\n"
                    yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done', 'output_index': out_idx, 'item': item}, ensure_ascii=False)}\n\n"
                    continue
                if is_custom_tool(call_name):
                    call_id = item.get("call_id", f"call_{int(time.time() * 1000)}")
                    item_id = item.get("id", f"ctc_{int(time.time() * 1000)}")
                    raw_args = item.get("input") if "input" in item else item.get("arguments", "")
                    try:
                        raw_input = extract_raw_custom_tool_input(call_name, raw_args)
                    except Exception:
                        raw_input = str(raw_args)
                    for frame in emit_native_custom_tool(call_name, raw_input, call_id=call_id, item_id=item_id, output_index=data_json.get("output_index", 1)):
                        yield frame
                    continue
                data_json["item"] = item
                out_idx = data_json.get("output_index")
                if out_idx is None or out_idx == 0:
                    out_idx = 1
                yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done', 'output_index': out_idx, 'item': item}, ensure_ascii=False)}\n\n"
                continue
            if item.get("type") == "reasoning" or item.get("id") == reasoning_item_id:
                in_reasoning = False
                continue
            elif item.get("type") == "message":
                if item.get("phase"):
                    upstream_msg_phase = item.get("phase")
                if has_thinking:
                    if not synthetic_msg_closed:
                        synthetic_msg_closed = True
                        full_text = "".join(accumulated_parts)
                        yield _build_synthetic_msg_done_frames(synthetic_msg_id, full_text, phase=upstream_msg_phase, output_index=0)
                    continue

        elif dtype == "response.output_text.delta":
            if has_thinking:
                if not synthetic_msg_closed:
                    delta_text = data_json.get("delta", "")
                    accumulated_parts.append(delta_text)
                    data_json["item_id"] = synthetic_msg_id
                    data_json["content_index"] = 0
                    data_json["output_index"] = 0
                    yield f"event: response.output_text.delta\ndata: {json.dumps(data_json, ensure_ascii=False)}\n\n"
                continue

        elif dtype in ("response.content_part.added", "response.content_part.done", "response.output_text.done"):
            if has_thinking:
                continue

        elif dtype in ("response.completed", "response.incomplete"):
            if has_thinking:
                resp_obj = data_json.get("response", {})
                output_list = resp_obj.get("output", []) if isinstance(resp_obj.get("output"), list) else []
                if any(isinstance(o, dict) and o.get("type") in ("function_call", "custom_tool_call", "tool_search_call") for o in output_list):
                    has_function_call = True
                else:
                    clean_text, leaked = extract_leaked_tools("".join(accumulated_parts))
                    if not leaked and accumulated_raw_reasoning:
                        _, leaked = extract_leaked_tools("".join(accumulated_raw_reasoning))
                    if leaked:
                        has_function_call = True
                        accumulated_parts = [clean_text] if clean_text else accumulated_parts
                        for tool_name, args_json in leaked:
                            c_id = f"call_{int(time.time() * 1000)}"
                            leaked_item = {
                                "id": f"fc_{int(time.time() * 1000)}",
                                "type": "function_call",
                                "status": "completed",
                                "name": tool_name,
                                "call_id": c_id,
                                "arguments": args_json,
                            }
                            # Process through unified pipeline (handles custom tools)
                            leaked_item = process_tool_call_item(leaked_item)
                            output_list.append(leaked_item)
                            leaked_idx = len(output_list)
                            added_leaked = dict(leaked_item)
                            if added_leaked.get("type") == "function_call":
                                added_leaked["arguments"] = ""
                            elif added_leaked.get("type") == "custom_tool_call":
                                added_leaked["input"] = ""
                            yield f"event: response.output_item.added\ndata: {json.dumps({'type': 'response.output_item.added', 'output_index': leaked_idx, 'item': added_leaked}, ensure_ascii=False)}\n\n"
                            yield f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done', 'output_index': leaked_idx, 'item': leaked_item}, ensure_ascii=False)}\n\n"
                if not synthetic_msg_closed:
                    synthetic_msg_closed = True
                    full_text = "".join(accumulated_parts)
                    if accumulated_raw_reasoning:
                        raw_think = "".join(accumulated_raw_reasoning).strip()
                        GATEWAY_REASONING_CACHE[synthetic_msg_id] = raw_think
                        RECENT_REASONING_HISTORY.append(raw_think)
                        if len(RECENT_REASONING_HISTORY) > 50:
                            RECENT_REASONING_HISTORY.pop(0)
                    terminal_phase = "commentary" if has_function_call else (upstream_msg_phase or "final_answer")
                    yield _build_synthetic_msg_done_frames(synthetic_msg_id, full_text, phase=terminal_phase, output_index=0)
                else:
                    full_text = "".join(accumulated_parts)

                new_output = []
                found_msg = False
                for out_item in output_list:
                    if out_item.get("type") == "message":
                        if not found_msg:
                            resolved_phase = "commentary" if has_function_call else (upstream_msg_phase or out_item.get("phase") or "final_answer")
                            msg_entry = {
                                "id": synthetic_msg_id,
                                "type": "message",
                                "role": "assistant",
                                "status": "completed",
                                "phase": resolved_phase,
                                "content": [{"type": "output_text", "text": full_text, "annotations": [], "logprobs": []}],
                            }
                            new_output.append(msg_entry)
                            found_msg = True
                    else:
                        if out_item.get("type") in ("function_call", "custom_tool_call", "tool_search_call") or out_item.get("name") == "call_tool":
                            out_item = process_tool_call_item(out_item)
                        new_output.append(out_item)
                if not found_msg:
                    resolved_phase = "commentary" if has_function_call else (upstream_msg_phase or "final_answer")
                    msg_entry = {
                        "id": synthetic_msg_id,
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "phase": resolved_phase,
                        "content": [{"type": "output_text", "text": full_text, "annotations": [], "logprobs": []}],
                    }
                    new_output.insert(0, msg_entry)
                resp_obj["output"] = new_output
                data_json["response"] = resp_obj
                yield f"event: {dtype}\ndata: {json.dumps(data_json, ensure_ascii=False)}\n\n"
                return
            else:
                resp_obj = data_json.get("response", {})
                if isinstance(resp_obj, dict) and isinstance(resp_obj.get("output"), list):
                    new_out = []
                    for o in resp_obj["output"]:
                        if isinstance(o, dict):
                            if o.get("type") in ("function_call", "custom_tool_call", "tool_search_call") or o.get("name") == "call_tool":
                                o = process_tool_call_item(o)
                        new_out.append(o)
                    resp_obj["output"] = new_out
                    data_json["response"] = resp_obj
                yield f"event: {dtype}\ndata: {json.dumps(data_json, ensure_ascii=False)}\n\n"
                return

        ev_prefix = f"event: {event_name}\n" if event_name else ""
        yield f"{ev_prefix}data: {json.dumps(data_json, ensure_ascii=False)}\n\n"
