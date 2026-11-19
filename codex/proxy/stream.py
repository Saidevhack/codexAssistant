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
        return trimmed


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


def _build_synthetic_msg_done_frames(
    msg_id: str,
    full_text: str,
    phase: Optional[str] = None,
) -> str:
    """Build the SSE completion events closing a synthetic thinking assistant message."""
    cpart_done = {
        "type": "response.content_part.done",
        "content_index": 0,
        "item_id": msg_id,
        "part": {"type": "output_text", "text": full_text, "annotations": [], "logprobs": []},
    }
    text_done = {
        "type": "response.output_text.done",
        "content_index": 0,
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
    msg_done = {"type": "response.output_item.done", "item": msg_item}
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
    upstream_msg_phase = "final_answer"
    reasoning_item_id = None
    accumulated_parts: List[str] = []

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
            if dtype == "response.output_item.done":
                item = data_json.get("item", {})
                if isinstance(item, dict) and item.get("type") == "reasoning":
                    continue
                if isinstance(item, dict) and item.get("type") == "function_call":
                    item = maybe_convert_exec_to_custom_tool(item)
                    item["arguments"] = sanitize_json_arguments(item.get("arguments"))
                    data_json["item"] = item
            if dtype == "response.output_item.added":
                item = data_json.get("item", {})
                if isinstance(item, dict) and item.get("type") == "reasoning":
                    continue
            if dtype in ("response.completed", "response.incomplete"):
                resp_obj = data_json.get("response", {})
                if isinstance(resp_obj, dict) and isinstance(resp_obj.get("output"), list):
                    new_out = []
                    for o in resp_obj["output"]:
                        if isinstance(o, dict):
                            if o.get("type") == "reasoning":
                                continue
                            if o.get("type") == "function_call":
                                o = maybe_convert_exec_to_custom_tool(o)
                                o["arguments"] = sanitize_json_arguments(o.get("arguments"))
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
                    "item_id": synthetic_msg_id,
                    "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []},
                }
                header_delta = {
                    "type": "response.output_text.delta",
                    "content_index": 0,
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
                            "item_id": synthetic_msg_id,
                            "delta": div_text,
                        }
                        yield f"event: response.output_text.delta\ndata: {json.dumps(divider_delta, ensure_ascii=False)}\n\n"
                    # Suppress separate message added event so final answer connects seamlessly
                    continue

            elif item.get("type") == "function_call":
                has_function_call = True
                item = maybe_convert_exec_to_custom_tool(item)
                call_name = item.get("name", "tool")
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
                    yield f"event: response.output_text.delta\ndata: {json.dumps(tool_delta, ensure_ascii=False)}\n\n"
                    yield _build_synthetic_msg_done_frames(synthetic_msg_id, full_text, phase=upstream_msg_phase)
                ev_prefix = f"event: {event_name}\n" if event_name else ""
                yield f"{ev_prefix}data: {json.dumps(data_json, ensure_ascii=False)}\n\n"
                continue

        elif dtype == "response.reasoning_text.delta":
            delta_text = data_json.get("delta", "")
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
            if item.get("type") == "function_call":
                has_function_call = True
                item = maybe_convert_exec_to_custom_tool(item)
                item["arguments"] = sanitize_json_arguments(item.get("arguments"))
                data_json["item"] = item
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
                        yield _build_synthetic_msg_done_frames(synthetic_msg_id, full_text, phase=upstream_msg_phase)
                    continue

        elif dtype == "response.output_text.delta":
            if has_thinking:
                if not synthetic_msg_closed:
                    delta_text = data_json.get("delta", "")
                    accumulated_parts.append(delta_text)
                    data_json["item_id"] = synthetic_msg_id
                    data_json["content_index"] = 0
                    yield f"event: response.output_text.delta\ndata: {json.dumps(data_json, ensure_ascii=False)}\n\n"
                continue

        elif dtype in ("response.content_part.added", "response.content_part.done", "response.output_text.done"):
            if has_thinking:
                continue

        elif dtype in ("response.completed", "response.incomplete"):
            if has_thinking:
                resp_obj = data_json.get("response", {})
                output_list = resp_obj.get("output", []) if isinstance(resp_obj.get("output"), list) else []
                if any(isinstance(o, dict) and o.get("type") == "function_call" for o in output_list):
                    has_function_call = True
                else:
                    clean_text, leaked = extract_leaked_tools("".join(accumulated_parts))
                    if leaked:
                        has_function_call = True
                        accumulated_parts = [clean_text]
                        for tool_name, args_json in leaked:
                            c_id = f"call_{int(time.time() * 1000)}"
                            output_list.append({
                                "id": f"fc_{int(time.time() * 1000)}",
                                "type": "function_call",
                                "status": "completed",
                                "name": tool_name,
                                "call_id": c_id,
                                "arguments": args_json,
                            })
                if not synthetic_msg_closed:
                    synthetic_msg_closed = True
                    full_text = "".join(accumulated_parts)
                    terminal_phase = upstream_msg_phase or (None if has_function_call else "final_answer")
                    yield _build_synthetic_msg_done_frames(synthetic_msg_id, full_text, phase=terminal_phase)
                else:
                    full_text = "".join(accumulated_parts)

                new_output = []
                found_msg = False
                for out_item in output_list:
                    if out_item.get("type") == "message":
                        if not found_msg:
                            msg_entry = {
                                "id": synthetic_msg_id,
                                "type": "message",
                                "role": "assistant",
                                "status": "completed",
                                "content": [{"type": "output_text", "text": full_text, "annotations": [], "logprobs": []}],
                            }
                            resolved_phase = upstream_msg_phase or out_item.get("phase") or "final_answer"
                            msg_entry["phase"] = resolved_phase
                            new_output.append(msg_entry)
                            found_msg = True
                    else:
                        if out_item.get("type") == "function_call":
                            out_item = maybe_convert_exec_to_custom_tool(out_item)
                            out_item["arguments"] = sanitize_json_arguments(out_item.get("arguments"))
                        new_output.append(out_item)
                if not found_msg:
                    msg_entry = {
                        "id": synthetic_msg_id,
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": full_text, "annotations": [], "logprobs": []}],
                    }
                    resolved_phase = upstream_msg_phase or (None if has_function_call else "final_answer")
                    if resolved_phase:
                        msg_entry["phase"] = resolved_phase
                    new_output.insert(0, msg_entry)
                resp_obj["output"] = new_output
                data_json["response"] = resp_obj
                yield f"event: {dtype}\ndata: {json.dumps(data_json, ensure_ascii=False)}\n\n"
                return
            else:
                yield f"event: {dtype}\ndata: {json.dumps(data_json, ensure_ascii=False)}\n\n"
                return

        ev_prefix = f"event: {event_name}\n" if event_name else ""
        yield f"{ev_prefix}data: {json.dumps(data_json, ensure_ascii=False)}\n\n"
