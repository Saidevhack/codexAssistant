"""Request tool normalizer for Codex CLI / Desktop -> llama-server compatibility.

Unwraps `message_user.request_user_input` upfront, converts `tool_search` and
`apply_patch` into standard `function` tools, extracts and flattens any
namespaces returned inside `tool_search_output` into top-level `tools`,
resolves `json_schema` + `tools` conflicts, and drops unused tool types to save
prompt tokens on Kaggle.
"""

from __future__ import annotations

import orjson

_ALLOWED_NAMESPACES = frozenset({"message_user"})
_ALLOWED_NAMESPACE_TOOLS = frozenset({"request_user_input"})
_WRITE_STDIN_INT_FIELDS = frozenset({"session_id", "yield_time_ms", "max_output_tokens"})
_COMPACTION_MARKER = "CONTEXT CHECKPOINT COMPACTION"
# In-memory per-session snapshot of the last normalized frozen `tools` array so
# compaction requests keep an identical system-prompt prefix for KV cache reuse.
_SESSION_FROZEN_TOOLS: dict[str, list[object]] = {}


def _fix_write_stdin_schema(tool: dict[str, object]) -> tuple[dict[str, object], bool]:
    """Rewrite `write_stdin` integer parameters from `number` to `integer`."""
    params = tool.get("parameters")
    if not isinstance(params, dict):
        return tool, False
    props = params.get("properties")
    if not isinstance(props, dict):
        return tool, False
    new_props: dict[str, object] | None = None
    for field in _WRITE_STDIN_INT_FIELDS:
        spec = props.get(field)
        if isinstance(spec, dict) and spec.get("type") == "number":
            if new_props is None:
                new_props = dict(props)
            updated_spec = dict(spec)
            updated_spec["type"] = "integer"
            new_props[field] = updated_spec
    if new_props is None:
        return tool, False
    updated_params = dict(params)
    updated_params["properties"] = new_props
    updated_tool = dict(tool)
    updated_tool["parameters"] = updated_params
    return updated_tool, True


def _is_compaction_request(payload: dict[str, object]) -> bool:
    """Return True when `payload` is Codex's context-checkpoint compaction turn."""
    raw_input = payload.get("input")
    if not isinstance(raw_input, list):
        return False
    for item in raw_input:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if (
                isinstance(block, dict)
                and block.get("type") == "input_text"
                and _COMPACTION_MARKER in str(block.get("text", ""))
            ):
                return True
    return False


def _convert_apply_patch_tool(tool: dict[str, object]) -> dict[str, object]:
    """Convert Codex's freeform `custom` `apply_patch` tool into a `function` tool."""
    return {
        "type": "function",
        "name": "apply_patch",
        "description": (
            "Edit files using a patch starting with '*** Begin Patch' and ending with "
            "'*** End Patch'. Use '*** Add File:', '*** Update File:', or '*** Delete File:' hunks. "
            "Every line inside '*** Add File:' must start with '+'."
        ),
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "patch": {
                    "type": "string",
                    "description": (
                        "Full patch text starting with '*** Begin Patch' and ending with '*** End Patch'."
                    ),
                }
            },
            "required": ["patch"],
            "additionalProperties": False,
        },
    }


def _convert_tool_search_tool() -> dict[str, object]:
    """Convert OpenAI's built-in `tool_search` into a standard `function` tool."""
    return {
        "type": "function",
        "name": "tool_search",
        "description": (
            "Search available apps, plugins, and deferred tools by keyword to load "
            "their schemas before calling them."
        ),
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords describing the app or tool capability to find.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    }


def _convert_dynamic_tool_dispatcher() -> dict[str, object]:
    """Return a single static dispatcher tool so `payload["tools"]` stays frozen."""
    return {
        "type": "function",
        "name": "call_dynamic_tool",
        "description": (
            "Invoke any tool loaded via `tool_search`. Pass the exact tool `name` "
            "and its JSON `arguments` object from the `tool_search` result."
        ),
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Exact name of the dynamically loaded tool to invoke.",
                },
                "arguments": {
                    "type": "object",
                    "description": "Arguments object matching the loaded tool's schema.",
                },
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        },
    }


def _normalize_input_history(
    raw_input: object,
    namespace_map: dict[str, tuple[str, str]],
) -> tuple[object, bool]:
    """Convert `custom_tool_call*` / `tool_search_*` items for `llama-server`."""
    if not isinstance(raw_input, list):
        return raw_input, False

    normalized: list[object] = []
    seen_dynamic_names: set[str] = set()
    changed = False
    for item in raw_input:
        if not isinstance(item, dict):
            normalized.append(item)
            continue
        item_type = item.get("type")
        if item_type == "custom_tool_call" and item.get("name") == "apply_patch":
            raw_patch = item.get("input") if isinstance(item.get("input"), str) else ""
            normalized.append(
                {
                    "type": "function_call",
                    "status": item.get("status", "completed"),
                    "id": item.get("id", ""),
                    "call_id": item.get("call_id", ""),
                    "name": "apply_patch",
                    "arguments": orjson.dumps({"patch": raw_patch}).decode("utf-8"),
                }
            )
            changed = True
            continue
        if item_type == "custom_tool_call_output":
            converted = dict(item)
            converted["type"] = "function_call_output"
            normalized.append(converted)
            changed = True
            continue
        if item_type == "function_call_output" and not item.get("call_id"):
            # Codex Desktop injects synthetic MCP app-state notifications
            # (`mcp_app_context`, `mcp_app_sessions`, `mcp_app_state`) without a
            # `call_id`; llama-server rejects them with 400 "Cannot determine type of 'item'".
            ns_val = item.get("namespace") if isinstance(item.get("namespace"), str) else ""
            nm_val = item.get("name") if isinstance(item.get("name"), str) else ""
            label = f"{ns_val}.{nm_val}" if ns_val and nm_val else (nm_val or "tool_context")
            raw_out = item.get("output")
            out_text = (
                raw_out
                if isinstance(raw_out, str)
                else orjson.dumps(raw_out if raw_out is not None else "").decode("utf-8")
            )
            converted_msg: dict[str, object] = {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": f"[{label}] {out_text}"}],
            }
            if "id" in item:
                converted_msg["id"] = item["id"]
            normalized.append(converted_msg)
            changed = True
            continue
        if item_type == "tool_search_call":
            raw_args = item.get("arguments")
            args_str = (
                raw_args
                if isinstance(raw_args, str)
                else orjson.dumps(raw_args if raw_args is not None else {}).decode("utf-8")
            )
            normalized.append(
                {
                    "type": "function_call",
                    "status": item.get("status", "completed"),
                    "id": item.get("id", ""),
                    "call_id": item.get("call_id", ""),
                    "name": "tool_search",
                    "arguments": args_str,
                }
            )
            changed = True
            continue
        if item_type == "tool_search_output":
            raw_tools = item.get("tools")
            compact_schemas: list[dict[str, object]] = []
            skipped_names: list[str] = []
            if isinstance(raw_tools, list) and raw_tools:
                flat_tools, _ = _flatten_tool_list(
                    raw_tools,
                    namespace_map,
                    allow_all_namespaces=True,
                )
                for ft in flat_tools:
                    if not isinstance(ft, dict) or not isinstance(ft.get("name"), str):
                        continue
                    ft_name = ft["name"]
                    if ft_name in seen_dynamic_names:
                        skipped_names.append(ft_name)
                        continue
                    seen_dynamic_names.add(ft_name)
                    schema: dict[str, object] = {"name": ft_name}
                    if isinstance(ft.get("description"), str) and ft["description"]:
                        schema["description"] = ft["description"]
                    if isinstance(ft.get("parameters"), dict):
                        schema["parameters"] = ft["parameters"]
                    compact_schemas.append(schema)
            parts: list[str] = []
            if compact_schemas:
                parts.append(
                    "Loaded tools (invoke via `call_dynamic_tool`):\n"
                    + orjson.dumps(compact_schemas).decode("utf-8")
                )
            if skipped_names:
                parts.append(f"Already loaded: {', '.join(skipped_names)}")
            summary = "\n".join(parts) if parts else "No matching tools loaded."
            converted = {
                "type": "function_call_output",
                "call_id": item.get("call_id", ""),
                "output": summary,
            }
            if "id" in item:
                converted["id"] = item["id"]
            normalized.append(converted)
            changed = True
            continue
        ns_name = item.get("namespace")
        sub_name = item.get("name")
        if (
            item_type == "function_call"
            and isinstance(sub_name, str)
            and (
                (isinstance(ns_name, str) and bool(ns_name))
                or sub_name in seen_dynamic_names
            )
        ):
            converted = dict(item)
            converted.pop("namespace", None)
            if isinstance(ns_name, str) and ns_name and not sub_name.startswith(ns_name):
                sep = "" if sub_name.startswith("_") else "_"
                flat_name = f"{ns_name}{sep}{sub_name}"
            else:
                flat_name = sub_name
            raw_args = item.get("arguments")
            if isinstance(raw_args, str):
                try:
                    parsed_args = orjson.loads(raw_args)
                except orjson.JSONDecodeError:
                    parsed_args = {}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                parsed_args = {}
            converted["name"] = "call_dynamic_tool"
            converted["arguments"] = orjson.dumps(
                {"name": flat_name, "arguments": parsed_args}
            ).decode("utf-8")
            normalized.append(converted)
            changed = True
            continue
        normalized.append(item)
    return normalized, changed


def _flatten_tool_list(
    tools: list[object],
    namespace_map: dict[str, tuple[str, str]],
    *,
    allow_all_namespaces: bool = False,
) -> tuple[list[object], bool]:
    """Flatten allowed `namespace` tools and convert `custom | apply_patch` and `tool_search`.

    Returns `(normalized_tools, changed)` and populates `namespace_map` so the
    response translator can restore `function_call.namespace` for Codex Desktop.
    """
    normalized: list[object] = []
    changed = False
    for tool in tools:
        if not isinstance(tool, dict):
            normalized.append(tool)
            continue

        tool_type = tool.get("type")
        if tool_type == "function":
            if tool.get("name") == "write_stdin":
                fixed_tool, tool_changed = _fix_write_stdin_schema(tool)
                normalized.append(fixed_tool)
                if tool_changed:
                    changed = True
            else:
                normalized.append(tool)
            continue

        if tool_type == "tool_search":
            normalized.append(_convert_tool_search_tool())
            normalized.append(_convert_dynamic_tool_dispatcher())
            changed = True
            continue

        if tool_type == "namespace":
            changed = True
            ns_name = tool.get("name")
            if isinstance(ns_name, str) and (
                allow_all_namespaces or ns_name in _ALLOWED_NAMESPACES
            ):
                for sub in tool.get("tools", []):
                    if not isinstance(sub, dict) or sub.get("type") != "function":
                        continue
                    if ns_name == "message_user":
                        if sub.get("name") not in _ALLOWED_NAMESPACE_TOOLS:
                            continue
                        normalized.append(sub)
                    else:
                        # Prefix `mcp__codex_apps__*` tools so Codex Desktop can route them back.
                        sub_name = sub.get("name")
                        if isinstance(sub_name, str) and not sub_name.startswith(ns_name):
                            prefixed = dict(sub)
                            sep = "" if sub_name.startswith("_") else "_"
                            flat_name = f"{ns_name}{sep}{sub_name}"
                            prefixed["name"] = flat_name
                            namespace_map[flat_name] = (ns_name, sub_name)
                            normalized.append(prefixed)
                        else:
                            normalized.append(sub)
            continue

        if tool_type == "custom" and tool.get("name") == "apply_patch":
            normalized.append(_convert_apply_patch_tool(tool))
            changed = True
            continue

        # Drop other unsupported built-in tool types (e.g. `web_search`).
        changed = True

    return normalized, changed


def normalize_tools_payload(raw_body: bytes) -> bytes:
    """Unwrap allowed `namespace` tools into top-level `function` tools."""
    body, _ = normalize_tools_with_map(raw_body)
    return body


def normalize_tools_with_map(raw_body: bytes) -> tuple[bytes, dict[str, tuple[str, str]]]:
    """Unwrap allowed `namespace` tools and return `(body, namespace_map)`.

    `namespace_map` maps each flattened tool name (e.g.
    `"mcp__codex_apps__gmail_get_profile"`) back to
    `("mcp__codex_apps__gmail", "_get_profile")` so the response translator can
    restore `function_call.namespace` for Codex Desktop's tool router.
    """
    namespace_map: dict[str, tuple[str, str]] = {}
    if not raw_body or (
        b'"tools"' not in raw_body
        and b'"custom_tool_call"' not in raw_body
        and b'"custom_tool_call_output"' not in raw_body
        and b'"function_call_output"' not in raw_body
        and b'"namespace"' not in raw_body
        and b'"tool_search"' not in raw_body
        and b'"tool_search_call"' not in raw_body
        and b'"tool_search_output"' not in raw_body
    ):
        return raw_body, namespace_map

    try:
        payload = orjson.loads(raw_body)
    except orjson.JSONDecodeError:
        return raw_body, namespace_map

    if not isinstance(payload, dict):
        return raw_body, namespace_map

    # llama-server rejects requests combining `json_schema` / `response_format` with `tools`.
    text_cfg = payload.get("text")
    has_json_schema = (
        isinstance(text_cfg, dict)
        and isinstance(text_cfg.get("format"), dict)
        and text_cfg["format"].get("type") in {"json_schema", "json_object"}
    ) or bool(payload.get("response_format"))

    tools = payload.get("tools")
    normalized: list[object] = []
    changed = False
    cache_key = payload.get("prompt_cache_key")
    session_key = cache_key if isinstance(cache_key, str) and cache_key else None

    if has_json_schema and "tools" in payload:
        tool_list = payload.get("tools")
        is_metadata_only = payload.get("tool_choice") == "none" or (
            isinstance(tool_list, list) and len(tool_list) <= 1
        )
        if is_metadata_only:
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
            changed = True
        else:
            # Preserve tools on real coding turns; drop conflicting schema format.
            if isinstance(text_cfg, dict) and "format" in text_cfg:
                text_cfg.pop("format", None)
            payload.pop("response_format", None)
            changed = True
    elif isinstance(tools, list) and tools:
        normalized, changed = _flatten_tool_list(tools, namespace_map)

        if changed:
            if normalized:
                payload["tools"] = normalized
            else:
                payload.pop("tools", None)
                payload.pop("tool_choice", None)
        if session_key and normalized:
            _SESSION_FROZEN_TOOLS[session_key] = list(normalized)
    elif session_key and session_key in _SESSION_FROZEN_TOOLS and _is_compaction_request(payload):
        payload["tools"] = list(_SESSION_FROZEN_TOOLS[session_key])
        payload["tool_choice"] = "none"
        changed = True

    new_input, input_changed = _normalize_input_history(
        payload.get("input"),
        namespace_map,
    )
    if input_changed:
        payload["input"] = new_input
        changed = True

    if not changed:
        return raw_body, namespace_map

    return orjson.dumps(payload), namespace_map

