"""Targeted SSE stream translator for `apply_patch` tool calls.

When the proxy converts Codex's freeform `custom | apply_patch` tool into a
standard `function | apply_patch` tool on the request path, `llama-server`
emits `function_call` SSE events with JSON `arguments: "{\"patch\":\"...\"}"`.

Codex CLI expects `custom_tool_call` SSE events with raw patch text in `input`.
`ApplyPatchStreamTranslator` rewrites *only* `apply_patch` events while passing
all other SSE events through untouched.
"""

from __future__ import annotations

import orjson


_WRITE_STDIN_INT_FIELDS = frozenset({"session_id", "yield_time_ms", "max_output_tokens"})


def _coerce_write_stdin_args(raw_args: str) -> str:
    """Coerce integral floats (e.g. `14434.0`) to ints for `write_stdin`."""
    try:
        parsed = orjson.loads(raw_args)
    except orjson.JSONDecodeError:
        return raw_args
    if not isinstance(parsed, dict):
        return raw_args
    changed = False
    for field in _WRITE_STDIN_INT_FIELDS:
        val = parsed.get(field)
        if isinstance(val, float) and val.is_integer():
            parsed[field] = int(val)
            changed = True
    if not changed:
        return raw_args
    return orjson.dumps(parsed).decode("utf-8")


def _extract_patch_text(raw_args: str) -> str:
    """Extract the raw patch string from JSON `{"patch": "..."}` arguments."""
    try:
        parsed = orjson.loads(raw_args)
    except orjson.JSONDecodeError:
        return raw_args
    if isinstance(parsed, dict) and isinstance(parsed.get("patch"), str):
        return parsed["patch"]
    return raw_args


def _format_sse(event_name: str, payload: dict[str, object]) -> bytes:
    """Format a single SSE event block."""
    data = orjson.dumps(payload).decode("utf-8")
    return f"event: {event_name}\ndata: {data}\n\n".encode("utf-8")


def _parse_json_object(raw_args: str) -> dict[str, object]:
    """Parse JSON arguments into a dict, falling back to `{"query": raw_args}`."""
    try:
        parsed = orjson.loads(raw_args)
    except orjson.JSONDecodeError:
        return {"query": raw_args}
    if isinstance(parsed, dict):
        return parsed
    return {"query": raw_args}


def _convert_tool_search_item(item: dict[str, object], args: dict[str, object]) -> dict[str, object]:
    """Convert a `function_call` item for `tool_search` into `tool_search_call`."""
    return {
        "id": item.get("id", ""),
        "type": "tool_search_call",
        "status": item.get("status", "completed"),
        "call_id": item.get("call_id", ""),
        "execution": "client",
        "arguments": args,
    }


def _unwrap_dynamic_tool_item(
    item: dict[str, object],
    raw_args: str,
    namespace_map: dict[str, tuple[str, str]],
) -> dict[str, object]:
    """Unwrap `call_dynamic_tool` back into the target `function_call` item."""
    parsed = _parse_json_object(raw_args)
    target_name = parsed.get("name") if isinstance(parsed.get("name"), str) else ""
    target_args = parsed.get("arguments")
    args_str = (
        target_args
        if isinstance(target_args, str)
        else orjson.dumps(target_args if target_args is not None else {}).decode("utf-8")
    )
    unwrapped: dict[str, object] = {
        "id": item.get("id", ""),
        "type": "function_call",
        "status": item.get("status", "completed"),
        "call_id": item.get("call_id", ""),
        "name": target_name,
        "arguments": args_str,
    }
    mapping = namespace_map.get(target_name)
    if mapping is not None:
        unwrapped["namespace"] = mapping[0]
        unwrapped["name"] = mapping[1]
    return unwrapped


def _convert_output_item(item: dict[str, object], raw_patch: str) -> dict[str, object]:
    """Convert a `function_call` item for `apply_patch` into `custom_tool_call`."""
    return {
        "id": item.get("id", ""),
        "type": "custom_tool_call",
        "status": item.get("status", "completed"),
        "call_id": item.get("call_id", ""),
        "name": "apply_patch",
        "input": raw_patch,
    }


class ApplyPatchStreamTranslator:
    """Stateful line/block SSE translator that rewrites only `apply_patch` calls."""

    def __init__(self, namespace_map: dict[str, tuple[str, str]] | None = None) -> None:
        self._pending = ""
        # Maps `output_index` -> accumulated raw JSON argument fragments.
        self._active_args: dict[int, list[str]] = {}
        # Maps `output_index` / `call_id` -> extracted raw patch string (for `response.completed`).
        self._completed_patches: dict[int, str] = {}
        self._completed_patches_by_id: dict[str, str] = {}
        # Tracks `output_index` values that are `tool_search` calls.
        self._active_tool_search: dict[int, list[str]] = {}
        self._completed_tool_searches: dict[int, dict[str, object]] = {}
        self._completed_tool_searches_by_id: dict[str, dict[str, object]] = {}
        # Tracks `output_index` values that are `call_dynamic_tool` calls.
        self._active_dynamic_calls: dict[int, list[str]] = {}
        self._completed_dynamic_calls: dict[int, str] = {}
        self._completed_dynamic_calls_by_id: dict[str, str] = {}
        # Tracks `output_index` values that are `write_stdin` calls.
        self._active_write_stdin: dict[int, list[str]] = {}
        self._completed_write_stdin_by_id: dict[str, str] = {}
        # Maps flattened tool name -> `(namespace, original_tool_name)`.
        self._namespace_map: dict[str, tuple[str, str]] = namespace_map or {}

    def _restore_namespace(self, item: dict[str, object]) -> dict[str, object] | None:
        """Return a copy of `item` with `namespace` and original `name` restored, or `None`."""
        name = item.get("name")
        if item.get("type") != "function_call" or not isinstance(name, str):
            return None
        mapping = self._namespace_map.get(name)
        if mapping is None:
            return None
        ns_name, orig_name = mapping
        restored = dict(item)
        restored["namespace"] = ns_name
        restored["name"] = orig_name
        return restored

    def feed(self, chunk: bytes) -> bytes:
        """Process an incoming SSE byte chunk and return bytes to forward to Codex."""
        self._pending += chunk.decode("utf-8", errors="replace")
        normalized = self._pending.replace("\r\n", "\n")
        blocks = normalized.split("\n\n")
        self._pending = blocks.pop()

        out: list[bytes] = []
        for block in blocks:
            out.append(self._translate_block(block))
        return b"".join(out)

    def flush(self) -> bytes:
        """Flush any trailing incomplete SSE block at end of stream."""
        if not self._pending:
            return b""
        tail = self._pending
        self._pending = ""
        return tail.encode("utf-8")

    def _translate_block(self, block: str) -> bytes:
        """Rewrite a single SSE block if it belongs to an `apply_patch` call."""
        data_line: str | None = None
        for line in block.split("\n"):
            if line.startswith("data:"):
                data_line = line[5:].strip()
                break

        if not data_line or data_line == "[DONE]":
            return (block + "\n\n").encode("utf-8")

        # Fast-path: skip JSON parsing when no active special call and event is unrelated.
        if (
            not self._active_args
            and not self._active_tool_search
            and not self._active_dynamic_calls
            and not self._active_write_stdin
            and "apply_patch" not in data_line
            and "tool_search" not in data_line
            and "call_dynamic_tool" not in data_line
            and "write_stdin" not in data_line
            and "response.completed" not in data_line
            and not (self._namespace_map and any(k in data_line for k in self._namespace_map))
        ):
            return (block + "\n\n").encode("utf-8")

        try:
            event = orjson.loads(data_line)
        except orjson.JSONDecodeError:
            return (block + "\n\n").encode("utf-8")

        if not isinstance(event, dict):
            return (block + "\n\n").encode("utf-8")

        etype = event.get("type")
        output_index = event.get("output_index")

        if etype == "response.output_item.added" and isinstance(output_index, int):
            item = event.get("item")
            if isinstance(item, dict):
                restored_item = self._restore_namespace(item)
                if restored_item is not None:
                    rewritten = dict(event)
                    rewritten["item"] = restored_item
                    return _format_sse(etype, rewritten)
            if (
                isinstance(item, dict)
                and item.get("type") == "function_call"
                and item.get("name") == "apply_patch"
            ):
                self._active_args[output_index] = []
                rewritten = dict(event)
                rewritten["item"] = {
                    "id": item.get("id", ""),
                    "type": "custom_tool_call",
                    "status": item.get("status", "in_progress"),
                    "call_id": item.get("call_id", ""),
                    "name": "apply_patch",
                    "input": "",
                }
                return _format_sse(etype, rewritten)
            if (
                isinstance(item, dict)
                and item.get("type") == "function_call"
                and item.get("name") == "tool_search"
            ):
                self._active_tool_search[output_index] = []
                rewritten = dict(event)
                rewritten["item"] = {
                    "id": item.get("id", ""),
                    "type": "tool_search_call",
                    "status": item.get("status", "in_progress"),
                    "call_id": item.get("call_id", ""),
                    "execution": "client",
                    "arguments": {},
                }
                return _format_sse(etype, rewritten)

            if (
                isinstance(item, dict)
                and item.get("type") == "function_call"
                and item.get("name") == "write_stdin"
            ):
                self._active_write_stdin[output_index] = []
                return (block + "\n\n").encode("utf-8")

            if (
                isinstance(item, dict)
                and item.get("type") == "function_call"
                and item.get("name") == "call_dynamic_tool"
            ):
                self._active_dynamic_calls[output_index] = []
                return b""

        if (
            etype == "response.function_call_arguments.delta"
            and isinstance(output_index, int)
            and output_index in self._active_write_stdin
        ):
            delta = event.get("delta")
            if isinstance(delta, str):
                self._active_write_stdin[output_index].append(delta)
            return b""

        if (
            etype == "response.function_call_arguments.done"
            and isinstance(output_index, int)
            and output_index in self._active_write_stdin
        ):
            return b""

        if (
            etype == "response.function_call_arguments.delta"
            and isinstance(output_index, int)
            and output_index in self._active_dynamic_calls
        ):
            delta = event.get("delta")
            if isinstance(delta, str):
                self._active_dynamic_calls[output_index].append(delta)
            return b""

        if (
            etype == "response.function_call_arguments.done"
            and isinstance(output_index, int)
            and output_index in self._active_dynamic_calls
        ):
            return b""

        if (
            etype == "response.function_call_arguments.delta"
            and isinstance(output_index, int)
            and output_index in self._active_tool_search
        ):
            delta = event.get("delta")
            if isinstance(delta, str):
                self._active_tool_search[output_index].append(delta)
            return b""

        if (
            etype == "response.function_call_arguments.done"
            and isinstance(output_index, int)
            and output_index in self._active_tool_search
        ):
            return b""

        if (
            etype == "response.function_call_arguments.delta"
            and isinstance(output_index, int)
            and output_index in self._active_args
        ):
            delta = event.get("delta")
            if isinstance(delta, str):
                self._active_args[output_index].append(delta)
            return b""

        if (
            etype == "response.function_call_arguments.done"
            and isinstance(output_index, int)
            and output_index in self._active_args
        ):
            return b""

        if (
            etype == "response.output_item.done"
            and isinstance(output_index, int)
            and output_index not in self._active_args
            and self._namespace_map
        ):
            item = event.get("item")
            if isinstance(item, dict):
                restored_item = self._restore_namespace(item)
                if restored_item is not None:
                    rewritten = dict(event)
                    rewritten["item"] = restored_item
                    return _format_sse(etype, rewritten)

        if (
            etype == "response.output_item.done"
            and isinstance(output_index, int)
            and output_index in self._active_write_stdin
        ):
            item = event.get("item")
            if not isinstance(item, dict):
                return (block + "\n\n").encode("utf-8")
            buffered = "".join(self._active_write_stdin.pop(output_index))
            raw_args = buffered or (
                item.get("arguments") if isinstance(item.get("arguments"), str) else ""
            )
            fixed_args = _coerce_write_stdin_args(raw_args)
            call_id = item.get("call_id")
            if isinstance(call_id, str) and call_id:
                self._completed_write_stdin_by_id[call_id] = fixed_args
            fixed_item = dict(item)
            fixed_item["arguments"] = fixed_args
            delta_evt = _format_sse(
                "response.function_call_arguments.delta",
                {
                    "type": "response.function_call_arguments.delta",
                    "output_index": output_index,
                    "delta": fixed_args,
                },
            )
            done_evt = _format_sse(
                "response.function_call_arguments.done",
                {
                    "type": "response.function_call_arguments.done",
                    "output_index": output_index,
                    "arguments": fixed_args,
                },
            )
            item_done_evt = _format_sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": output_index,
                    "item": fixed_item,
                },
            )
            return delta_evt + done_evt + item_done_evt

        if (
            etype == "response.output_item.done"
            and isinstance(output_index, int)
            and output_index in self._active_dynamic_calls
        ):
            item = event.get("item")
            if not isinstance(item, dict):
                return (block + "\n\n").encode("utf-8")
            buffered = "".join(self._active_dynamic_calls.pop(output_index))
            raw_args = buffered or (
                item.get("arguments") if isinstance(item.get("arguments"), str) else ""
            )
            self._completed_dynamic_calls[output_index] = raw_args
            call_id = item.get("call_id")
            if isinstance(call_id, str) and call_id:
                self._completed_dynamic_calls_by_id[call_id] = raw_args
            unwrapped = _unwrap_dynamic_tool_item(item, raw_args, self._namespace_map)
            added_item = dict(unwrapped)
            added_item["status"] = "in_progress"
            added_item["arguments"] = ""
            added_evt = _format_sse(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": output_index,
                    "item": added_item,
                },
            )
            done_evt = _format_sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": output_index,
                    "item": unwrapped,
                },
            )
            return added_evt + done_evt

        if (
            etype == "response.output_item.done"
            and isinstance(output_index, int)
            and output_index in self._active_tool_search
        ):
            item = event.get("item")
            if not isinstance(item, dict):
                return (block + "\n\n").encode("utf-8")
            buffered = "".join(self._active_tool_search.pop(output_index))
            raw_args = buffered or (
                item.get("arguments") if isinstance(item.get("arguments"), str) else ""
            )
            args = _parse_json_object(raw_args)
            self._completed_tool_searches[output_index] = args
            call_id = item.get("call_id")
            if isinstance(call_id, str) and call_id:
                self._completed_tool_searches_by_id[call_id] = args
            return _format_sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": output_index,
                    "item": _convert_tool_search_item(item, args),
                },
            )

        if (
            etype == "response.output_item.done"
            and isinstance(output_index, int)
            and output_index in self._active_args
        ):
            item = event.get("item")
            if not isinstance(item, dict):
                return (block + "\n\n").encode("utf-8")
            buffered = "".join(self._active_args.pop(output_index))
            raw_args = buffered or (
                item.get("arguments") if isinstance(item.get("arguments"), str) else ""
            )
            patch_text = _extract_patch_text(raw_args)
            self._completed_patches[output_index] = patch_text
            call_id = item.get("call_id")
            if isinstance(call_id, str) and call_id:
                self._completed_patches_by_id[call_id] = patch_text
            item_id = item.get("id", "")

            delta_evt = _format_sse(
                "response.custom_tool_call_input.delta",
                {
                    "type": "response.custom_tool_call_input.delta",
                    "item_id": item_id,
                    "output_index": output_index,
                    "delta": patch_text,
                },
            )
            done_evt = _format_sse(
                "response.custom_tool_call_input.done",
                {
                    "type": "response.custom_tool_call_input.done",
                    "item_id": item_id,
                    "output_index": output_index,
                    "input": patch_text,
                },
            )
            item_done_evt = _format_sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": output_index,
                    "item": _convert_output_item(item, patch_text),
                },
            )
            return delta_evt + done_evt + item_done_evt

        if etype == "response.completed" and (
            self._completed_patches
            or self._completed_patches_by_id
            or self._completed_tool_searches
            or self._completed_tool_searches_by_id
            or self._completed_dynamic_calls
            or self._completed_dynamic_calls_by_id
            or self._completed_write_stdin_by_id
            or self._namespace_map
        ):
            response_obj = event.get("response")
            if isinstance(response_obj, dict) and isinstance(response_obj.get("output"), list):
                new_output = []
                for idx, item in enumerate(response_obj["output"]):
                    call_id = item.get("call_id") if isinstance(item, dict) else None
                    cid = call_id if isinstance(call_id, str) else ""
                    if (
                        isinstance(item, dict)
                        and item.get("type") == "function_call"
                        and item.get("name") == "apply_patch"
                    ):
                        raw_args = (
                            item.get("arguments")
                            if isinstance(item.get("arguments"), str)
                            else ""
                        )
                        patch_text = (
                            self._completed_patches_by_id.get(cid)
                            or self._completed_patches.get(idx)
                            or _extract_patch_text(raw_args)
                        )
                        new_output.append(_convert_output_item(item, patch_text))
                    elif (
                        isinstance(item, dict)
                        and item.get("type") == "function_call"
                        and item.get("name") == "tool_search"
                    ):
                        raw_args = (
                            item.get("arguments")
                            if isinstance(item.get("arguments"), str)
                            else ""
                        )
                        args = (
                            self._completed_tool_searches_by_id.get(cid)
                            or self._completed_tool_searches.get(idx)
                            or _parse_json_object(raw_args)
                        )
                        new_output.append(_convert_tool_search_item(item, args))
                    elif (
                        isinstance(item, dict)
                        and item.get("type") == "function_call"
                        and item.get("name") == "call_dynamic_tool"
                    ):
                        raw_args = (
                            self._completed_dynamic_calls_by_id.get(cid)
                            or self._completed_dynamic_calls.get(idx)
                            or (
                                item.get("arguments")
                                if isinstance(item.get("arguments"), str)
                                else ""
                            )
                        )
                        new_output.append(
                            _unwrap_dynamic_tool_item(item, raw_args, self._namespace_map)
                        )
                    elif (
                        isinstance(item, dict)
                        and item.get("type") == "function_call"
                        and item.get("name") == "write_stdin"
                    ):
                        raw_args = (
                            item.get("arguments")
                            if isinstance(item.get("arguments"), str)
                            else ""
                        )
                        fixed_item = dict(item)
                        fixed_item["arguments"] = (
                            self._completed_write_stdin_by_id.get(cid)
                            or _coerce_write_stdin_args(raw_args)
                        )
                        new_output.append(fixed_item)
                    elif isinstance(item, dict):
                        restored_item = self._restore_namespace(item)
                        new_output.append(restored_item if restored_item is not None else item)
                    else:
                        new_output.append(item)
                rewritten_response = dict(response_obj)
                rewritten_response["output"] = new_output
                rewritten = dict(event)
                rewritten["response"] = rewritten_response
                return _format_sse(etype, rewritten)

        return (block + "\n\n").encode("utf-8")

