# Implementation Plan: Codex CLI Native apply_patch — Wire Protocol & TUI Integration

## 1. Architectural Comparison: Previous vs. New Native Design

### Previous Implementation (Server-Side Execution Workaround)
```
[Upstream Model] 
       │ 
       ▼ emits call_tool("apply_patch", ...)
[Python Proxy: stream.py]
       │ • Force unwrapped to standard function_call
       │ • is_custom_tool("apply_patch") -> False
       ▼
[Codex CLI (codex.exe)]
       │ • Serde router does not recognize apply_patch as a client tool
       │ • Emits: "unsupported call: apply_patch"
       ▼
[Python Proxy: handler.py]
       │ • Intercepts "unsupported call: apply_patch"
       │ • Calls codex/tools/patch_engine.py locally
       │ • Writes files to disk in Python
       │ • Injects textual output: "Success. Modified the following files: ..."
       ▼
[Codex CLI Terminal]
       ❌ Never receives custom_tool_call
       ❌ Never invokes internal Rust ApplyPatchHandler
       ❌ Zero red/green diff preview in Ratatui/crossterm
       ❌ Zero interactive patch approval prompt
```

### New Native Implementation (True Protocol Translation & Client-Side Execution)
```
[Upstream Model (Qwen)]
       │ 
       ▼ emits apply_patch(input="*** Begin Patch\n...") or call_tool(...)
[Python Proxy: stream.py]
       │ • Extracts raw patch string without JSON escaping
       │ • Emits SSE: response.output_item.added (type: "custom_tool_call")
       │ • Streams SSE: response.custom_tool_call_input.delta (line by line)
       │ • Emits SSE: response.custom_tool_call_input.done
       │ • Emits SSE: response.output_item.done (type: "custom_tool_call", status: "completed")
       ▼
[Codex CLI (codex.exe)]
       │ • Rust SSE decoder converts events to ResponseEvent::ToolCallInputDelta
       │ • Internal StreamingPatchParser processes hunks in real-time
       │ • ✅ Renders line-by-line red deletions (-) and green insertions (+) in TUI
       │ • Evaluates sandbox/permissions & prompts user for approval if required
       │ • Executes the patch locally on the workspace disk!
       │ • Generates next-turn item: {"type": "custom_tool_call_output", "call_id": "...", "output": "..."}
       ▼
[Python Proxy: handler.py]
       │ • Does NOT write files (proxy is purely a protocol translator)
       │ • Translates custom_tool_call and custom_tool_call_output into upstream format
       ▼
[Upstream Model (Qwen)]
       • Receives real client verification and continues reasoning
```

---

## 2. Phase-by-Phase Plan

### Phase 1: Native Custom Tool SSE Emitter (`codex/proxy/stream.py`)
- **Goal:** Transform upstream patch generation into native Codex CLI `custom_tool_call` SSE events.
- **Tasks:**
  1. Define `extract_raw_patch(arguments)`:
     - Handles raw string, dictionary with `input` or `patch`, or nested `call_tool` arguments.
     - Validates `*** Begin Patch` start and `*** End Patch` end markers.
     - Preserves exact indentation, newlines, and patch grammar.
  2. Implement `emit_native_apply_patch(patch_text, call_id, item_id, output_index)`:
     - Yield `response.output_item.added`:
       `{"type": "response.output_item.added", "output_index": 0, "item": {"id": item_id, "type": "custom_tool_call", "call_id": call_id, "name": "apply_patch", "status": "in_progress", "input": ""}}`
     - Yield line-by-line `response.custom_tool_call_input.delta`:
       `{"type": "response.custom_tool_call_input.delta", "item_id": item_id, "call_id": call_id, "output_index": 0, "delta": line}`
     - Yield `response.custom_tool_call_input.done`:
       `{"type": "response.custom_tool_call_input.done", "item_id": item_id, "output_index": 0, "input": patch_text}`
     - Yield `response.output_item.done`:
       `{"type": "response.output_item.done", "output_index": 0, "item": {"id": item_id, "type": "custom_tool_call", "call_id": call_id, "name": "apply_patch", "status": "completed", "input": patch_text}}`
  3. Update `transform_responses_stream`:
     - When an upstream tool call is `apply_patch` (or `call_tool` wrapping `apply_patch`), buffer/extract the patch and stream via `emit_native_apply_patch`.
     - Ensure `is_custom_tool("apply_patch")` is properly recognized for custom-tool wire framing.

---

### Phase 2: History & Bidirectional Request Translation (`codex/proxy/handler.py`)
- **Goal:** Handle Codex CLI's incoming `custom_tool_call` and `custom_tool_call_output` items without executing them on the server side.
- **Tasks:**
  1. Remove server-side execution of `apply_patch`:
     - Delete `apply_patch` from `needs_execution` in `handler.py`. The proxy must **never** modify files for `apply_patch` because Codex CLI owns local execution.
     - Keep `patch_engine.py` as an internal fallback/testing utility only.
  2. Translate incoming history for upstream models:
     - When `req_json["input"]` contains `type: "custom_tool_call"` with `name: "apply_patch"`, convert it to upstream Chat Completions / Responses tool call format (`function_call` with arguments `{"input": item["input"]}`).
     - When `req_json["input"]` contains `type: "custom_tool_call_output"`, translate it to upstream tool output (`role: "tool"` or `function_call_output`).
  3. Ensure call IDs and item IDs remain consistent across turns.

---

### Phase 3: Schema Advertisement & Tool Exposure (`codex/tools/discovery.py`)
- **Goal:** Ensure both downstream Codex CLI and upstream LLMs receive their preferred schema formats.
- **Tasks:**
  1. Downstream (Codex CLI):
     - Advertise `apply_patch` with `type: "custom"`, `format: {"type": "grammar", "syntax": "lark"}` as defined in `apply_patch.lark`.
  2. Upstream (Qwen / OpenAI compatibility):
     - Expose compatible function schema:
       ```json
       {
         "type": "function",
         "function": {
           "name": "apply_patch",
           "description": "Apply a file patch using Codex patch syntax. The input must start with *** Begin Patch and end with *** End Patch.",
           "parameters": {
             "type": "object",
             "properties": {
               "input": {
                 "type": "string",
                 "description": "Complete raw Codex patch text"
               }
             },
             "required": ["input"],
             "additionalProperties": false
           }
         }
       }
       ```

---

### Phase 4: Automated Testing & Verification
- **Goal:** Guarantee complete protocol compliance and regression prevention.
- **Tasks:**
  1. Unit tests in `tests/test_apply_patch_native_stream.py`:
     - Test `extract_raw_patch` with various inputs (raw string, JSON object, nested `call_tool`).
     - Test `emit_native_apply_patch` yields exact SSE event sequence:
       - `response.output_item.added` (type: `custom_tool_call`)
       - `response.custom_tool_call_input.delta`
       - `response.custom_tool_call_input.done`
       - `response.output_item.done`
     - Verify zero filesystem operations are performed by the stream generator.
  2. History translation tests in `tests/test_apply_patch_history_translation.py`:
     - Verify `custom_tool_call` from Codex CLI translates cleanly into upstream assistant tool calls.
     - Verify `custom_tool_call_output` from Codex CLI translates into upstream tool outputs.
     - Verify proxy does NOT intercept or re-execute `apply_patch`.
  3. Live CLI integration test:
     - Run against a test file `demo.py` and confirm Codex CLI's native diff rendering and local disk modification.
