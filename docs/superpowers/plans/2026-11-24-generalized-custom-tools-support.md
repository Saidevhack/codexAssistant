# Generalized Custom Tools Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate all hardcoded `apply_patch` assumptions in the proxy by establishing a dynamic, generic custom tool subsystem where any tool defined or registered as `type: "custom"` (or using a grammar format) is handled natively via Codex CLI's `custom_tool_call` wire protocol (`custom_tool_call`, raw `input`, streaming deltas, and zero server-side execution).

**Architecture:** 
1. Generalize custom tool detection in `codex/tools/discovery.py` and `codex/proxy/stream.py` to inspect dynamic tool registries, schemas (`type == "custom"` / grammar formats), and well-known custom tools (`exec`, `apply_patch`).
2. Provide a generic raw input extractor (`extract_raw_custom_tool_input`) and SSE stream generator (`emit_native_custom_tool`) in `codex/proxy/stream.py`.
3. Generalize `transform_responses_stream` (Mode A & Mode B) to route any custom tool through `emit_native_custom_tool`.
4. Update `codex/proxy/handler.py` so that server-side execution blocking universally skips all custom tools (`not is_custom_tool(fn_name)`).

**Tech Stack:** Python 3.12, pytest, SSE (Server-Sent Events), JSON schema, Codex CLI v0.170.0 protocol.

**Spec:** User request: "dont hardcode to Apply patch as applied patch is actually one of the custom to there is a lot of custom tools for all of the custom tools. You can directly allow this instead of only apply"

## Global Constraints
- Zero hardcoding of `apply_patch` as the only custom tool: any tool with `type: "custom"` or grammar format must be treated identically.
- Backward compatibility: `extract_raw_patch` and `emit_native_apply_patch` must remain available as wrappers for existing tests and callers.
- Client-side execution ownership: Custom tools are executed by the Codex CLI runtime; proxy server-side execution must never execute them.
- KV-Cache preservation: Client-recorded `custom_tool_call` items in conversation history must continue to be rewrapped into upstream `call_tool`.
- Strict TDD (RED -> GREEN -> REFACTOR) across all tasks.

## Review Focus
1. Arbitrary custom tool schema registered at runtime with `{"type": "custom", "name": "my_tool"}` correctly identified by `is_custom_tool`.
2. Freeform string arguments vs JSON string arguments vs dict arguments correctly parsed by `extract_raw_custom_tool_input`.
3. SSE stream for arbitrary custom tools emits valid `response.output_item.added`, `response.custom_tool_call_input.delta`, `response.custom_tool_call_input.done`, and `response.output_item.done` with `type: "custom_tool_call"`.
4. Upstream `call_tool` wrapping an arbitrary custom tool correctly unwraps into `custom_tool_call` without losing raw input.
5. All 23 existing unit and integration tests in `test_apply_patch_*.py` continue to pass with 0 regressions.

---

### Task 1: Dynamic Custom Tool Classification & Registry Resolution

**Files:**
- Modify: `codex/tools/discovery.py`
- Modify: `codex/proxy/stream.py`
- Test: `tests/test_generalized_custom_tools.py`

**Interfaces:**
- Produces: `is_custom_tool(name: str, registry: Optional[ToolRegistry] = None) -> bool`
- Consumes: `GLOBAL_TOOL_REGISTRY`, `_load_core_tools_catalog()`

- [x] **Step 1: Write failing tests for dynamic custom tool detection**
Create `tests/test_generalized_custom_tools.py` testing:
- Well-known custom tools: `exec`, `apply_patch` return True.
- Core catalog custom tools (`apply_patch` in JSON catalog) return True.
- Dynamic tool registered in `ToolRegistry` with `type: "custom"` returns True.
- Dynamic tool registered with grammar format returns True.
- Standard function tool (e.g., `exec_command`, `write_stdin`, `search_tools`) returns False.
- Custom tools are recognized as client tools in `is_internal_proxy_tool` (returns False).

- [x] **Step 2: Run test to verify it fails**
Run: `python -m pytest tests/test_generalized_custom_tools.py::test_dynamic_custom_tool_detection -v`
Expected: FAIL

- [x] **Step 3: Implement dynamic `is_custom_tool` in `codex/tools/discovery.py` and `codex/proxy/stream.py`**
In `codex/tools/discovery.py`:
```python
def is_custom_tool(name: str, registry: Optional[ToolRegistry] = None) -> bool:
    if not name or not isinstance(name, str):
        return False
    if name in ("exec", "apply_patch"):
        return True
    reg = registry or GLOBAL_TOOL_REGISTRY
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
```
In `codex/proxy/stream.py`: import or delegate `is_custom_tool` to `codex.tools.discovery.is_custom_tool`.

- [x] **Step 4: Run test to verify it passes**
Run: `python -m pytest tests/test_generalized_custom_tools.py::test_dynamic_custom_tool_detection -v`
Expected: PASS

- [x] **Step 5: Run existing tests to verify no regressions**
Run: `python -m pytest tests/test_apply_patch_custom_tool.py tests/test_apply_patch_native_stream.py -v`
Expected: PASS

---

### Task 2: Generic Input Extractor and SSE Custom Tool Stream Generator

**Files:**
- Modify: `codex/proxy/stream.py`
- Test: `tests/test_generalized_custom_tools.py`

**Interfaces:**
- Produces: `extract_raw_custom_tool_input(name: str, arguments: Any) -> str`
- Produces: `emit_native_custom_tool(name: str, raw_input: str, call_id: str, item_id: Optional[str] = None, output_index: int = 0) -> Generator[str, None, None]`
- Produces: `emit_native_apply_patch(patch: str, call_id: str, item_id: Optional[str] = None, output_index: int = 0)` (wrapper)

- [x] **Step 1: Write failing tests for generic raw input extraction and SSE generator**
Add tests to `tests/test_generalized_custom_tools.py`:
- `test_extract_raw_custom_tool_input`:
  - `apply_patch` delegates to `extract_raw_patch`.
  - Generic custom tool with `{"input": "raw_code"}` returns `"raw_code"`.
  - Generic custom tool with `{"code": "print('hello')"}` returns `"print('hello')"`.
  - Generic custom tool with string returns raw string.
  - Generic custom tool nested in `{"tool_name": "...", "arguments": ...}` extracts inner input.
- `test_emit_native_custom_tool`:
  - Verifies generated SSE stream contains `response.output_item.added` with `name`, `type: "custom_tool_call"`, `call_id`.
  - Verifies `response.custom_tool_call_input.delta` chunks.
  - Verifies `response.custom_tool_call_input.done` with complete `input`.
  - Verifies `response.output_item.done` with `status: "completed"`.

- [x] **Step 2: Run test to verify it fails**
Run: `python -m pytest tests/test_generalized_custom_tools.py::test_extract_raw_custom_tool_input tests/test_generalized_custom_tools.py::test_emit_native_custom_tool -v`
Expected: FAIL

- [x] **Step 3: Implement `extract_raw_custom_tool_input` and `emit_native_custom_tool` in `codex/proxy/stream.py`**
Implement the generalized extractor and SSE emitter. Refactor `emit_native_apply_patch` to call `emit_native_custom_tool("apply_patch", ...)`.

- [x] **Step 4: Run test to verify it passes**
Run: `python -m pytest tests/test_generalized_custom_tools.py::test_extract_raw_custom_tool_input tests/test_generalized_custom_tools.py::test_emit_native_custom_tool -v`
Expected: PASS

- [x] **Step 5: Verify existing patch stream tests pass**
Run: `python -m pytest tests/test_apply_patch_native_stream.py -v`
Expected: PASS (all 7 pass)

---

### Task 3: Stream Transformer Generalization (Mode A & Mode B) and Unwrapping

**Files:**
- Modify: `codex/proxy/stream.py`
- Test: `tests/test_generalized_custom_tools.py`

**Interfaces:**
- Modifies: `_convert_to_custom_tool_call`, `_unwrap_call_tool`, `transform_responses_stream`

- [x] **Step 1: Write failing tests for generic custom tool stream transformation**
Add tests to `tests/test_generalized_custom_tools.py`:
- Test `_unwrap_call_tool` for an arbitrary custom tool (e.g. `js_sandbox`) produces `custom_tool_call` with `input`.
- Test `transform_responses_stream` in Mode A (thinking disabled) for an arbitrary custom tool:
  - Verifies SSE output items are `custom_tool_call`, with streaming `custom_tool_call_input.delta`.
- Test `transform_responses_stream` in Mode B (thinking enabled) for an arbitrary custom tool:
  - Verifies thinking banner is displayed, followed by native `custom_tool_call` SSE frames.

- [x] **Step 2: Run test to verify it fails**
Run: `python -m pytest tests/test_generalized_custom_tools.py::test_generic_custom_tool_stream_mode_a tests/test_generalized_custom_tools.py::test_generic_custom_tool_stream_mode_b -v`
Expected: FAIL

- [x] **Step 3: Generalize `_unwrap_call_tool`, `_convert_to_custom_tool_call`, and `transform_responses_stream`**
In `codex/proxy/stream.py`:
- In `_convert_to_custom_tool_call`: use `extract_raw_custom_tool_input(name, raw_input)`.
- In `_unwrap_call_tool`: if `is_custom_tool(tool_name)`, convert directly to `custom_tool_call` with `extract_raw_custom_tool_input`.
- In `transform_responses_stream`: replace all `apply_patch` special cases with generic `is_custom_tool(name)` dispatch to `emit_native_custom_tool(name, ...)`.

- [x] **Step 4: Run test to verify it passes**
Run: `python -m pytest tests/test_generalized_custom_tools.py::test_generic_custom_tool_stream_mode_a tests/test_generalized_custom_tools.py::test_generic_custom_tool_stream_mode_b -v`
Expected: PASS

- [x] **Step 5: Run all patch and stream tests**
Run: `python -m pytest tests/test_apply_patch_*.py tests/test_generalized_custom_tools.py -v`
Expected: PASS

---

### Task 4: Handler Generalization & Server Execution Guard

**Files:**
- Modify: `codex/proxy/handler.py`
- Modify: `codex/tools/discovery.py`
- Test: `tests/test_generalized_custom_tools.py`

**Interfaces:**
- Modifies: `codex/proxy/handler.py` (lines 569, 727, `execute_tool`)

- [x] **Step 1: Write failing tests for handler server-side execution guard**
Add tests to `tests/test_generalized_custom_tools.py`:
- Register a mock custom tool `test_custom_runner`.
- Verify that when the client sends a turn containing `test_custom_runner`, the proxy does NOT execute it server-side.
- Verify `is_internal_proxy_tool("test_custom_runner")` is False.
- Verify `rewrap_history_tool_calls` preserves `custom_tool_call` for `test_custom_runner`.

- [x] **Step 2: Run test to verify it fails**
Run: `python -m pytest tests/test_generalized_custom_tools.py::test_handler_skips_server_execution_for_all_custom_tools -v`
Expected: FAIL

- [x] **Step 3: Update `codex/proxy/handler.py` and `codex/tools/discovery.py`**
In `codex/proxy/handler.py`:
- Replace `fn_name != "apply_patch"` with `not is_custom_tool(fn_name)` in both `/v1/responses` and `/v1/chat/completions` request processing routes.
In `codex/tools/discovery.py`:
- In `execute_tool`: if `is_custom_tool(name)`: return None (or log that custom tools are client-executed).

- [x] **Step 4: Run test to verify it passes**
Run: `python -m pytest tests/test_generalized_custom_tools.py::test_handler_skips_server_execution_for_all_custom_tools -v`
Expected: PASS

---

### Task 5: End-to-End Multi-Turn Verification Across Full Suite

**Files:**
- Run: all tests in `tests/`
- Verify: zero regressions, end-to-end custom tool flow

- [x] **Step 1: Run complete test suite**
Run: `python -m pytest tests/test_apply_patch_custom_tool.py tests/test_apply_patch_native_stream.py tests/test_apply_patch_history_translation.py tests/test_apply_patch_e2e_flow.py tests/test_generalized_custom_tools.py -v`
Expected: All tests PASS with 100% green status.

- [x] **Step 2: Verification summary**
Provide terminal execution output proving that all custom tools are dynamically recognized and handled without any hardcoded exceptions.
