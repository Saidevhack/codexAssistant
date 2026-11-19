# Dynamic Tool Discovery & KV Cache Preservation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement fully dynamic, zero-hardcoded tool discovery and execution with 100% prefix KV cache preservation for Codex CLI native tools (`exec_command`, `apply_patch`) and future modular extensions, completely eliminating KV cache invalidation across conversation turns.

**Architecture:** 
1. **Frozen Prefix at Token 0**: Top-level API `tools` array is permanently invariant (exposing strictly `search_tools` as the sole top-level discovery gateway), preventing Jinja from regenerating the system prompt and invalidating the KV cache.
2. **Turn-Level Deferred Discovery**: Discovered tool schemas (filtered against `NOISY_CLIENT_TOOLS`) are injected at the tail of the conversation exclusively inside `function_call_output`, appending new tokens without mutating historical prefix tokens.
3. **Leaked XML Tool Call Extraction**: Real-time extraction of `<tool_call>` syntax from streaming deltas and upstream responses, converting Qwen XML tool representations into clean tool events without terminal leaks.
4. **Dual Execution Routing**: Discovered native client tools (`exec_command`, `apply_patch`) are executed locally by Codex CLI, proxy-internal tools (`search_tools`) are intercepted and resolved by the Python proxy, and modular tools are resolved dynamically via `GLOBAL_TOOL_REGISTRY`.
5. **Dynamic Token Budgets**: Dynamic configuration of `MAX_TOKENS`, `MAX_OUTPUT_TOKENS`, and `MODEL_TEMPERATURE` from runtime environment.

**Tech Stack:** Python 3.12, pytest, OpenAI Responses wire API, Jinja2 Qwen chat templates, llama-server C++.

**Spec:** Dynamic Tool Architecture & KV Cache Preservation Specification.

## Global Constraints
- Zero hardcoded tool-specific branching: all tool lookup, scoring, and formatting must operate on dynamic schema objects and `ToolRegistry`.
- Top-level `req_json["tools"]` must never mutate across turns within an active conversation session (strictly `[search_tools]`).
- Codex CLI native tools (`exec_command`, `apply_patch`) must execute in Codex CLI without being intercepted as errors.
- Noisy client tools (`NOISY_CLIENT_TOOLS`: `write_stdin`, `create_goal`, `list_mcp_resources`, etc.) must be dynamically filtered out from tool resolution.
- Pass the full pytest test suite across all test files in `tests/`.

## Review Focus
1. When `search_tools` returns matches, the top-level `req_json["tools"]` array must remain unchanged to preserve KV cache prefix.
2. When the model invokes `search_tools`, Codex CLI must not crash with `unsupported call: search_tools`.
3. Discovered tools must appear dynamically in `function_call_output` with `tools_attached`, `directive`, and executable XML invocation templates.
4. Codex CLI native tools (`exec_command`, `apply_patch`) must execute natively in Codex CLI when invoked.
5. Filtered/blocked tools must never be returned in search results or exposed in schemas.

---

### Task 1: Invariant Top-Level Tool Schema & Tool Classification (`is_internal_proxy_tool`)

**Files:**
- Modify: `codex/tools/discovery.py:25-35, 305-331`
- Test: `tests/test_proxy_internal_tool_resolution.py`, `tests/test_tool_resolution.py`

**Interfaces:**
- Consumes: `raw_input`, `is_responses_api: bool`, `GLOBAL_TOOL_REGISTRY`
- Produces:
  - `is_internal_proxy_tool(name: str) -> bool`: returns `False` for client-native tools (`exec_command`, `apply_patch`), and `True` for `search_tools` and registry MCP tools.
  - `resolve_active_tools_for_request(raw_input, is_responses_api) -> List[Dict[str, Any]]`: returns strictly `[search_tools]` at Token 0 to preserve the KV cache prefix completely.

- [x] **Step 1: Write test verifying `is_internal_proxy_tool` and invariant tools**
Verify in `tests/test_proxy_internal_tool_resolution.py` that `is_internal_proxy_tool` correctly classifies client vs internal tools, and `resolve_active_tools_for_request()` returns only `["search_tools"]`.

- [x] **Step 2: Run test to verify it fails**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_proxy_internal_tool_resolution.py -v`
Expected: FAIL (missing `is_internal_proxy_tool`).

- [x] **Step 3: Implement `is_internal_proxy_tool` and invariant schema in `codex/tools/discovery.py`**
Implement:
```python
CLIENT_NATIVE_TOOLS = {"exec_command", "apply_patch"}

def is_internal_proxy_tool(name: str) -> bool:
    if not name:
        return False
    if name in CLIENT_NATIVE_TOOLS:
        return False
    return True
```
And enforce that `resolve_active_tools_for_request()` returns strictly `[search_tools]` schema.

- [x] **Step 4: Run test to verify it passes**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_proxy_internal_tool_resolution.py -k test_is_internal_proxy_tool_classification -v`
Expected: PASS.

- [x] **Step 5: Commit**
```bash
git add codex/tools/discovery.py
git commit -m "feat(tools): add is_internal_proxy_tool and enforce invariant top-level tool schema"
```

---

### Task 2: Deferred In-Context Tool Schema & XML Invocation Template Generation

**Files:**
- Modify: `codex/tools/discovery.py:270-305`
- Test: `tests/test_deferred_tools.py`, `tests/test_proxy_internal_tool_resolution.py`

**Interfaces:**
- Consumes: `query: str`, `page: int`, `registry: ToolRegistry`
- Produces: `execute_custom_tool("search_tools", args_dict) -> str` returning JSON payload with:
  - `status`: `"activated"`
  - `tools_attached`: list of tool names found
  - `directive`: prompt instruction confirming tools are attached and instructing model to proceed directly to invocation
  - `matches`: list of matching tools containing `invocation_template` with XML `<tool_call><function=...><parameter=...>` syntax.

- [x] **Step 1: Verify failing tests for deferred tool output format**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_deferred_tools.py -k test_search_tools_returns_exact_invocation_syntax -v`
Expected: FAIL.

- [x] **Step 2: Implement dynamic XML invocation template generator in `execute_custom_tool`**
Format each discovered tool's parameter properties into sample `<parameter=param_name>value</parameter>` blocks nested inside `<function=name>`.
Build directive: `"Discovered capabilities: {names}. All tools are NOW ATTACHED. Do NOT call search_tools again. Proceed directly to call the required capability."`

- [x] **Step 3: Run test to verify it passes**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_deferred_tools.py -k test_search_tools_returns_exact_invocation_syntax -v`
Expected: PASS.

- [x] **Step 4: Commit**
```bash
git add codex/tools/discovery.py
git commit -m "feat(tools): generate rich XML invocation templates in search_tools output"
```

---

### Task 3: Streaming Qwen XML Tool Call Extraction (`extract_leaked_tools`)

**Files:**
- Modify: `codex/proxy/stream.py:12-48`
- Test: `tests/test_deferred_tools.py`, `tests/test_proxy_internal_tool_resolution.py`

**Interfaces:**
- Consumes: `text: str` (raw model generation output or delta)
- Produces: `extract_leaked_tools(text: str) -> Tuple[str, List[Tuple[str, str]]]`:
  - Returns `(clean_text, [(tool_name, args_json), ...])`
  - Extracts both XML format (`<tool_call><function=name><parameter=key>val</parameter></function></tool_call>`) and JSON format (`<tool_call>{"name": ..., "arguments": ...}</tool_call>`).

- [x] **Step 1: Verify failing test in `test_deferred_tools.py`**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_deferred_tools.py -k test_extract_leaked_tools_handles_qwen_xml_format -v`
Expected: FAIL (missing `extract_leaked_tools`).

- [x] **Step 2: Implement `extract_leaked_tools` in `codex/proxy/stream.py`**
Use regex extraction for `<tool_call>` blocks. Parse parameter blocks into key-value dictionaries and dump to JSON string. Clean the `<tool_call>` blocks from the returned text.

- [x] **Step 3: Run test to verify it passes**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_deferred_tools.py -k test_extract_leaked_tools_handles_qwen_xml_format -v`
Expected: PASS.

- [x] **Step 4: Commit**
```bash
git add codex/proxy/stream.py
git commit -m "feat(stream): implement extract_leaked_tools for Qwen XML and JSON tool calls"
```

---

### Task 4: Dynamic Token Budgets & Request Sanitization in `handler.py`

**Files:**
- Modify: `codex/proxy/handler.py:260-275`
- Test: `tests/test_token_budgets.py`

**Interfaces:**
- Consumes: `os.environ` (`MAX_TOKENS`, `MODEL_TEMPERATURE`), `req_json`
- Produces: Populated `req_json["max_tokens"]`, `req_json["max_output_tokens"]`, and `req_json["temperature"]` when set in environment.

- [x] **Step 1: Verify failing test in `test_token_budgets.py`**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_token_budgets.py -k test_main_agent_dynamic_token_budget_slot_0 -v`
Expected: FAIL (missing `max_tokens` in sanitized request).

- [x] **Step 2: Implement dynamic environment budget extraction in `sanitize_upstream_request`**
Read `MAX_TOKENS` and `MODEL_TEMPERATURE` from `os.environ`. If present, convert to `int` / `float` and assign to `req_json`.

- [x] **Step 3: Run test to verify it passes**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_token_budgets.py -v`
Expected: PASS.

- [x] **Step 4: Commit**
```bash
git add codex/proxy/handler.py
git commit -m "feat(proxy): support dynamic MAX_TOKENS and MODEL_TEMPERATURE injection"
```

---

### Task 5: Routing & Pass-Through Execution in `handler.py`

**Files:**
- Modify: `codex/proxy/handler.py:345-375, 465-490`
- Test: `tests/test_tool_routing.py`

**Interfaces:**
- Consumes: Incoming `function_call_output` items
- Produces: Correct differentiation between client-native tools and proxy-internal tools using `is_internal_proxy_tool()`.

- [x] **Step 1: Verify failing test in `test_tool_routing.py`**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_tool_routing.py -v`
Expected: FAIL.

- [x] **Step 2: Implement dynamic routing with `is_internal_proxy_tool` in `handler.py`**
In `function_call_output` interceptor:
- If `is_internal_proxy_tool(fn_name)` is True: execute locally and populate output.
- If `is_internal_proxy_tool(fn_name)` is False: preserve client output verbatim.

- [x] **Step 3: Run test to verify it passes**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_tool_routing.py -v`
Expected: PASS.

- [x] **Step 4: Commit**
```bash
git add codex/proxy/handler.py
git commit -m "fix(proxy): cleanly separate client-native tool outputs from proxy-internal executions"
```

---

### Task 6: Full Suite Regression Verification

**Files:**
- Test: All tests in `tests/`

- [x] **Step 1: Run the complete pytest test suite**
Run: `.\.venv\Scripts\python.exe -m pytest -v`
Expected: All tests PASS.

- [x] **Step 2: Commit final verification**
```bash
git commit --allow-empty -m "chore: verify full dynamic tool discovery and KV cache preservation suite"
```
