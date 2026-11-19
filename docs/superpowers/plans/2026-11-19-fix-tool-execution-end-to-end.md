# End-to-End Tool Execution & Dynamic Discovery Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the end-to-end tool execution pipeline so `search_tools` cleanly discovers capabilities without triggering `unsupported call: search_tools` errors in Codex CLI, and discovered tools (such as `exec_command` and MCP tools) are dynamically activated in `req_json["tools"]` so the model can invoke them natively.

**Architecture:** 
1. Keep `search_tools` as the initial discovery capability, but inspect conversation history to dynamically activate discovered tool schemas into `req_json["tools"]` for subsequent turns.
2. In `codex/proxy/stream.py` and `codex/proxy/handler.py`, intercept `search_tools` execution so Codex CLI's router does not reject it as unsupported.
3. Allow the model to emit native tool calls for `exec_command` (routed to Codex CLI for native execution) and MCP tools (routed to `GLOBAL_TOOL_REGISTRY` for Python execution).

**Tech Stack:** Python 3.12, pytest, SQLite, OpenAI Responses wire API.

**Spec:** Root-cause analysis from `logs_2.sqlite` and `thread_history_1.sqlite`.

## Global Constraints
- Preserve KV cache prefix where possible, but never hide discovered tools from `req_json["tools"]`.
- Codex CLI native tools (`exec_command`, `apply_patch`) must execute in Codex CLI.
- MCP tools (`subagent`, `gmail`, `web_search`, `whatsapp`, `telegram`) must execute in the Python environment.
- Pass all 12 existing pytest tests plus new test cases.

## Review Focus
1. When `search_tools` returns matches, subsequent turns MUST contain the matching tool schemas in `tools`.
2. When the model invokes `search_tools`, Codex CLI must not crash with `unsupported call: search_tools`.
3. When the model invokes `exec_command`, the tool call is forwarded to Codex CLI and executed.
4. When the model invokes an MCP tool, the tool is executed via `GLOBAL_TOOL_REGISTRY.get_callable()`.
5. Multiple tools discovered in a single `search_tools` query must all be activated simultaneously.

---

### Task 1: Dynamic Tool Activation in `codex/tools/discovery.py`

**Files:**
- Modify: `codex/tools/discovery.py:284-296`
- Test: `tests/test_tool_resolution.py`

**Interfaces:**
- Consumes: `raw_input` (message history), `GLOBAL_TOOL_REGISTRY`
- Produces: `resolve_active_tools_for_request(raw_input, is_responses_api) -> List[Dict[str, Any]]` returning `search_tools` PLUS schemas for all tools discovered in prior turns or active in history.

- [ ] **Step 1: Write failing test in `tests/test_tool_resolution.py`**
Add `test_dynamic_tool_activation_after_search()` verifying that after a `search_tools` output in history mentioning `exec_command`, `resolve_active_tools_for_request()` returns both `search_tools` and `exec_command`.

- [ ] **Step 2: Run test to verify it fails**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_tool_resolution.py -k test_dynamic_tool_activation_after_search -v`
Expected: FAIL (currently only returns `search_tools`).

- [ ] **Step 3: Implement dynamic tool extraction in `resolve_active_tools_for_request`**
Parse `raw_input` for `function_call_output` from `search_tools` or assistant mentions of discovered tools, extract tool names, and look up their full schemas from `GLOBAL_TOOL_REGISTRY`. Append the formatted schemas to the returned list.

- [ ] **Step 4: Run test to verify it passes**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_tool_resolution.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**
```bash
git add codex/tools/discovery.py tests/test_tool_resolution.py
git commit -m "feat(tools): dynamically activate discovered tool schemas in request"
```

---

### Task 2: Intercept & Proxy-Side Resolution for `search_tools`

**Files:**
- Modify: `codex/proxy/handler.py:380-437`, `codex/proxy/stream.py:262-275`
- Test: `tests/test_search_tools_intercept.py`

**Interfaces:**
- Consumes: SSE events from upstream Qwen model
- Produces: Intercepted tool call execution for proxy-internal tools (`search_tools`), preventing Codex CLI router rejection.

- [ ] **Step 1: Write failing test for proxy-side interception**
Create `tests/test_search_tools_intercept.py` verifying that when a `function_call` for `search_tools` is encountered, the proxy handles its output without leaking an unsupported error to Codex CLI.

- [ ] **Step 2: Run test to verify it fails**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_search_tools_intercept.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement proxy interception in `stream.py` / `handler.py`**
In `codex/proxy/handler.py`, ensure that when `search_tools` is executed (either intercepted pre-dispatch or recovered from unsupported status), the resulting output cleanly registers the discovered tools and persists them into the turn's active toolset.

- [ ] **Step 4: Run test to verify it passes**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_search_tools_intercept.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**
```bash
git add codex/proxy/handler.py codex/proxy/stream.py tests/test_search_tools_intercept.py
git commit -m "fix(proxy): intercept and resolve search_tools cleanly without CLI error"
```

---

### Task 3: Client Native Tool Registration (`exec_command`) & MCP Execution Routing

**Files:**
- Modify: `codex/tools/discovery.py:127-138`, `codex/proxy/handler.py:560-585`
- Test: `tests/test_tool_routing.py`

**Interfaces:**
- Consumes: Incoming `tools` list from Codex CLI containing `exec_command`
- Produces: Verified separation between Codex native execution and MCP Python execution.

- [ ] **Step 1: Write test for tool routing separation**
Create `tests/test_tool_routing.py` proving that `exec_command` is recognized as a client-side tool, while MCP tools (`subagent_inspect`, `web_search`) route to Python callables.

- [ ] **Step 2: Run test to verify it fails**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_tool_routing.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement routing and default schemas**
Register standard default schemas for `exec_command` and `apply_patch` in `GLOBAL_TOOL_REGISTRY` if not yet sent by the client, ensuring they are searchable via BM25 and activatable.

- [ ] **Step 4: Run test to verify it passes**
Run: `.\.venv\Scripts\python.exe -m pytest tests/test_tool_routing.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**
```bash
git add codex/tools/discovery.py codex/proxy/handler.py tests/test_tool_routing.py
git commit -m "feat(routing): ensure exec_command and MCP tools have clean execution paths"
```

---

### Task 4: Full Suite Regression Verification & instructions.md Alignment

**Files:**
- Modify: `codex/config/instructions.md`, `C:\Users\teja9\AppData\Roaming\Assistant\instructions.md`
- Test: Full pytest suite across `tests/`

- [ ] **Step 1: Update instructions to clarify tool execution flow**
Update `instructions.md` so the model knows that after searching, discovered tools are natively active and should be invoked with standard tool calls (not pseudo-XML in thinking). Sync to both project and AppData paths.

- [ ] **Step 2: Run all tests in the workspace**
Run: `.\.venv\Scripts\python.exe -m pytest -v`
Expected: All tests PASS.

- [ ] **Step 3: Verification with end-to-end simulation**
Simulate a full turn where user says `check is the exec is it wrkng ornot`, model calls `search_tools('exec_command')`, `exec_command` is activated, and model invokes `exec_command('Get-ChildItem')`.

- [ ] **Step 4: Commit**
```bash
git add codex/config/instructions.md
git commit -m "docs(instructions): clarify tool activation and invocation discipline"
```
