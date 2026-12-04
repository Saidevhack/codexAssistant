# Plan Mode, Native TODO Tracking & Instruction Optimization Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable official Codex CLI v0.172.0 Plan Mode (`<collaboration_mode>` + `<proposed_plan>`), native `update_plan` TODO tracking, and `request_user_input` human-in-the-loop prompts; eliminate `search_tools` JSON payload bloat; and refine `codex/config/instructions.md` using Claude Code + OpenAI Codex anti-drift architecture—while leaving all subagent runtime/prompt code untouched.

**Architecture:** Preserve a Two-Zone cache-safe system prompt in `codex/proxy/handler.py`: static `instructions.md` sits at Token 0 for 100% KV cache affinity in Default mode, while active Plan Mode `<collaboration_mode>` signals are detected from incoming `developer` messages and appended as a compact dynamic tail only when Plan Mode is active. Native client tools `update_plan` and `request_user_input` are registered in `codex_core_coding_tools_schema.json`, enabled in `codex_profile.toml` / `probe.py`, and dispatched cleanly as client `function_call` items. `execute_tool("search_tools", ...)` serializes compact single-copy schemas without duplicate keys or redundant verbose fields.

**Tech Stack:** Python 3.12, OpenAI Codex CLI v0.172.0 (`codex.exe`), pytest, JSON Schema Draft-07.

## Global Constraints

- **No subagent changes:** Do NOT modify `codex/config/worker_instructions.py`, `codex/tools/subagent_runner.py`, `codex/tools/subagent_state.py`, `agent_message` handling, or `collaboration` namespace streaming.
- **Zero hardcoding:** No brittle command prescriptions, arbitrary character caps, or alias hacks; adhere strictly to verified Codex CLI v0.172.0 wire/TOML specs.
- **KV cache protection:** Default-mode `instructions` prefix must remain static across turns.
- **Backward compatibility:** `search_tools()` Python return dict must still include `"matches"` so existing pipeline tests remain green.

## Review Focus

- Incoming `<collaboration_mode>` in `developer` messages for **Default** mode must NOT bloat `instructions` or break Token-0 KV cache, while **Plan** mode must reliably inject the dynamic Plan Mode directive.
- `<proposed_plan>...</proposed_plan>` tags in assistant responses must stream untouched through `stream.py` into `output_text`.
- `update_plan` and `request_user_input` must be classified as client-native tools (`is_internal_proxy_tool(...) is False`), never intercepted as server proxy tools or custom tools.
- `execute_tool("search_tools", ...)` compact JSON must still parse cleanly via `json.loads()` and include `tools`, `query`, `page`, and `total_matches` without duplicate tool arrays.
- `codex_profile.toml` and `sync_config_with_live_model()` must emit valid TOML keys (`[features] default_mode_request_user_input = true`, `[tools] update_plan = true`) without duplicating sections on repeated probe runs.

---

### Task 1: Preserve Plan Mode `<collaboration_mode>` Dynamic Tail in Proxy Handler

**Files:**
- Modify: `codex/proxy/handler.py:440-463, 733-755`
- Test: `tests/test_plan_mode_and_optimization.py`

**Interfaces:**
- Consumes: incoming `req_json["input"]` / `req_json["messages"]` containing `role: "developer"` items with `<collaboration_mode>` or `# Collaboration Mode: Plan`
- Produces: `detect_plan_mode_instruction(items)` helper in `codex/proxy/handler.py` returning compact dynamic tail only when Plan Mode is active

- [ ] **Step 1: Write the failing test**

Create `tests/test_plan_mode_and_optimization.py` with tests verifying:
1. When `developer` message indicates **Plan** mode (`# Collaboration Mode: Plan` or `<collaboration_mode>` with Plan mode text), `sanitize_upstream_request()` appends the active Plan Mode constraint to `req_json["instructions"]`.
2. When `developer` message indicates **Default** mode (or none), `req_json["instructions"]` does NOT append dynamic mode text (preserving KV cache invariance).

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_plan_mode_and_optimization.py -v`
Expected: FAIL because `handler.py` currently drops all `developer` messages when `active_instructions` is set and strips `<collaboration_mode>`.

- [ ] **Step 3: Implement Plan Mode detection and dynamic tail in `codex/proxy/handler.py`**

Add a focused helper `_extract_active_plan_mode_notice(raw_items)` that inspects `system`/`developer` content (both `str` and `list` of parts) for Plan mode (`# Collaboration Mode: Plan` or `<collaboration_mode>` mentioning Plan Mode) and appends a concise Plan Mode dynamic marker at the end of `sys_instructions` (after `active_instructions`) when active.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_plan_mode_and_optimization.py -v`
Expected: PASS

---

### Task 2: Enable Native `update_plan` & `request_user_input` in Config & Schema Catalog

**Files:**
- Modify: `codex/tools/schemas/codex_core_coding_tools_schema.json`
- Modify: `codex/config/codex_profile.toml`
- Modify: `codex/probe.py:80-147`
- Test: `tests/test_plan_mode_and_optimization.py`

**Interfaces:**
- Consumes: verified Codex CLI v0.172.0 `update_plan` and `request_user_input` parameter specs
- Produces: discoverable schemas in `codex_core_coding_tools_schema.json` + idempotent `[tools] update_plan = true` and `[features] default_mode_request_user_input = true` in `codex_profile.toml` and `probe.py`

- [ ] **Step 1: Write the failing tests**

Add tests in `tests/test_plan_mode_and_optimization.py` verifying:
1. `search_tools("update_plan")` and `search_tools("request_user_input")` find both tools with valid Draft-07 JSON schemas.
2. `is_internal_proxy_tool("update_plan")` is `False` and `is_internal_proxy_tool("request_user_input")` is `False` (client-executed natively by Codex CLI).
3. `process_tool_call_item` preserves `update_plan` and `request_user_input` as valid `function_call` items without attaching `collaboration` namespace.
4. `sync_config_with_live_model()` ensures `[features] default_mode_request_user_input = true` and `[tools] update_plan = true` idempotently without duplicating keys across multiple calls.

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_plan_mode_and_optimization.py -v`
Expected: FAIL because schemas and config sync flags are not yet added.

- [ ] **Step 3: Add schemas and TOML config sync**

1. Add `update_plan` (`explanation?: string`, `plan: Array<{ step, status: "pending"|"in_progress"|"completed" }>`) and `request_user_input` (`questions: Array<{ id, header, question, options: Array<{ label, description }> }>`) to `codex_core_coding_tools_schema.json`.
2. Update `codex_profile.toml` and `probe.py` `sync_config_with_live_model()` to ensure `default_mode_request_user_input = true` under `[features]` and `[tools]` `update_plan = true` idempotently.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_plan_mode_and_optimization.py -v`
Expected: PASS

---

### Task 3: Eliminate `search_tools` JSON Serialization Bloat

**Files:**
- Modify: `codex/tools/discovery.py:384-390`
- Test: `tests/test_plan_mode_and_optimization.py`

**Interfaces:**
- Consumes: `search_tools(query, page=page)` result dictionary
- Produces: compact, non-duplicated JSON string from `execute_tool("search_tools", ...)` without duplicate `"matches"` copy or redundant `exec_declaration` prose

- [ ] **Step 1: Write the failing test**

Add test in `tests/test_plan_mode_and_optimization.py` verifying:
1. `execute_tool("search_tools", {"query": "update_plan"})` returns valid JSON containing `"tools"`, `"query"`, `"page"`, `"total_matches"`, does NOT duplicate the tool list under `"matches"`, strips redundant `exec_declaration` bloat when `parameters` is present, and stays dramatically smaller than the uncompressed schema dump.
2. Direct `search_tools("exec_command")` Python call still contains `"matches"` and `"tools"` for backward compatibility.

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_plan_mode_and_optimization.py -v`
Expected: FAIL because `execute_tool("search_tools", ...)` currently dumps `search_res` verbatim with `indent=2` and duplicate `"matches"`.

- [ ] **Step 3: Implement compact single-copy serialization in `codex/tools/discovery.py`**

Update `execute_tool` for `name == "search_tools"` to project each matched tool without `exec_declaration` (since `parameters` + `description` already define the contract), emit `"tools"` once (no duplicate `"matches"`), and serialize with `separators=(",", ":")`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_plan_mode_and_optimization.py -v`
Expected: PASS

---

### Task 4: Refine `codex/config/instructions.md` Using Claude Code + Codex Principles

**Files:**
- Modify: `codex/config/instructions.md`
- Sync: `%APPDATA%\Assistant\instructions.md` (via `init_storage`)
- Test: `tests/test_plan_mode_and_optimization.py`

**Interfaces:**
- Consumes: Lead Orchestrator role, dynamic tool gateway (`search_tools`, `call_tool`), native Codex CLI tools (`update_plan`, `request_user_input`, `<proposed_plan>`)
- Produces: concise, imperative, non-hardcoded system instructions anchored on verifiable execution state

- [ ] **Step 1: Write test pinning instruction invariants**

Add test in `tests/test_plan_mode_and_optimization.py` verifying `load_authoritative_instructions()`:
1. Contains imperative routing for Plan Mode (`<proposed_plan>`, `request_user_input`), tracked multi-step execution (`update_plan`), and verification before completion.
2. Does NOT contain stale/broken directives (`active_agents > 0`, hardcoded `timeout_ms=`, or `collaboration__` prefixes that contradict runtime tool routing).

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_plan_mode_and_optimization.py -v`
Expected: FAIL against current `instructions.md`.

- [ ] **Step 3: Write refined `codex/config/instructions.md`**

Craft concise, imperative instructions grounded in Claude Code + OpenAI Codex CLI architecture:
- Functional Lead Orchestrator identity for Sai on Windows
- Dynamic Gateway Invariant (`search_tools` → immediate execution; never re-search known tools)
- Mode Routing: Direct Reply vs Plan Mode (read-only exploration, `request_user_input` for key ambiguities, `<proposed_plan>` for human approval; never call `update_plan` inside Plan Mode) vs Tracked Execution (`update_plan` externalized checklist before executing multi-step work; keep at most one `in_progress` step)
- Subagent delegation note kept clean and compatible with existing working runtime
- Zero-Bloat targeted inspection & Check-and-Proceed verification before completion.

- [ ] **Step 4: Run full verification suite and sync storage**

Run full pytest regression + `init_storage(sync_profile=True)` + `codex.probe`.
