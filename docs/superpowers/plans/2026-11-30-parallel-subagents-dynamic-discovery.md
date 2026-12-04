# Parallel Subagents with Dynamic Tool Discovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement true parallel, non-blocking subagent execution in CodexAssistant using the official Codex `collaboration__*` schema and dynamic `search_tools` gateway, routing subagents to Kaggle GPU Slot 1 (`id_slot: 1`) while the Lead Orchestrator remains responsive on Slot 0 (`id_slot: 0`).

**Architecture:** A thread-safe `SubagentManager` manages isolated background daemon threads for spawned subagents. Each subagent runs its own inference turn against Kaggle Slot 1, executing hands-on tools (`exec_command`, `web_search`, `apply_patch`, etc.) via dynamic schema discovery without blocking the main orchestration session. Results, intermediate updates, and interrupts are communicated asynchronously via the native `collaboration__*` tool interfaces.

**Tech Stack:** Python 3.12, `threading`, `concurrent.futures`, `json`, `pytest`, `requests` / standard library HTTP client.

**Spec:** [instructions.md](file:///c:/Users/teja9/OneDrive/Desktop/codexAssistant/codex/config/instructions.md) and [codex_core_coding_tools_schema.json](file:///c:/Users/teja9/OneDrive/Desktop/codexAssistant/codex/tools/schemas/codex_core_coding_tools_schema.json).

## Global Constraints

- **Zero Monolithic Context Bloat**: Subagents must start at Token 0 with only `search_tools` and `call_tool`. Tools are dynamically activated only when discovered.
- **Strict Slot Isolation**: Main Agent requests MUST use `id_slot: 0`; Subagent worker requests MUST use `id_slot: 1`. Neither context may pollute or evict the other's KV cache.
- **Non-Blocking Operation**: `collaboration__spawn_agent` MUST return immediately upon initialization (`< 50ms`). The Lead Agent must never freeze or deadlock while workers run.
- **Official Wire Schema Compliance**: Tool definitions and input/output parameters must strictly match `codex_core_coding_tools_schema.json` for all `collaboration__*` actions.
- **Test-Driven Development (TDD)**: Every component must be verified with automated unit tests before integrating into runtime.

## Review Focus

1. **Subagent Background Timeout**: A subagent whose model call or tool hangs must not leak daemon threads or lock `wait_agent` indefinitely.
2. **Concurrent Request Handling**: The local proxy must safely handle simultaneous inbound requests from both the Main Agent and background worker threads without race conditions.
3. **Interrupt Handling**: When `collaboration__interrupt_agent` is called, the target worker thread must cleanly terminate at the next tool or message boundary.
4. **Dynamic Tool Resolution in Worker Loop**: Subagents must successfully resolve and execute discovered tools through `execute_tool()` without needing hardcoded tool lists.
5. **Partial Turn Steal / Follow-up**: Sending a `collaboration__followup_task` to an idle worker must wake it up and trigger a new inference turn cleanly.

---

### Task 1: Worker Subagent Instructions & Thread-Safe State Store

**Files:**
- Create: `codex/config/worker_instructions.py`
- Create: `codex/tools/subagent_state.py`
- Test: `tests/test_subagent_state.py`

**Interfaces:**
- Consumes: Nothing
- Produces: `get_worker_system_instructions() -> str`, `SubagentContext`, `SubagentStateStore`

- [ ] **Step 1: Write failing test for `SubagentStateStore` and `get_worker_system_instructions`**

```python
# tests/test_subagent_state.py
import pytest
from codex.tools.subagent_state import SubagentStateStore, SubagentStatus
from codex.config.worker_instructions import get_worker_system_instructions

def test_worker_instructions_contains_search_tools_mandate():
    instructions = get_worker_system_instructions()
    assert "search_tools" in instructions
    assert "Worker Subagent" in instructions
    assert "id_slot" not in instructions  # Internal transport details shouldn't leak to prompt

def test_subagent_state_lifecycle():
    store = SubagentStateStore()
    ctx = store.create_agent(task_name="crawler", message="Inspect docs")
    assert ctx.agent_id == "/root/crawler"
    assert ctx.status == SubagentStatus.READY
    assert store.get_agent("/root/crawler") is not None
    
    store.update_status("/root/crawler", SubagentStatus.IN_PROGRESS)
    assert store.get_agent("/root/crawler").status == SubagentStatus.IN_PROGRESS
    
    store.set_result("/root/crawler", "Found 3 endpoints")
    assert store.get_agent("/root/crawler").status == SubagentStatus.COMPLETED
    assert store.get_agent("/root/crawler").result == "Found 3 endpoints"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_subagent_state.py -v`
Expected: FAIL (modules not found)

- [ ] **Step 3: Implement `codex/config/worker_instructions.py` and `codex/tools/subagent_state.py`**

Implement `get_worker_system_instructions()` providing focused instructions emphasizing autonomous execution, `search_tools` gateway, and structured return format.
Implement `SubagentStateStore` with thread-safe locking (`threading.Lock`), status enums (`READY`, `IN_PROGRESS`, `COMPLETED`, `INTERRUPTED`, `FAILED`), and completion events (`threading.Event`).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_subagent_state.py -v`
Expected: PASS

- [ ] **Step 5: Commit changes**

```bash
git add codex/config/worker_instructions.py codex/tools/subagent_state.py tests/test_subagent_state.py
git commit -m "feat(subagents): add worker system instructions and thread-safe state store"
```

---

### Task 2: Subagent Execution Loop (Kaggle Slot 1 & Dynamic Tool Resolution)

**Files:**
- Create: `codex/tools/subagent_runner.py`
- Modify: `codex/tools/discovery.py`
- Test: `tests/test_subagent_runner.py`

**Interfaces:**
- Consumes: `SubagentStateStore`, `execute_tool()` from `codex.tools.discovery`, upstream proxy endpoint.
- Produces: `run_subagent_turn(agent_id: str, store: SubagentStateStore, upstream_url: str) -> None`

- [ ] **Step 1: Write failing test with mock upstream and mock tool calls**

```python
# tests/test_subagent_runner.py
from unittest.mock import MagicMock, patch
import pytest
from codex.tools.subagent_state import SubagentStateStore, SubagentStatus
from codex.tools.subagent_runner import execute_subagent_loop

def test_subagent_runner_executes_dynamic_tool_and_completes():
    store = SubagentStateStore()
    ctx = store.create_agent(task_name="audit", message="Check test output")
    
    # Mock model calling search_tools, then exec_command, then finishing
    mock_responses = [
        {"tool_calls": [{"name": "search_tools", "arguments": {"query": "exec_command"}}]},
        {"tool_calls": [{"name": "exec_command", "arguments": {"cmd": "pytest"}}]},
        {"content": "Tests are passing with 100% coverage."}
    ]
    
    with patch("codex.tools.subagent_runner._call_upstream_slot1") as mock_call:
        mock_call.side_effect = mock_responses
        execute_subagent_loop(ctx.agent_id, store, upstream_url="http://127.0.0.1:8000")
        
    assert ctx.status == SubagentStatus.COMPLETED
    assert "Tests are passing" in ctx.result
    # Verify requests to upstream were stamped with id_slot: 1
    for call_arg in mock_call.call_args_list:
        assert call_arg.kwargs.get("id_slot") == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_subagent_runner.py -v`
Expected: FAIL (`execute_subagent_loop` not defined)

- [ ] **Step 3: Implement `execute_subagent_loop` in `codex/tools/subagent_runner.py`**

- Formats initial message array with `get_worker_system_instructions()`.
- Exposes `search_tools` and `call_tool` at Token 0.
- Resolves discovered tool schemas into `tools` parameter on subsequent turns.
- Directs inference requests to upstream with `id_slot: 1`.
- Intercepts tool calls and executes them directly via `execute_tool(name, args)` from `codex.tools.discovery`.
- Updates `SubagentStateStore` with step progress, final result, and signals the agent's completion event.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_subagent_runner.py -v`
Expected: PASS

- [ ] **Step 5: Commit changes**

```bash
git add codex/tools/subagent_runner.py tests/test_subagent_runner.py
git commit -m "feat(subagents): implement dynamic subagent runner loop targeting slot 1"
```

---

### Task 3: Wire Native `collaboration__*` Handlers in `discovery.py`

**Files:**
- Modify: `codex/tools/discovery.py:217-298`
- Test: `tests/test_collaboration_tools.py`

**Interfaces:**
- Consumes: `SubagentStateStore`, `execute_subagent_loop`, `GLOBAL_SUBAGENT_STORE`
- Produces: Live implementations for `collaboration__spawn_agent`, `collaboration__wait_agent`, `collaboration__list_agents`, `collaboration__followup_task`, `collaboration__interrupt_agent`.

- [ ] **Step 1: Write failing tests for native collaboration wire actions**

```python
# tests/test_collaboration_tools.py
import json
import pytest
from codex.tools.discovery import execute_collaboration_tool

def test_spawn_agent_is_non_blocking_and_returns_created():
    resp_raw = execute_collaboration_tool("spawn_agent", {
        "task_name": "background_research",
        "message": "Scrape documentation"
    })
    resp = json.loads(resp_raw)
    assert resp["status"] == "created"
    assert resp["agent_id"] == "/root/background_research"

def test_list_agents_shows_active_agents():
    resp_raw = execute_collaboration_tool("list_agents", {})
    resp = json.loads(resp_raw)
    assert "agents" in resp
    assert any(a["id"] == "/root/background_research" for a in resp["agents"])

def test_wait_agent_timeout_behavior():
    resp_raw = execute_collaboration_tool("wait_agent", {"timeout_ms": 100})
    resp = json.loads(resp_raw)
    assert resp["status"] in ("completed", "timeout")
```

- [ ] **Step 2: Run test to verify it fails or asserts mock-only behavior**

Run: `pytest tests/test_collaboration_tools.py -v`

- [ ] **Step 3: Update `execute_collaboration_tool` in `codex/tools/discovery.py`**

- Connect `spawn_agent` to start a background daemon thread (`threading.Thread(target=execute_subagent_loop, daemon=True)`).
- Ensure `spawn_agent` returns `< 10ms` with exact JSON schema required by Codex CLI.
- Connect `wait_agent` to wait on `store.wait_any(timeout_ms)` so it yields promptly when any subagent finishes or when timeout expires.
- Connect `list_agents` to return real live states from `SubagentStateStore`.
- Connect `followup_task` and `interrupt_agent` to signal running threads cleanly.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_collaboration_tools.py -v`
Expected: PASS

- [ ] **Step 5: Commit changes**

```bash
git add codex/tools/discovery.py tests/test_collaboration_tools.py
git commit -m "feat(collaboration): connect native collaboration tools to live background runner"
```

---

### Task 4: Proxy Concurrency & Dual-Slot Verification End-to-End

**Files:**
- Modify: `codex/proxy/handler.py`
- Test: `tests/test_proxy_dual_slot_concurrency.py`

**Interfaces:**
- Consumes: Upstream proxy request pipeline
- Produces: Safe concurrent processing of Slot 0 (Main) and Slot 1 (Subagent) requests.

- [ ] **Step 1: Write integration test for simultaneous Slot 0 and Slot 1 requests**

```python
# tests/test_proxy_dual_slot_concurrency.py
import concurrent.futures
import pytest
from codex.proxy.handler import determine_request_slot

def test_slot_determination_discriminates_main_vs_subagent():
    main_req = {"messages": [{"role": "user", "content": "How do I implement binary search?"}]}
    subagent_req = {"messages": [{"role": "user", "content": "Task for /root/worker: Run test"}]}
    
    assert determine_request_slot(main_req) == 0
    assert determine_request_slot(subagent_req) == 1
```

- [ ] **Step 2: Run test to verify it passes or fails**

Run: `pytest tests/test_proxy_dual_slot_concurrency.py -v`

- [ ] **Step 3: Ensure thread safety and verify complete test suite**

Run: `pytest tests/ -v`
Expected: All tests PASS.

- [ ] **Step 4: Commit changes**

```bash
git add codex/proxy/handler.py tests/test_proxy_dual_slot_concurrency.py
git commit -m "feat(proxy): verify concurrent dual-slot request dispatching"
```
