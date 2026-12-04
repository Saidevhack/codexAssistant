# Pure Dynamic Dual-Slot Native Chrome Architecture Plan (Zero Hardcoding)

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Provide authentic, unconstrained, end-to-end native Chrome control support in CodexAssistant matching the genuine Codex architecture with **zero hardcoded tool wrappers**. Uses the Dual-Slot Architecture (Slot 1 Main Agent / Slot 2 Sub-Agent) where Slot 2 uses targeted pattern/grep and sliced reading to explore skills and offloads heavy DOM/accessibility trees, while executing the full spectrum of Chrome capabilities through dynamic runtime execution via `node_repl.exe` and `com.openai.codexextension`.

---

### 1. Pure Dynamic Architectural Principles

1. **Zero Hardcoded Action Tools**:
   - We do NOT create artificial, restricted wrappers (e.g. `chrome_click`, `chrome_open`, etc.) that constrain what the agent can do.
   - We implement a dedicated **Chrome MCP Server (`codex/mcp/servers/chrome.py`)** running as part of the modular MCP registry.
   - It provides `chrome_exec(code)`: An unconstrained execution environment connected to the native `node_repl.exe` and `browser-client.mjs` bridge, giving the agent direct access to 100% of the entire Playwright, Locator, Frame, Tab, User, History, Accessibility (`tab.ax`), CUA, and Content Exporters without arbitrary limitations.
2. **Dynamic MCP Tool Introspection**:
   - `ToolRegistry.load_mcp_server_tools()` dynamically inspects `codex/mcp/servers/chrome.py` and registers its schemas automatically.
   - No hardcoded schemas in `discovery.py`, `proxy/handler.py`, or `proxy/stream.py`.
3. **Sub-Agent Targeted Skill Research (Slot 2)**:
   - When researching `control-chrome`, Slot 2 never performs unguided full-file dumps.
   - Uses **targeted pattern/grep filtering** and **bounded line slicing** (`line_range="1-250"`) across `SKILL.md` and companion docs (`tab-claiming-chrome.md`, `chrome-troubleshooting.md`, `chrome-file-upload-troubleshooting.md`).
   - Slot 2 extracts the exact API pattern needed and provides the ready-to-run execution recipe for `chrome_exec` to Slot 1.
4. **Sub-Agent Heavy DOM & Accessibility Offloading (`subagent_chrome_page_analyze`)**:
   - Massive DOMs, SVG clutter, and accessibility trees (`browser-accessibility.wasm.br`) are sent directly to **Kaggle GPU Slot 2**.
   - Slot 2 strips noise, isolates table contents or target selectors, and passes concise, high-signal results to **Slot 1**, keeping Slot 1's KV cache pristine.

---

## Global Constraints

- **Zero Artificial Limitations**: The model has full, unconstrained access to the entire native Codex Chrome runtime API via dynamic execution.
- **KV Cache & Context Purity**: Heavy DOM trees and multi-thousand-line skill docs stay on Slot 2.
- **TDD (Test-Driven Development)**: Every capability is verified with automated tests prior to implementation code.

---

## Tasks

### Task 1: Native Node REPL / Chrome Bridge Engine (`codex/mcp/chrome_bridge.py`)

**Files:**
- Create: `codex/mcp/chrome_bridge.py`
- Create: `tests/test_chrome_bridge.py`

**Steps:**
- [x] Write failing test in `tests/test_chrome_bridge.py` verifying:
  - Dynamic discovery of `node_repl.exe` from AppData runtimes.
  - Persistent stdio JSON-RPC connection to `node_repl.exe` with CUA environment variables (`BROWSER_USE_AVAILABLE_BACKENDS="chrome,iab,mcpapps"`, `NODE_REPL_TRUSTED_SERVICES`).
  - Execution of JavaScript snippets with top-level await and `browser-client.mjs` runtime setup.
- [x] Implement `ChromeBridge` in `codex/mcp/chrome_bridge.py`:
  - Persistent singleton managing the stdio process.
  - Method `execute_js(code: str, timeout_ms: int = 30000) -> str`.
  - Automatic injection of `setupBrowserRuntime()` helper if not already initialized.
- [x] Run pytest to verify bridge passes (GREEN).

---

### Task 2: Pure Dynamic Chrome MCP Server (`codex/mcp/servers/chrome.py`)

**Files:**
- Create: `codex/mcp/servers/chrome.py`
- Modify: `codex/mcp/registry.py`
- Create: `tests/test_chrome_mcp_server.py`

**Steps:**
- [x] Write failing test in `tests/test_chrome_mcp_server.py` testing tool registration and execution through FastMCP.
- [x] Implement `codex/mcp/servers/chrome.py`:
  - `chrome_exec(code: str, timeout_ms: int = 30000)`: Executes any valid JavaScript against the native browser runtime (`agent`, `chrome`, `tab`, `tab.playwright`, `tab.ax`, etc.).
  - `chrome_get_active_tab()`: Convenience tool returning current URL, title, and open tab list.
- [x] Register `chrome` in `codex/mcp/registry.py:AVAILABLE_SERVERS`.
- [x] Run pytest to verify MCP server passes (GREEN).

---

### Task 3: Sub-Agent Sliced & Pattern-Grep Skill Explorer

**Files:**
- Modify: `codex/mcp/servers/subagent.py`
- Create: `tests/test_subagent_optimized_skill_research.py`

**Steps:**
- [x] Write failing test in `tests/test_subagent_optimized_skill_research.py` verifying:
  - Pattern/grep filtering extracts only relevant sections from `control-chrome` docs (e.g. searching for "tab claiming" returns only `tab-claiming-chrome.md` and related sections).
  - Sliced line-range reads prevent context saturation.
- [x] Refactor `extract_skill_or_plugin_context` and `subagent_consult_skill` in `codex/mcp/servers/subagent.py`:
  - Support `grep_pattern` and `focus_topic` arguments to extract only matching sections.
  - Read individual companion markdown files (`tab-claiming-chrome.md`, `chrome-troubleshooting.md`) instead of concatenating entire directories.
- [x] Run pytest to verify optimized reading passes (GREEN).

---

### Task 4: Sub-Agent Heavy DOM & Accessibility Analyzer on Slot 2

**Files:**
- Modify: `codex/mcp/servers/subagent.py`
- Create: `tests/test_subagent_chrome_page_analyze.py`

**Steps:**
- [ ] Write failing test in `tests/test_subagent_chrome_page_analyze.py` simulating a 60KB dirty DOM and verifying Slot 2 returns only clean markdown tables and actionable interactive selectors.
- [ ] Implement `subagent_chrome_page_analyze(goal, tab_id_or_url, selector_focus)` in `codex/mcp/servers/subagent.py`:
  - Fetches page DOM / accessibility snapshot via `ChromeBridge`.
  - Dispatches snapshot to remote Kaggle GPU Slot 2 with structured prompt.
  - Filters out scripts, styles, SVG noise, and returns concise findings + selectors to Slot 1.
- [ ] Run pytest to verify test passes (GREEN).

---

### Task 5: Dynamic Tool Discovery Introspection & Gateway Verification

**Files:**
- Modify: `codex/tools/discovery.py`
- Create: `tests/test_chrome_gateway_dynamic.py`

**Steps:**
- [ ] Write failing test in `tests/test_chrome_gateway_dynamic.py` verifying that:
  - `ToolRegistry.load_mcp_server_tools()` automatically discovers `chrome_exec` and `chrome_get_active_tab` without any hardcoded names.
  - `search_tools("chrome")` dynamically returns `chrome_exec` and subagent capabilities.
  - Execution via `call_tool(tool_name="chrome_exec", arguments={...})` runs cleanly.
- [ ] Run pytest to verify dynamic discovery and execution (GREEN).

---

### Task 6: Instructions Alignment & Full Regression Testing

**Files:**
- Modify: `codex/config/instructions.md`
- Run: `pytest tests/test_chrome_*.py tests/test_subagent_*.py`

**Steps:**
- [ ] Update `codex/config/instructions.md` to document the pure dynamic Chrome workflow:
  1. Discovery: `search_tools("chrome")`.
  2. Investigation: `subagent_consult_skill` with targeted grep to get the exact JS snippet recipe.
  3. Action: execute dynamic snippets via `chrome_exec` without artificial tool boundaries, offloading heavy DOM reading to `subagent_chrome_page_analyze`.
- [ ] Run full test suite with `.venv\Scripts\python.exe -m pytest tests/test_chrome_*.py tests/test_subagent_*.py` to verify 100% pass rate.
