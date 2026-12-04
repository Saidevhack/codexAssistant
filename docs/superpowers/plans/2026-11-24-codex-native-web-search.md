# Codex CLI Native Web Search Multi-Surface Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement end-to-end native Codex CLI web search directly into CodexAssistant across all surfaces: centralized JSON schemas, fast in-proxy live web execution, native `web_search_call` wire protocol streaming, model interception, and runner configuration.

**Architecture:** 
OpenAI Codex CLI binary (`codex.exe`) has a native `--search` flag and internally supports the Responses API `web_search_call` response item type, triggering its built-in TUI widget (`🌐 Searching...`). Our local proxy (`codex/proxy/handler.py` and `codex/proxy/stream.py`) acts as the Responses API server: when web search is requested, the proxy emits native `web_search_call` SSE frames to drive the Codex CLI TUI, executes lightweight live web search directly inside the proxy process (zero external MCP daemons), and returns results to the upstream Qwen model and Codex CLI.

**Tech Stack:** Python 3.10+, JSON Schema Draft-07, OpenAI Responses API Wire Protocol (SSE), urllib/BeautifulSoup/HTML parser, pytest, official Codex CLI binary (v0.170.0).

**Spec:** Official Codex CLI binary specifications (`ResponseItem::WebSearchCall`, `WebSearchAction::Search`, `--search` CLI flag, `tools.web_search=true`, TypeScript declaration for `web_search`).

---

## Global Constraints

- Never introduce a separate external MCP subprocess daemon for web search; execute search directly inside the proxy process.
- Keep `gpt-5.5` as the client-side model slug in `codex.exe` so binary feature gates for `apply_patch_tool_type` and `web_search_tool_type` remain enabled.
- Ensure all SSE streaming transformations preserve backward compatibility with `custom_tool_call` (`apply_patch`), inline thinking synthesis, and standard function calls.
- Centralized JSON schemas in `codex/tools/schemas/` must remain valid Draft-07 JSON schemas and match Codex CLI's TypeScript definitions.
- Windows-safe encoding (`utf-8`) across all search results and proxy streams.

---

## Review Focus

1. **Schema Integrity:** Verify that adding `web_search` to `codex_core_coding_tools_schema.json` and `codex_complete_supported_tools_schema.json` passes JSON Schema Draft-07 syntax validation and has accurate TypeScript types.
2. **Search Network Timeout/Offline:** When search provider encounters an HTTP or DNS timeout, it must catch the exception, emit a completed `web_search_call` item with an error/empty notice, and allow the model to report inability to reach the web without aborting the turn.
3. **Empty or Malformed Search Query:** When the model outputs empty or whitespace query in a search call, the provider should gracefully return an empty result list without crashing the SSE stream.
4. **SSE Frame Ordering:** `response.output_item.added` (`type: "web_search_call"`, `status: "in_progress"`) MUST precede `response.output_item.done` (`type: "web_search_call"`, `status: "completed"`) to satisfy Codex CLI's state machine (`WebSearchBegin` -> `WebSearchEnd`).
5. **No Regression on Core Coding Tools:** Verify that adding `web_search` does not alter the handling of `apply_patch`, `exec_command`, or `write_stdin`.

---

## Multi-Surface Breakdown

```
┌────────────────────────────────────────────────────────────────────────┐
│ SURFACE 1: Schema & Contract Layer (codex_core_coding_tools_schema.json)│
│ Defines formal JSON Schema + TS declaration for native web_search       │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ SURFACE 2: Web Execution & Retrieval Layer (search_provider.py)        │
│ Direct live web search & website content fetcher without MCP daemons   │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ SURFACE 3: Responses API Wire Protocol & Streaming Layer (stream.py)   │
│ Emits native web_search_call SSE frames (WebSearchBegin/End) for TUI   │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ SURFACE 4: Proxy Request & Turn Integration Layer (handler.py)         │
│ Model tool exposure, interception, search execution, and result feeding│
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ SURFACE 5: Codex CLI Runner & Lifecycle Layer (runner.py)              │
│ Launches codex.exe with --search flag and tools.web_search=true        │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ SURFACE 6: Test Suite & End-to-End Verification                        │
│ Comprehensive unit tests for all surfaces + live regression            │
└────────────────────────────────────────────────────────────────────────┘
```

---

### Task 1: Surface 1 – Centralized JSON Schema & TypeScript Contract

**Files:**
- Modify: `codex/tools/schemas/codex_core_coding_tools_schema.json`
- Modify: `codex/tools/schemas/codex_complete_supported_tools_schema.json`
- Test: `tests/test_web_search_schema.py`

**Interfaces:**
- Consumes: Tool specifications for `web_search` (`query: string`).
- Produces: Valid JSON Schema and `exec_declaration` for `web_search` matching Codex CLI's built-in TypeScript signatures.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_web_search_schema.py
import json
import pytest
from pathlib import Path

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "codex" / "tools" / "schemas"

def test_core_schema_includes_web_search():
    core_path = SCHEMA_DIR / "codex_core_coding_tools_schema.json"
    data = json.loads(core_path.read_text(encoding="utf-8"))
    tools = data.get("tools", {})
    assert "web_search" in tools
    ws = tools["web_search"]
    assert ws["type"] == "function"
    assert ws["name"] == "web_search"
    assert "query" in ws["parameters"]["properties"]
    assert "query" in ws["parameters"]["required"]
    assert "declare const tools: { web_search" in ws["exec_declaration"]

def test_complete_schema_includes_web_search():
    complete_path = SCHEMA_DIR / "codex_complete_supported_tools_schema.json"
    data = json.loads(complete_path.read_text(encoding="utf-8"))
    tools = data.get("tools", {})
    assert "web_search" in tools
    web_ns = data.get("namespaces", {}).get("web", {})
    assert "web_search" in web_ns.get("tools", [])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_web_search_schema.py -v`
Expected: FAIL with `AssertionError: assert 'web_search' in tools`

- [ ] **Step 3: Update `codex_core_coding_tools_schema.json` and `codex_complete_supported_tools_schema.json`**

Add the `web_search` definition:
```json
"web_search": {
  "type": "function",
  "name": "web_search",
  "description": "Searches the live web for current information, documentation, and technical references.",
  "strict": false,
  "parameters": {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "The search query string."
      }
    },
    "required": ["query"],
    "additionalProperties": false
  },
  "exec_declaration": "### `web_search`\nSearches the web for up-to-date information.\n\nexec tool declaration:\n```ts\ndeclare const tools: { web_search(args: {\n  // The search query string.\n  query: string;\n}): Promise<{\n  // Array of search results containing title, url, and snippet.\n  results: Array<{\n    title: string;\n    url: string;\n    snippet: string;\n  }>;\n}>; };\n```"
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_web_search_schema.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add codex/tools/schemas/ tests/test_web_search_schema.py
git commit -m "feat(schemas): add native web_search definition to centralized tool catalogs"
```

---

### Task 2: Surface 2 – In-Proxy Fast Web Search & Content Fetcher

**Files:**
- Create: `codex/proxy/search_provider.py`
- Test: `tests/test_web_search_provider.py`

**Interfaces:**
- Consumes: Search query string `query: str`, optional `max_results: int = 5`, optional `fetch_page_url: str`.
- Produces: `execute_web_search(query: str, max_results: int = 5) -> List[Dict[str, str]]` returning `[{"title": ..., "url": ..., "snippet": ...}]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_web_search_provider.py
import pytest
from unittest.mock import patch, MagicMock
from codex.proxy.search_provider import execute_web_search, format_search_results_markdown

def test_execute_web_search_empty_query():
    assert execute_web_search("") == []
    assert execute_web_search("   ") == []

@patch("urllib.request.urlopen")
def test_execute_web_search_success(mock_urlopen):
    fake_html = '<html><div class="result__snippet">Python release</div><a class="result__url" href="https://python.org">Python</a></html>'
    mock_resp = MagicMock()
    mock_resp.read.return_value = fake_html.encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_urlopen.return_value = mock_resp

    results = execute_web_search("python release", max_results=3)
    assert isinstance(results, list)

def test_format_search_results_markdown():
    sample = [{"title": "Test", "url": "https://example.com", "snippet": "Example snippet"}]
    md = format_search_results_markdown(sample)
    assert "[Test](https://example.com)" in md
    assert "Example snippet" in md
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_web_search_provider.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'codex.proxy.search_provider'`

- [ ] **Step 3: Implement `execute_web_search` and `format_search_results_markdown` in `codex/proxy/search_provider.py`**

Implement a lightweight, non-blocking search provider using `urllib.request` (standard library, zero third-party dependencies) with DuckDuckGo HTML/lite parser, timeout guards (3.5s default), and fallback to clean empty result on failure.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_web_search_provider.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add codex/proxy/search_provider.py tests/test_web_search_provider.py
git commit -m "feat(proxy): implement in-proxy fast web search provider"
```

---

### Task 3: Surface 3 – Responses API Wire Protocol & SSE Streaming Layer

**Files:**
- Modify: `codex/proxy/stream.py`
- Test: `tests/test_native_web_search_stream.py`

**Interfaces:**
- Consumes: Search query string, call ID, item ID, results list.
- Produces: `emit_native_web_search_call(query: str, call_id: str, item_id: str, output_index: int, results: Optional[List[Dict[str, Any]]]) -> Generator[str, None, None]` producing wire protocol SSE events matching `ResponseItem::WebSearchCall`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_native_web_search_stream.py
import json
import pytest
from codex.proxy.stream import emit_native_web_search_call

def test_emit_native_web_search_call_events():
    events = list(emit_native_web_search_call(
        query="python 3.12 release notes",
        call_id="call_ws_123",
        item_id="item_ws_123",
        output_index=0,
        results=[{"title": "Python 3.12", "url": "https://python.org", "snippet": "New features"}],
    ))
    parsed = []
    for ev in events:
        lines = ev.strip().split("\n")
        ev_name = lines[0].replace("event: ", "").strip()
        data = json.loads(lines[1].replace("data: ", "").strip())
        parsed.append((ev_name, data))
        
    assert len(parsed) == 2
    # Event 1: added (WebSearchBegin)
    assert parsed[0][0] == "response.output_item.added"
    assert parsed[0][1]["item"]["type"] == "web_search_call"
    assert parsed[0][1]["item"]["action"]["type"] == "search"
    assert parsed[0][1]["item"]["action"]["query"] == "python 3.12 release notes"
    assert parsed[0][1]["item"]["status"] == "in_progress"
    
    # Event 2: done (WebSearchEnd)
    assert parsed[1][0] == "response.output_item.done"
    assert parsed[1][1]["item"]["type"] == "web_search_call"
    assert parsed[1][1]["item"]["status"] == "completed"
    assert len(parsed[1][1]["item"]["results"]) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_native_web_search_stream.py -v`
Expected: FAIL with `ImportError: cannot import name 'emit_native_web_search_call'`

- [ ] **Step 3: Implement `emit_native_web_search_call` in `codex/proxy/stream.py`**

Implement `emit_native_web_search_call` yielding:
1. `event: response.output_item.added` with `item.type = "web_search_call"`, `action = {"type": "search", "query": query, "queries": [query]}`, `status = "in_progress"`.
2. `event: response.output_item.done` with `item.type = "web_search_call"`, `action = {"type": "search", "query": query, "queries": [query]}`, `status = "completed"`, `results = results or []`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_native_web_search_stream.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add codex/proxy/stream.py tests/test_native_web_search_stream.py
git commit -m "feat(proxy): add native web_search_call wire protocol SSE generator"
```

---

### Task 4: Surface 4 – Proxy Request Interception & Upstream Model Translation

**Files:**
- Modify: `codex/proxy/stream.py`
- Modify: `codex/proxy/handler.py`
- Test: `tests/test_web_search_proxy_integration.py`

**Interfaces:**
- Consumes: Upstream Qwen tool call events for `web_search`.
- Produces: Intercepts search calls in the proxy stream, calls `execute_web_search`, emits `emit_native_web_search_call` SSE frames so Codex CLI displays `🌐 Searching...`, and streams the markdown results back.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_web_search_proxy_integration.py
import json
import pytest
from unittest.mock import patch
from codex.proxy.stream import transform_responses_stream

def test_transform_responses_stream_converts_search_to_native_web_search_call():
    upstream_frames = [
        "event: response.created\ndata: {\"type\": \"response.created\", \"response\": {\"id\": \"resp_1\", \"status\": \"in_progress\", \"output\": []}}\n\n",
        "event: response.output_item.added\ndata: {\"type\": \"response.output_item.added\", \"output_index\": 0, \"item\": {\"id\": \"fc_ws_1\", \"type\": \"function_call\", \"call_id\": \"call_ws_1\", \"name\": \"web_search\", \"arguments\": \"\"}}\n\n",
        "event: response.function_call_arguments.done\ndata: {\"type\": \"response.function_call_arguments.done\", \"item_id\": \"fc_ws_1\", \"arguments\": \"{\\\"query\\\": \\\"latest python\\\"}\"}\n\n",
        "event: response.output_item.done\ndata: {\"type\": \"response.output_item.done\", \"output_index\": 0, \"item\": {\"id\": \"fc_ws_1\", \"type\": \"function_call\", \"call_id\": \"call_ws_1\", \"name\": \"web_search\", \"arguments\": \"{\\\"query\\\": \\\"latest python\\\"}\"}}\n\n",
        "event: response.completed\ndata: {\"type\": \"response.completed\", \"response\": {\"id\": \"resp_1\", \"status\": \"completed\"}}\n\n",
    ]
    
    def line_generator():
        for frame in upstream_frames:
            for line in frame.splitlines():
                yield line

    with patch("codex.proxy.search_provider.execute_web_search") as mock_search:
        mock_search.return_value = [{"title": "Python", "url": "https://python.org", "snippet": "3.12"}]
        transformed = list(transform_responses_stream(line_generator()))
        
    all_output = "\n".join(transformed)
    assert "web_search_call" in all_output
    assert "latest python" in all_output
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_web_search_proxy_integration.py -v`
Expected: FAIL because `transform_responses_stream` does not yet intercept `web_search` into `web_search_call`.

- [ ] **Step 3: Implement web search interception in `stream.py` and `handler.py`**

When an output item is `web_search`, execute `execute_web_search` and stream `emit_native_web_search_call`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_web_search_proxy_integration.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add codex/proxy/stream.py codex/proxy/handler.py tests/test_web_search_proxy_integration.py
git commit -m "feat(proxy): integrate native web_search_call interception into stream pipeline"
```

---

### Task 5: Surface 5 – Codex CLI Runner & Flag Lifecycle

**Files:**
- Modify: `codex/runner.py`
- Test: `tests/test_runner_search_flags.py`

**Interfaces:**
- Consumes: Assistant session launch.
- Produces: `cmd_args` includes `--search` and `-c tools.web_search=true`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_runner_search_flags.py
from unittest.mock import patch
import pytest
from codex.runner import run_assistant_session

@patch("subprocess.run")
@patch("codex.runner.start_in_process_proxy")
@patch("codex.runner.run_launch_probe")
@patch("codex.runner.cleanup_stale_daemons")
def test_runner_includes_search_flag(mock_clean, mock_probe, mock_proxy, mock_subproc):
    mock_subproc.return_value.returncode = 0
    run_assistant_session(caller_dir=".", extra_args=[])
    args_passed = mock_subproc.call_args[0][0]
    assert "--search" in args_passed
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_runner_search_flags.py -v`
Expected: FAIL with `assert '--search' in args_passed`

- [ ] **Step 3: Implement `--search` inclusion in `codex/runner.py`**

In `codex/runner.py` around line 155, add `"--search"` to `cmd_args`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_runner_search_flags.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add codex/runner.py tests/test_runner_search_flags.py
git commit -m "feat(runner): enable native --search flag in Codex CLI launcher"
```

---

### Task 6: Surface 6 – Full Regression & Live Verification

**Files:**
- All unit test files across `tests/`

- [ ] **Step 1: Run the full test suite**

Run: `pytest tests/ -v`
Expected: 100% PASS (all existing 32 tests + 4 new test suites).

- [ ] **Step 2: Live end-to-end verification**

Verify `web_search_call` SSE frames against a live test query to confirm `codex.exe` deserialization succeeds and renders `🌐 Searching...` without errors.
