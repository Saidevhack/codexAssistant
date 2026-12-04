# Codex CLI Native Multi-Engine Web Search Centralized Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a production-grade, zero-regex, multi-engine web search provider for CodexAssistant using the research agent's architectural recommendations (`ddgs` 9.16.1 in-process multi-engine with standalone dormant SearXNG fallback code kept unlinked), integrated across centralized JSON schemas, Responses API wire protocol, and Codex CLI runner.

**Architecture:** 
1. **Active In-Process Multi-Engine Search (`ddgs`):** Eliminates brittle application-level HTML/regex scraping by using the pre-installed `ddgs` (v9.16.1) library. Supports switching between DuckDuckGo, Brave, Startpage/Google, and Bing backends directly in Python.
2. **Dormant Fallback Code:** Include the SearXNG client implementation as a standalone helper in the codebase for future self-hosted setups, but **do not connect it to the active search router** (zero external daemon dependencies).
3. **Responses API Wire Protocol (`codex.exe`):** Emits native `ResponseItem::WebSearchCall` SSE frames (`response.output_item.added` -> `response.output_item.done`) to render Codex CLI's official terminal search widget (`🌐 Searching: "<query>"`).
4. **Centralized Schemas:** Declares `web_search` with multi-engine selection in `codex_core_coding_tools_schema.json` and `codex_complete_supported_tools_schema.json`.

**Tech Stack:** Python 3.10+, `ddgs` 9.16.1, `httpx` 0.28.1, JSON Schema Draft-07, OpenAI Responses API SSE streaming, official Codex CLI binary (v0.170.0).

---

## Global Constraints

- **Zero Regex Scraping:** HTML parsing via regex is strictly forbidden; all searches must use structured internal endpoints via `ddgs`.
- **Zero External Daemon Dependencies on Active Route:** The active search router MUST run 100% in-process. The SearXNG fallback code must exist in the file but **must not be connected** to the active dispatch loop.
- **Client Model Slug:** Always keep `model = "gpt-5.5"` for `codex.exe` so binary feature gates for `apply_patch` and `web_search` remain active, with proxy translating upstream to `qwen36-35b`.
- **Latency Deadline:** Target sub-1.5 second execution with non-blocking threads to prevent blocking the async proxy loop.

---

## Review Focus

1. **ddgs Backend Availability:** Ensure that requests for `"google"`, `"bing"`, `"duckduckgo"`, `"brave"`, or `"auto"` map to working, active backends (e.g. mapping `"google"` to `"startpage,duckduckgo"`, `"bing"` to `"duckduckgo,brave"`, etc.) so queries never fail due to disabled upstream endpoints.
2. **Deduplication & Sanitization:** URLs must be validated (`http`/`https` scheme), cleaned of redirect wrappers, and deduplicated before returning.
3. **No Event Loop Blocking:** Since `ddgs` performs synchronous network calls, wrap calls with `asyncio.to_thread` or `concurrent.futures.ThreadPoolExecutor` with a strict timeout.
4. **Wire Event Ordering:** `response.output_item.added` (`type: "web_search_call"`, `status: "in_progress"`) MUST precede `response.output_item.done` (`type: "web_search_call"`, `status: "completed"`).
5. **Dormant Fallback Isolation:** Verify through unit tests that the SearXNG code is present in `search_provider.py` but is NOT called or imported during normal search execution.

---

## Multi-Surface System Blueprint

```
┌────────────────────────────────────────────────────────────────────────┐
│ SURFACE 1: Centralized Schema & Contract Layer                         │
│ Files: codex_core_coding_tools_schema.json & complete_schema.json      │
│ • Schema with query: string, optional engine: string                   │
│ • Official TypeScript declaration: declare const tools: { web_search } │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ SURFACE 2: In-Process Multi-Engine Provider (search_provider.py)       │
│ • Active Route: ddgs 9.16.1 (DDG, Brave, Google/Startpage, Bing)       │
│ • Zero regex; structured JSON extraction                               │
│ • Dormant Code: SearXNG fallback class (kept in file, unlinked)        │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ SURFACE 3: Responses API Wire Protocol & Streaming (stream.py)         │
│ • Emits native web_search_call SSE frames (WebSearchBegin / End)       │
│ • Drives Codex CLI official TUI: 🌐 Searching: "<query>"               │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ SURFACE 4: Proxy Handler & Tool Dispatcher (handler.py, discovery.py)  │
│ • Dispatches search tool calls in stream and tool execution loops      │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ SURFACE 5: Runner & Environment Flags (runner.py)                      │
│ • Injects --search and tools.web_search=true into codex.exe arguments │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ SURFACE 6: Comprehensive Verification Suite                            │
│ • Multi-engine unit tests, schema validation, wire protocol tests      │
└────────────────────────────────────────────────────────────────────────┘
```

---

### Task 1: Surface 2 – In-Process Multi-Engine Provider & Dormant Fallback Stub

**Files:**
- Modify: `codex/proxy/search_provider.py`
- Test: `tests/test_web_search_provider.py`

**Interfaces:**
- Consumes: `query: str`, optional `engine: str = "auto"`, optional `max_results: int = 5`.
- Produces: `execute_web_search(query: str, engine: str = "auto", max_results: int = 5) -> List[Dict[str, str]]`.
- Contains: `class SearXNGSearchProvider` (dormant fallback class, not connected to `execute_web_search`).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_web_search_provider.py
import pytest
from unittest.mock import patch, MagicMock
from codex.proxy.search_provider import (
    execute_web_search,
    format_search_results_markdown,
    SearXNGSearchProvider,
)

def test_execute_web_search_empty():
    assert execute_web_search("") == []
    assert execute_web_search("   ") == []

@patch("codex.proxy.search_provider.DDGS")
def test_execute_web_search_multi_engine_duckduckgo(mock_ddgs_cls):
    mock_inst = MagicMock()
    mock_inst.text.return_value = [
        {"title": "Python 3.12", "href": "https://python.org", "body": "Latest release features"}
    ]
    mock_ddgs_cls.return_value = mock_inst

    results = execute_web_search("python 3.12", engine="duckduckgo", max_results=3)
    assert len(results) == 1
    assert results[0]["title"] == "Python 3.12"
    assert results[0]["url"] == "https://python.org"
    assert results[0]["snippet"] == "Latest release features"

@patch("codex.proxy.search_provider.DDGS")
def test_execute_web_search_multi_engine_brave(mock_ddgs_cls):
    mock_inst = MagicMock()
    mock_inst.text.return_value = [
        {"title": "Brave Result", "href": "https://brave.com", "body": "Brave snippet"}
    ]
    mock_ddgs_cls.return_value = mock_inst

    results = execute_web_search("brave search", engine="brave", max_results=2)
    assert len(results) == 1
    assert results[0]["title"] == "Brave Result"

def test_searxng_fallback_is_dormant_and_unconnected():
    # Verify the SearXNG provider exists in the module as a fallback stub
    assert issubclass(SearXNGSearchProvider, object)
    provider = SearXNGSearchProvider()
    assert hasattr(provider, "search")
    # Verify that execute_web_search does NOT use SearXNG by default
    with patch.object(SearXNGSearchProvider, "search") as mock_searx_search:
        with patch("codex.proxy.search_provider.DDGS") as mock_ddgs:
            mock_ddgs.return_value.text.return_value = []
            execute_web_search("test query")
            assert not mock_searx_search.called
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest -o pythonpath=. tests/test_web_search_provider.py -v`
Expected: FAIL with `ImportError: cannot import name 'SearXNGSearchProvider'`

- [ ] **Step 3: Implement `search_provider.py` with `ddgs` and dormant SearXNG stub**

Implement:
1. `BACKEND_MAP`:
   ```python
   BACKEND_MAP = {
       "duckduckgo": "duckduckgo,brave",
       "brave": "brave,duckduckgo",
       "google": "startpage,duckduckgo,brave",
       "bing": "duckduckgo,brave",
       "auto": "duckduckgo,brave,startpage",
   }
   ```
2. `execute_web_search(query: str, engine: str = "auto", max_results: int = 5, timeout_s: float = 2.0)` using `DDGS(timeout=timeout_s).text(...)` with clean URL normalization and deduplication.
3. Standalone `class SearXNGSearchProvider` containing the research reference code, completely disconnected from `execute_web_search`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest -o pythonpath=. tests/test_web_search_provider.py -v`
Expected: PASS

---

### Task 2: Surface 1 – Centralized JSON Schema Multi-Engine Specification

**Files:**
- Modify: `codex/tools/schemas/codex_core_coding_tools_schema.json`
- Modify: `codex/tools/schemas/codex_complete_supported_tools_schema.json`
- Test: `tests/test_web_search_schema.py`

**Interfaces:**
- Consumes: Updated parameter schema supporting optional `engine: "duckduckgo" | "google" | "bing" | "brave" | "auto"`.
- Produces: Formal JSON Schema Draft-07 specification.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_web_search_schema.py
import json
from pathlib import Path

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "codex" / "tools" / "schemas"

def test_schema_supports_multi_engine_parameter():
    core_path = SCHEMA_DIR / "codex_core_coding_tools_schema.json"
    data = json.loads(core_path.read_text(encoding="utf-8"))
    ws = data["tools"]["web_search"]
    props = ws["parameters"]["properties"]
    assert "query" in props
    assert "engine" in props
    assert "enum" in props["engine"]
    assert "duckduckgo" in props["engine"]["enum"]
    assert "google" in props["engine"]["enum"]
    assert "bing" in props["engine"]["enum"]
    assert "brave" in props["engine"]["enum"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest -o pythonpath=. tests/test_web_search_schema.py -k test_schema_supports_multi_engine_parameter -v`
Expected: FAIL with `AssertionError: assert 'engine' in props`

- [ ] **Step 3: Update `codex_core_coding_tools_schema.json` and `complete` schema**

Add `engine` property to `web_search`:
```json
"engine": {
  "type": "string",
  "description": "Optional search engine preference: 'duckduckgo', 'google', 'bing', 'brave', or 'auto'. Defaults to 'auto'.",
  "enum": ["auto", "duckduckgo", "google", "bing", "brave"]
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest -o pythonpath=. tests/test_web_search_schema.py -v`
Expected: PASS

---

### Task 3: Surface 3 & 4 – Stream & Handler Multi-Engine Interception

**Files:**
- Modify: `codex/proxy/stream.py`
- Modify: `codex/tools/discovery.py`
- Test: `tests/test_web_search_proxy_integration.py`

**Interfaces:**
- Consumes: Tool arguments containing `query` and optional `engine`.
- Produces: Passes `engine` through to `execute_web_search` and streams native `web_search_call` SSE frames.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_web_search_proxy_integration.py
from unittest.mock import patch
from codex.tools.discovery import execute_tool

def test_execute_tool_passes_engine_selection():
    with patch("codex.proxy.search_provider.execute_web_search") as mock_search:
        mock_search.return_value = [{"title": "Google Result", "url": "https://google.com", "snippet": "Result"}]
        res = execute_tool("web_search", {"query": "python", "engine": "google"})
        mock_search.assert_called_with("python", engine="google")
        assert "[Google Result](https://google.com)" in res
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest -o pythonpath=. tests/test_web_search_proxy_integration.py -k test_execute_tool_passes_engine_selection -v`
Expected: FAIL (engine parameter not currently passed to `execute_web_search`).

- [ ] **Step 3: Update `codex/tools/discovery.py` and `codex/proxy/stream.py`**

In `codex/tools/discovery.py`:
```python
if name in ("web_search", "search"):
    from codex.proxy.search_provider import execute_web_search, format_search_results_markdown
    query = args_dict.get("query") or args_dict.get("q") or ""
    engine = args_dict.get("engine", "auto")
    results = execute_web_search(str(query), engine=str(engine))
    return format_search_results_markdown(results)
```
In `codex/proxy/stream.py`:
Extract `engine` from `arguments` and pass to `execute_web_search(query, engine=engine)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest -o pythonpath=. tests/test_web_search_proxy_integration.py -v`
Expected: PASS

---

### Task 4: Surface 5 – Runner CLI Flags & Configuration

**Files:**
- `codex/runner.py`
- Test: `tests/test_runner_search_flags.py`

**Interfaces:**
- Ensures `--search` and `-c tools.web_search=true` are verified and active in runner invocations.

- [ ] **Step 1: Run runner tests**

Run: `python -m pytest -o pythonpath=. tests/test_runner_search_flags.py -v`
Expected: PASS

---

### Task 5: Surface 6 – Full Regression Verification

**Files:**
- All 10 test suites in `tests/`

- [ ] **Step 1: Run the full test suite**

Run: `python -m pytest -o pythonpath=. tests/test_model_discovery.py tests/test_apply_patch_custom_tool.py tests/test_generalized_custom_tools.py tests/test_apply_patch_history_translation.py tests/test_apply_patch_native_stream.py tests/test_web_search_schema.py tests/test_web_search_provider.py tests/test_native_web_search_stream.py tests/test_web_search_proxy_integration.py tests/test_runner_search_flags.py -v`
Expected: 100% PASS (all 44+ tests pass).
