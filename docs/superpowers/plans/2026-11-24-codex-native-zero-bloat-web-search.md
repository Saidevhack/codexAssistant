# Codex CLI Native Zero-Bloat Fast Web Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement lightning-fast (<600ms), zero-bloat, in-process multi-engine web search for Codex CLI using `ddgs` (v9.16.1) without brittle regex, while retaining a zero-overhead dormant SearXNG bridge activated only via `SEARXNG_URL`.

**Architecture:** 
1. **Default Active In-Process Search (`ddgs`):** Executes directly within the proxy process using `ddgs` 9.16.1. Replaces fragile HTML/regex scraping with structured internal API calls. Supports multi-engine backend mapping (`duckduckgo`, `brave`, `startpage/google`, `bing`). Delivers sub-700ms response times with zero background daemons, zero Redis, zero Docker, and zero extra open ports.
2. **Zero-Overhead SearXNG Bridge:** `search_provider.py` includes a clean SearXNG client class. If `SEARXNG_URL` is set in the environment, it routes to that URL; if `SEARXNG_URL` is unset (default), it never attempts network connections to port 8888, eliminating latency delays and daemon dependencies.
3. **Responses API Wire Protocol (`codex.exe`):** Emits native `web_search_call` SSE events (`response.output_item.added` -> `response.output_item.done`) to render the official Codex CLI terminal search widget (`🌐 Searching: "<query>"`).
4. **Centralized Schema:** Declares `web_search` with engine selection in `codex_core_coding_tools_schema.json` and `codex_complete_supported_tools_schema.json`.

**Tech Stack:** Python 3.10+, `ddgs` 9.16.1, `httpx` 0.28.1, JSON Schema Draft-07, OpenAI Responses API SSE streaming, official Codex CLI binary (v0.170.0).

---

## Global Constraints

- **Zero Daemons / Zero Redis / Zero Docker by Default:** The search provider must run 100% in-process without requiring any local daemon on port 8888.
- **Zero Regex Scraping:** HTML scraping via regex is strictly eliminated; all parsing uses structured fields (`title`, `href`, `body`).
- **Client Model Slug:** Always keep `model = "gpt-5.5"` for `codex.exe` so binary feature gates for `apply_patch` and `web_search` remain active, with proxy translating upstream to `qwen36-35b`.
- **Latency Budget:** In-process search must complete in 300–700ms.

---

## Review Focus

1. **Unset `SEARXNG_URL` Behavior:** When `SEARXNG_URL` is not present in `os.environ`, the provider must directly invoke `ddgs` without creating connection attempts or socket timeouts to `127.0.0.1:8888`.
2. **ddgs Backend Mapping:** Ensure engine choices (`"duckduckgo"`, `"brave"`, `"google"`, `"bing"`, `"auto"`) map to currently working endpoints (`"duckduckgo,brave"`, `"startpage,duckduckgo"`, etc.) without failing.
3. **Result Normalization:** Validate that URLs have valid `http`/`https` schemes, unwrapped redirect links, and non-empty titles.
4. **Wire Event Ordering:** `response.output_item.added` (`type: "web_search_call"`, `status: "in_progress"`) MUST precede `response.output_item.done` (`type: "web_search_call"`, `status: "completed"`).
5. **Regression Verification:** Zero breakage of `apply_patch`, inline thinking blockquotes, or command execution.

---

## Multi-Surface System Blueprint

```
┌────────────────────────────────────────────────────────────────────────┐
│ SURFACE 1: Centralized Schema & Contract Layer                         │
│ Files: codex_core_coding_tools_schema.json & complete_schema.json      │
│ • Defines query (required) and engine (optional enum)                  │
│ • Full TypeScript declaration: declare const tools: { web_search }     │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ SURFACE 2: Zero-Bloat Fast In-Process Provider (search_provider.py)    │
│ • Active Default: ddgs 9.16.1 (<600ms latency, zero daemons)          │
│ • Dormant Hook: SearXNG bridge (only active when SEARXNG_URL is set)   │
│ • Clean result normalization and markdown link citations               │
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
│ • Launches codex.exe with --search and tools.web_search=true           │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ SURFACE 6: Comprehensive Verification Suite                            │
│ • Unit tests for ddgs provider, SearXNG dormant bridge, and stream     │
└────────────────────────────────────────────────────────────────────────┘
```

---

### Task 1: Surface 2 – Zero-Bloat In-Process Provider with Optional SearXNG Bridge

**Files:**
- Modify: `codex/proxy/search_provider.py`
- Test: `tests/test_web_search_provider.py`

**Interfaces:**
- Consumes: `query: str`, optional `engine: str = "auto"`, optional `max_results: int = 5`.
- Produces: `execute_web_search(query: str, engine: str = "auto", max_results: int = 5) -> List[Dict[str, str]]`.
- Contains: `SearXNGSearchProvider` (activated strictly if `SEARXNG_URL` is set, bypassed otherwise).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_web_search_provider.py
import os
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
def test_execute_web_search_default_uses_in_process_ddgs(mock_ddgs_cls):
    mock_inst = MagicMock()
    mock_inst.text.return_value = [
        {"title": "Python 3.12", "href": "https://python.org", "body": "Latest release features"}
    ]
    mock_ddgs_cls.return_value = mock_inst

    with patch.dict(os.environ, {}, clear=True):
        results = execute_web_search("python 3.12", engine="duckduckgo", max_results=3)
        assert len(results) == 1
        assert results[0]["title"] == "Python 3.12"
        assert results[0]["url"] == "https://python.org"
        assert results[0]["snippet"] == "Latest release features"

def test_searxng_bridge_dormant_when_env_unset():
    with patch.dict(os.environ, {}, clear=True):
        with patch.object(SearXNGSearchProvider, "search") as mock_searx_search:
            with patch("codex.proxy.search_provider.DDGS") as mock_ddgs:
                mock_ddgs.return_value.text.return_value = []
                execute_web_search("test query")
                # When SEARXNG_URL is not set, SearXNG search MUST NOT be called!
                assert not mock_searx_search.called

@patch("httpx.Client")
def test_searxng_bridge_active_when_env_set(mock_httpx_cls):
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "results": [{"title": "SearX Result", "url": "https://searx.org", "content": "SearX content"}]
    }
    mock_resp.raise_for_status = MagicMock()
    mock_client.get.return_value = mock_resp
    mock_httpx_cls.return_value.__enter__.return_value = mock_client

    with patch.dict(os.environ, {"SEARXNG_URL": "http://127.0.0.1:8888"}):
        results = execute_web_search("searx query")
        assert len(results) == 1
        assert results[0]["title"] == "SearX Result"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest -o pythonpath=. tests/test_web_search_provider.py -v`
Expected: FAIL (SearXNG bridge and multi-engine backend dispatch not yet implemented in `search_provider.py`).

- [ ] **Step 3: Implement zero-bloat `search_provider.py` with `ddgs` + optional SearXNG bridge**

Implement:
1. `BACKEND_MAP` for `ddgs`:
   ```python
   BACKEND_MAP = {
       "duckduckgo": "duckduckgo,brave",
       "brave": "brave,duckduckgo",
       "google": "startpage,duckduckgo,brave",
       "bing": "duckduckgo,brave",
       "auto": "duckduckgo,brave,startpage",
   }
   ```
2. `SearXNGSearchProvider`:
   - Checks `os.environ.get("SEARXNG_URL")`. If set, queries `f"{url}/search"` via `httpx`.
3. `execute_web_search`:
   - If `os.environ.get("SEARXNG_URL")` is set, calls `SearXNGSearchProvider`. If that fails or if unset, immediately uses `DDGS(timeout=2.0).text(...)` in-process.
4. Clean result normalization (`title`, `url`, `snippet`).

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest -o pythonpath=. tests/test_web_search_provider.py -v`
Expected: PASS

---

### Task 2: Surface 1 – Centralized JSON Schema Multi-Engine Property

**Files:**
- Modify: `codex/tools/schemas/codex_core_coding_tools_schema.json`
- Modify: `codex/tools/schemas/codex_complete_supported_tools_schema.json`
- Test: `tests/test_web_search_schema.py`

**Interfaces:**
- Consumes: Updated parameter schema supporting optional `engine: "auto" | "duckduckgo" | "google" | "bing" | "brave"`.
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest -o pythonpath=. tests/test_web_search_schema.py -k test_schema_supports_multi_engine_parameter -v`
Expected: FAIL

- [ ] **Step 3: Update `codex_core_coding_tools_schema.json` and `complete` schema**

Add `engine` property to `web_search` definition.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest -o pythonpath=. tests/test_web_search_schema.py -v`
Expected: PASS

---

### Task 3: Surface 3 & 4 – Stream Interception & Tool Dispatcher

**Files:**
- Modify: `codex/proxy/stream.py`
- Modify: `codex/tools/discovery.py`
- Test: `tests/test_web_search_proxy_integration.py`

**Interfaces:**
- Consumes: Tool arguments containing `query` and optional `engine`.
- Produces: Dispatches to `execute_web_search(query, engine=engine)` and streams native `web_search_call` SSE frames.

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
Expected: FAIL

- [ ] **Step 3: Update `codex/tools/discovery.py` and `codex/proxy/stream.py`**

Pass `engine` through to `execute_web_search(query, engine=engine)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest -o pythonpath=. tests/test_web_search_proxy_integration.py -v`
Expected: PASS

---

### Task 4: Surface 5 – Runner CLI Flags & Configuration

**Files:**
- `codex/runner.py`
- Test: `tests/test_runner_search_flags.py`

- [ ] **Step 1: Run runner verification**

Run: `python -m pytest -o pythonpath=. tests/test_runner_search_flags.py -v`
Expected: PASS

---

### Task 5: Surface 6 – Full Regression Verification

**Files:**
- All 10 test suites in `tests/`

- [ ] **Step 1: Run the full test suite**

Run: `python -m pytest -o pythonpath=. tests/test_model_discovery.py tests/test_apply_patch_custom_tool.py tests/test_generalized_custom_tools.py tests/test_apply_patch_history_translation.py tests/test_apply_patch_native_stream.py tests/test_web_search_schema.py tests/test_web_search_provider.py tests/test_native_web_search_stream.py tests/test_web_search_proxy_integration.py tests/test_runner_search_flags.py -v`
Expected: 100% PASS (all 45+ tests pass).
