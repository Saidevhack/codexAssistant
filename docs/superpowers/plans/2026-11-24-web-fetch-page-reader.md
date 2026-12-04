# Implementation Plan: Webpage Extraction & Page Reading (`web_fetch` / `open_page`)

## Executive Summary
This plan adds native webpage extraction and page-reading capabilities (`web_fetch` / `open_page`) to Codex CLI v0.170.0 through our local proxy.
It implements the research agent's recommended stack: **HTTPX + Trafilatura + Markdownify (with lxml & bs4 fallback)**, fully wires native `open_page` wire SSE events for the Codex CLI terminal UI (`🌐 Reading page: "<url>"`), and registers the tool across both centralized schemas.

---

## Architecture & Wire Protocol

```mermaid
flowchart TD
    subgraph RemoteLLM ["Remote LLM (OpenAI / DeepSeek / Claude)"]
        FC["Call tool: web_fetch(url)"]
        Ingest["Ingest extracted Markdown"]
    end

    subgraph LocalProxy ["Local Codex Proxy (:8080)"]
        Detect{"Detect web_fetch"}
        FetchWorker["codex/proxy/web_fetch.py\nSSRF Check + HTTPX Fetch\nTrafilatura + Markdownify"]
        SSEGen["codex/proxy/stream.py\nEmit native open_page SSE"]
    end

    subgraph CodexCLI ["Codex CLI v0.170.0 (codex.exe)"]
        TUI["Terminal UI Widget:\n🌐 Reading page: 'https://docs.rs/...'"]
    end

    FC --> Detect
    Detect -->|1. Native SSE| SSEGen -->|WebSearchCall open_page| CodexCLI
    Detect -->|2. Async Extractor| FetchWorker
    FetchWorker -->|3. Clean Markdown| Ingest
```

### Protocol Alignment with Codex CLI v0.170.0
In Codex CLI Rust source (`WebSearchAction::OpenPage { url }`), the JSON representation is:
```json
{
  "type": "web_search_call",
  "action": {
    "type": "open_page",
    "url": "https://example.com/docs"
  },
  "status": "completed"
}
```
This triggers the native CLI terminal spinner widget `🌐 Reading page: "<url>"` without any GUI browser overhead or browser daemons.

---

## File Structure & Responsibilities

| File | Responsibility |
|---|---|
| `codex/proxy/web_fetch.py` | Standalone async web fetching module. Implements SSRF guard (rejects private/loopback/multicast IPs), HTTP client fetching with User-Agent spoofing, and a layered extractor (Trafilatura primary -> Markdownify/BS4 fallback) with markdown-safe token truncation (8,000 chars). |
| `codex/tools/schemas/codex_core_coding_tools_schema.json` | Register `web_fetch` schema & TypeScript declaration in the core coding schema. |
| `codex/tools/schemas/codex_complete_supported_tools_schema.json` | Register `web_fetch` schema & TypeScript declaration in the complete supported tools schema. |
| `codex/tools/discovery.py` | Add `web_fetch` and alias `open_page` to `execute_tool()` so proxy can invoke the tool directly. |
| `codex/proxy/stream.py` | Intercept `web_fetch` calls in `transform_responses_stream()`, emit `open_page` SSE frames to Codex CLI, and yield the extracted content. |
| `tests/test_web_fetch.py` | Unit tests for SSRF validation, HTML extraction, code-block preservation, fallback behavior, and length truncation. |
| `tests/test_web_search_schema.py` | Schema assertion tests verifying `web_fetch` presence and contract validity across both centralized schema files. |
