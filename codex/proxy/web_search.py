"""
CodexAssistant Web Search & Webpage Fetch Provider (Tavily).
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import httpx

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

log = logging.getLogger("codex.proxy.web_search")
log.addHandler(logging.NullHandler())
log.propagate = False


def get_tavily_api_key() -> Optional[str]:
    """Retrieve Tavily API key from environment."""
    return os.environ.get("TAVILY_API_KEY", "").strip() or None


# ---------------------------------------------------------------------------
# Web Search
# ---------------------------------------------------------------------------


def execute_web_search(
    query: str,
    engine: str = "auto",
    max_results: int = 5,
    timeout_s: float = 6.0,
) -> List[Dict[str, Any]]:
    """Execute live web search via Tavily API, preserving full result fields."""
    if not query or not query.strip():
        return [{"title": "Web Search Error", "url": "", "snippet": "Query not received."}]

    tavily_key = get_tavily_api_key()
    if not tavily_key:
        log.warning("TAVILY_API_KEY is not configured; web search skipped.")
        return [{"title": "Web Search Error", "url": "", "snippet": "TAVILY_API_KEY is not configured."}]

    payload = {
        "api_key": tavily_key,
        "query": query.strip(),
        "search_depth": "basic",
        "include_answer": True,
        "max_results": max_results,
    }
    try:
        with httpx.Client(timeout=timeout_s, trust_env=False) as client:
            resp = client.post("https://api.tavily.com/search", json=payload)
            resp.raise_for_status()
            return resp.json().get("results", [])
    except Exception as e:
        log.warning("Tavily search request failed: %s", e)
        return [{"title": "Web Search Error", "url": "", "content": f"Tavily search request failed: {e}"}]


def format_search_results_markdown(results: List[Dict[str, Any]]) -> str:
    """Format search results into clean markdown citations."""
    if not results:
        return "No search results found."

    md_lines = ["### Web Search Results:"]
    for i, r in enumerate(results, start=1):
        title = str(r.get("title") or "Result").strip()
        url = str(r.get("url") or "").strip()
        content = str(r.get("content") or r.get("snippet") or "").strip()
        md_lines.append(f"{i}. [{title}]({url})")
        if content:
            md_lines.append(f"   {content}")
    return "\n\n".join(md_lines)


# ---------------------------------------------------------------------------
# Webpage Fetch (Tavily Extract)
# ---------------------------------------------------------------------------


def fetch_webpage_content(
    url: str,
    max_chars: Optional[int] = None,
    timeout: float = 10.0,
) -> str:
    """Fetch webpage content using Tavily Extract API."""
    clean_url = (url or "").strip()
    if not clean_url:
        return "[Error: URL not received.]"
    tavily_key = get_tavily_api_key()
    if not tavily_key:
        return "[Error: TAVILY_API_KEY is not configured for webpage extraction.]"

    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            resp = client.post(
                "https://api.tavily.com/extract",
                json={"api_key": tavily_key, "urls": [clean_url]},
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            if results and isinstance(results, list):
                raw = (results[0].get("raw_content") or "").strip()
                if raw:
                    return raw[:max_chars] if max_chars else raw
            return f"[Warning: No readable content extracted from '{clean_url}']"
    except Exception as exc:
        log.warning("Tavily page extraction failed for %s: %s", clean_url, exc)
        return f"[Error: Failed to extract '{clean_url}': {exc}]"
