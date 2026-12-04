"""
Web Search & Web Fetch MCP Server for CodexAssistant.

Provides modular, non-bloating web research tools:
1. web_search: Multi-engine web search with brand-collapse protection, auth-path filtering,
   root-domain deduplication, and zero-HTML clean snippet output.
2. web_fetch: Surgical webpage reading with SSRF/private IP protection, 2MB payload cap,
   HTML-to-Markdown conversion, and chunked partitioning to prevent LLM context bloat.
"""
from __future__ import annotations

import base64
import collections
import contextlib
import gzip
import html
import io
import ipaddress
import json
import os
import re
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
import warnings
from typing import Any, Dict, List, Optional, Tuple

# Suppress runtime deprecation/rename warnings from search engines
warnings.filterwarnings("ignore")

@contextlib.contextmanager
def _silence_search_noise():
    """Silence aggressive stdout/stderr logs, rename warnings, and debug spam from search packages and Rust primp."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        orig_showwarning = warnings.showwarning
        warnings.showwarning = lambda msg, cat, fname, lineno, file=None, line=None: None

        devnull = None
        old_stdout_handle = None
        old_stderr_handle = None
        kernel32 = None
        old_fd1 = None
        old_fd2 = None

        # 1. Flush and redirect C runtime file descriptors (catches Rust println! and C printf)
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            old_fd1 = os.dup(1)
            old_fd2 = os.dup(2)
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull_fd, 1)
            os.dup2(devnull_fd, 2)
            os.close(devnull_fd)
        except Exception:
            pass

        # 2. Redirect Win32 OS handles (catches Windows console direct write handles)
        if sys.platform == "win32":
            try:
                import ctypes
                import msvcrt
                kernel32 = ctypes.windll.kernel32
                devnull = open(os.devnull, "w")
                devnull_handle = msvcrt.get_osfhandle(devnull.fileno())
                old_stdout_handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
                old_stderr_handle = kernel32.GetStdHandle(-12)  # STD_ERROR_HANDLE
                kernel32.SetStdHandle(-11, devnull_handle)
                kernel32.SetStdHandle(-12, devnull_handle)
            except Exception:
                pass

        try:
            yield
        finally:
            if sys.platform == "win32" and kernel32 is not None:
                try:
                    if old_stdout_handle is not None:
                        kernel32.SetStdHandle(-11, old_stdout_handle)
                    if old_stderr_handle is not None:
                        kernel32.SetStdHandle(-12, old_stderr_handle)
                    if devnull is not None:
                        devnull.close()
                except Exception:
                    pass
            if old_fd1 is not None and old_fd2 is not None:
                try:
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os.dup2(old_fd1, 1)
                    os.dup2(old_fd2, 2)
                    os.close(old_fd1)
                    os.close(old_fd2)
                except Exception:
                    pass
            warnings.showwarning = orig_showwarning

try:
    from mcp.server.mcpserver import MCPServer
except (ImportError, ModuleNotFoundError):
    try:
        from mcp.server.fastmcp import FastMCP as MCPServer
    except (ImportError, ModuleNotFoundError):
        from mcp.server import FastMCP as MCPServer

# Initialize MCP Server
app = MCPServer("codex-web")

# Import official 'ddgs' package (clean, no warnings)
with _silence_search_noise():
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS
        except Exception:
            DDGS = None


def _check_brand_collapse(items: List[Dict[str, str]], query_text: str) -> Tuple[bool, Optional[str]]:
    """
    Detects if search results are monopolized by a single corporate domain (e.g. searching
    for interview prep or docs returning only login/portal pages of that brand).
    """
    if not items or len(items) < 3:
        return False, None

    base_names = []
    for it in items:
        h = urllib.parse.urlparse(it.get("href", "")).netloc.lower()
        if h:
            parts = h.split(".")
            base_names.append(parts[-2] if len(parts) >= 2 else h)

    if not base_names:
        return False, None

    top_base, count = collections.Counter(base_names).most_common(1)[0]
    q_words = [w.lower() for w in query_text.split() if len(w) >= 3]

    for qw in q_words:
        if top_base in qw or qw in top_base:
            if (count / len(items)) >= 0.4:
                return True, qw

    return False, None


def _scrape_bing_fallback(query: str, max_results: int = 6) -> List[Dict[str, str]]:
    """
    Robust fallback scraper against Bing search when DDGS is unavailable or rate-limited.
    Decodes Bing's base64 destination URLs (u=a1...) to retrieve canonical links.
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return []

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    url = f"https://www.bing.com/search?q={urllib.parse.quote(query)}"
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            content = resp.read().decode("utf-8", errors="replace")
        soup = BeautifulSoup(content, "html.parser")
    except Exception:
        return []

    items: List[Dict[str, str]] = []
    auth_paths = {"/login", "/signin", "/auth", "/oauth", "/sso", "/saml", "/adfs"}

    for li in soup.find_all("li", class_="b_algo"):
        h2 = li.find("h2")
        if not h2:
            continue
        a_elem = h2.find("a", href=True)
        if not a_elem:
            continue
        t_text = a_elem.get_text().strip()
        dest_url = a_elem["href"]

        # Decode Bing redirect URL if present
        u_m = re.search(r"[?&]u=a1([a-zA-Z0-9_-]+)", dest_url)
        if u_m:
            try:
                padded = u_m.group(1) + "=" * ((4 - len(u_m.group(1)) % 4) % 4)
                decoded = base64.b64decode(padded.replace("-", "+").replace("_", "/")).decode("utf-8", errors="ignore")
                if decoded.startswith("http"):
                    dest_url = decoded
            except Exception:
                pass

        p_elem = li.find("p")
        s_text = p_elem.get_text().strip() if p_elem else ""
        parsed_u = urllib.parse.urlparse(dest_url)
        if t_text and dest_url.startswith("http") and not any(ap in parsed_u.path.lower() for ap in auth_paths):
            items.append({"title": t_text, "href": dest_url, "body": s_text})
        if len(items) >= max_results * 2:
            break

    return items


@app.tool()
def web_search(
    query: str,
    engine: str = "auto",
    max_results: int = 6,
    topic: str = "general",
) -> str:
    """
    Search the web for technical documentation, articles, coding solutions, error messages, or news.
    Returns clean titles, destination URLs, and snippets without HTML tags or session bloat.

    Parameters:
    - query: The search query string.
    - engine: Search engine preference ('auto', 'google', 'duckduckgo', 'yahoo', 'bing', 'brave').
    - max_results: Maximum number of diverse search results to return (default: 6, max: 15).
    - topic: Search topic domain - 'general' (default for docs, tech, code) or 'news' (for latest headlines and breaking updates).
    """
    raw_query = query.strip()
    if not raw_query:
        return "Search query was empty."

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    engine_pref = engine.strip().lower()
    max_count = max(1, min(15, max_results))
    topic_pref = topic.strip().lower()

    # Normalize query without destroying useful domain/site qualifiers
    clean_query = re.sub(r"\b(OR|AND|NOT)\b", " ", raw_query)
    clean_query = re.sub(r"\s+", " ", clean_query).strip()

    auth_paths = {"/login", "/signin", "/auth", "/oauth", "/sso", "/saml", "/adfs"}
    raw_items: List[Dict[str, str]] = []

    # 1. Attempt DuckDuckGo search if available
    if DDGS is not None:
        backend_choice = "auto"
        if engine_pref in ("yahoo", "duckduckgo", "brave", "mojeek"):
            backend_choice = engine_pref

        # News mode requested explicitly via topic parameter
        if topic_pref == "news":
            try:
                with _silence_search_noise():
                    ddgs_inst = DDGS()
                    news_raw = list(ddgs_inst.news(clean_query, max_results=max_count * 2))
                for n_it in news_raw:
                    if isinstance(n_it, dict):
                        n_href = n_it.get("url") or n_it.get("href")
                        n_title = n_it.get("title")
                        n_body = n_it.get("body") or n_it.get("snippet", "")
                        n_date = n_it.get("date", "")
                        if n_href and n_title:
                            snippet_text = f"[{n_date}] {n_body}" if n_date else n_body
                            raw_items.append({"title": n_title, "href": n_href, "body": snippet_text})
            except Exception:
                pass

        if not raw_items:
            try:
                with _silence_search_noise():
                    ddgs_inst = DDGS()
                    initial_items = [
                        it for it in ddgs_inst.text(clean_query, backend=backend_choice, max_results=max_count * 3)
                        if isinstance(it, dict) and it.get("href")
                    ]
                is_collapsed, matched_token = _check_brand_collapse(initial_items, clean_query)
                if is_collapsed and matched_token:
                    tokens = clean_query.split()
                    shifted_query = " ".join(w for w in tokens if w.lower() != matched_token) + " " + matched_token
                    try:
                        with _silence_search_noise():
                            shifted_items = [
                                it for it in ddgs_inst.text(shifted_query, backend=backend_choice, max_results=max_count * 3)
                                if isinstance(it, dict) and it.get("href")
                            ]
                        is_shifted_collapsed, _ = _check_brand_collapse(shifted_items, shifted_query)
                        if shifted_items and not is_shifted_collapsed:
                            raw_items = shifted_items
                    except Exception:
                        pass
                if not raw_items and initial_items:
                    raw_items = initial_items
            except Exception:
                pass

    # 2. Bing fallback if DDGS returned zero/few results or suffered brand collapse
    valid_items = [it for it in raw_items if it.get("href")]
    is_still_collapsed, matched_token = _check_brand_collapse(valid_items, clean_query)
    if len(valid_items) < 2 or is_still_collapsed:
        bing_queries = [clean_query]
        if matched_token:
            tokens = clean_query.split()
            bing_queries.insert(0, " ".join(w for w in tokens if w.lower() != matched_token) + " " + matched_token)

        for b_q in bing_queries:
            bing_items = _scrape_bing_fallback(b_q, max_results=max_count)
            if bing_items:
                is_b_collapsed, _ = _check_brand_collapse(bing_items, b_q)
                if not is_b_collapsed or len(valid_items) < 2:
                    raw_items = bing_items
                    break

    # 3. Post-process: Filter auth paths, deduplicate root domains, format cleanly
    domain_counts: collections.defaultdict[str, int] = collections.defaultdict(int)
    seen_urls = set()
    results: List[str] = []

    for itm in raw_items:
        t = itm.get("title", "").strip()
        l = itm.get("href", "").strip()
        s = itm.get("body", "").strip()
        if not t or not l or l in seen_urls:
            continue

        parsed_l = urllib.parse.urlparse(l)
        if any(ap in parsed_l.path.lower() for ap in auth_paths):
            continue

        parts = parsed_l.netloc.lower().split(".")
        root_domain = ".".join(parts[-2:]) if len(parts) >= 2 else parsed_l.netloc.lower()
        if domain_counts[root_domain] >= 2:
            continue

        domain_counts[root_domain] += 1
        seen_urls.add(l)
        results.append(f"• Title: {t}\n  Source: {l}\n  Snippet: {s}")
        if len(results) >= max_count:
            break

    if results:
        engine_label = engine_pref.capitalize() if engine_pref != "auto" else "Auto"
        return f"Web Search Results ({engine_label}) for '{raw_query}':\n\n" + "\n\n".join(results[:max_count])

    return f"Search completed for '{raw_query}' but no direct articles found."


@app.tool()
def web_fetch(
    url: str,
    partition: int = 1,
) -> str:
    """
    Surgically fetches and parses the text/markdown content of a webpage or documentation URL.
    Includes SSRF private-network protection, size limit protection (2MB), and partition chunking
    to protect the conversation context window.

    Parameters:
    - url: The full web URL to fetch (http:// or https://).
    - partition: Which text partition (chunk) to read (default: 1, 6000 characters per partition).
    """
    target_url = url.strip()
    if not target_url:
        return "No URL specified to fetch."

    if not target_url.startswith("http://") and not target_url.startswith("https://"):
        target_url = "https://" + target_url

    parsed = urllib.parse.urlsplit(target_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        return "Error: Unsupported or malformed URL scheme."

    # 1. SSRF Protection: Validate that hostname does not resolve to private/local/reserved IP
    try:
        resolved_addresses = socket.getaddrinfo(
            parsed.hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
        if not resolved_addresses or any(
            not ipaddress.ip_address(record[4][0].split("%", 1)[0]).is_global
            for record in resolved_addresses
        ):
            return "Error: Fetching private, local, or reserved network addresses is not allowed."
    except (socket.gaierror, ValueError) as exc:
        return f"Error: URL address validation failed: {exc}"

    # 2. Safe HTTP fetch with size limits and redirect blocking
    try:
        clean_headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

        class _NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, request, fp, code, msg, headers, newurl):
                return None

        req = urllib.request.Request(target_url, headers=clean_headers)
        opener = urllib.request.build_opener(_NoRedirect)
        with opener.open(req, timeout=12) as resp:
            raw_bytes = resp.read(2 * 1024 * 1024 + 1)
            if len(raw_bytes) > 2 * 1024 * 1024:
                return "Error: Webpage exceeds maximum allowed size (2MB)."

            if resp.info().get("Content-Encoding") == "gzip":
                try:
                    with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes)) as gz:
                        raw_bytes = gz.read(2 * 1024 * 1024 + 1)
                    if len(raw_bytes) > 2 * 1024 * 1024:
                        return "Error: Decompressed webpage exceeds size limit."
                except Exception:
                    pass

            raw_html = raw_bytes.decode("utf-8", errors="replace")

        # 3. HTML Sanitization to clean Markdown
        clean = re.sub(
            r"<(script|style|nav|header|footer|noscript|svg|aside)[^>]*>.*?</\1>",
            "",
            raw_html,
            flags=re.DOTALL | re.IGNORECASE,
        )
        t_m = re.search(r"<title>(.*?)</title>", clean, re.IGNORECASE)
        page_title = html.unescape(t_m.group(1)).strip() if t_m else target_url

        clean = re.sub(r"<h1[^>]*>(.*?)</h1>", r"\n# \1\n", clean, flags=re.DOTALL | re.IGNORECASE)
        clean = re.sub(r"<h2[^>]*>(.*?)</h2>", r"\n## \1\n", clean, flags=re.DOTALL | re.IGNORECASE)
        clean = re.sub(r"<h3[^>]*>(.*?)</h3>", r"\n### \1\n", clean, flags=re.DOTALL | re.IGNORECASE)
        clean = re.sub(r"<li[^>]*>(.*?)</li>", r"\n* \1", clean, flags=re.DOTALL | re.IGNORECASE)
        clean = re.sub(r"<pre[^>]*>(.*?)</pre>", r"\n```\n\1\n```\n", clean, flags=re.DOTALL | re.IGNORECASE)
        clean = re.sub(r"<p[^>]*>(.*?)</p>", r"\n\1\n", clean, flags=re.DOTALL | re.IGNORECASE)
        clean = re.sub(r"<br\s*/?>", "\n", clean, flags=re.IGNORECASE)

        text = html.unescape(re.sub(r"<[^>]+>", " ", clean))
        text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        # 4. Anti-Bloat Partitioning (Surgical size to prevent LLM prompt blowup)
        partition_num = max(1, int(partition))
        chunk_size = 2000
        total_chunks = max(1, (len(text) + chunk_size - 1) // chunk_size)
        start_idx = (partition_num - 1) * chunk_size
        end_idx = start_idx + chunk_size
        chunk_text = text[start_idx:end_idx]

        header = (
            f"Page: {page_title}\n"
            f"URL: {target_url}\n"
            f"[Partition {partition_num} of {total_chunks}] (Characters {start_idx} to {min(end_idx, len(text))} of {len(text)})\n\n"
        )
        if partition_num < total_chunks:
            chunk_text += f"\n\n... [More content available in partition {partition_num + 1} of {total_chunks}]"

        return f"{header}{chunk_text}"
    except Exception as e:
        return f"Error: Failed to fetch webpage at {target_url}: {str(e)}"


def main() -> None:
    """Run the web search & fetch MCP server over stdio."""
    app.run(transport="stdio")


if __name__ == "__main__":
    main()

