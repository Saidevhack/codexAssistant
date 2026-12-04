import asyncio
from unittest.mock import patch, MagicMock

from codex.proxy.web_fetch import (
    is_safe_url,
    fetch_webpage_content,
    clean_and_truncate_markdown,
)

def test_is_safe_url_allows_public_urls():
    assert is_safe_url("https://docs.python.org/3/library/asyncio.html") is True
    assert is_safe_url("http://example.com/api/v1") is True
    assert is_safe_url("https://github.com/torvalds/linux") is True

def test_is_safe_url_blocks_private_and_loopback():
    assert is_safe_url("http://localhost:8080/metrics") is False
    assert is_safe_url("http://127.0.0.1:8888") is False
    assert is_safe_url("http://0.0.0.0") is False
    assert is_safe_url("http://192.168.1.1/admin") is False
    assert is_safe_url("http://10.0.0.5") is False
    assert is_safe_url("http://172.16.0.1") is False
    assert is_safe_url("http://169.254.169.254/latest/meta-data/") is False
    assert is_safe_url("file:///etc/passwd") is False
    assert is_safe_url("ftp://server.local") is False

def test_clean_and_truncate_markdown_preserves_code_blocks():
    sample = "Intro text\n\n```python\ndef hello():\n    print('world')\n" + ("x" * 1000)
    truncated = clean_and_truncate_markdown(sample, max_chars=200)
    # Must ensure unclosed code fences are closed
    assert truncated.count("```") % 2 == 0
    assert "[... Truncated:" in truncated

def test_fetch_webpage_content_ssrf_rejection():
    res = asyncio.run(fetch_webpage_content("http://127.0.0.1:8080/private"))
    assert "blocked" in res.lower() or "error" in res.lower()

def test_fetch_webpage_content_extraction():
    sample_html = """
    <!DOCTYPE html>
    <html>
    <head><title>Test Documentation</title></head>
    <body>
        <nav><a href="/">Home</a> <a href="/about">About</a></nav>
        <header><h1>Welcome to FooLib</h1></header>
        <article>
            <h2>Installation</h2>
            <p>Run the following command:</p>
            <pre><code>pip install foolib</code></pre>
            <p>FooLib provides high performance utilities for developers.</p>
        </article>
        <footer><p>Copyright 2026. All rights reserved.</p></footer>
    </body>
    </html>
    """
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "text/html; charset=utf-8"}
    mock_resp.text = sample_html

    with patch("httpx.AsyncClient.get", return_value=mock_resp):
        content = asyncio.run(fetch_webpage_content("https://example.com/docs"))
        assert "foolib" in content.lower()
        assert "pip install foolib" in content


def test_fetch_webpage_content_sync_and_tavily():
    from codex.proxy.web_fetch import fetch_webpage_content_sync, _extract_via_tavily

    # Test Tavily extraction mock
    mock_tavily_resp = MagicMock()
    mock_tavily_resp.status_code = 200
    mock_tavily_resp.json.return_value = {
        "results": [{"url": "https://example.com/page", "raw_content": "# Clean Article\nThis is extracted by Tavily."}]
    }
    with patch("httpx.Client.post", return_value=mock_tavily_resp):
        res = _extract_via_tavily("https://example.com/page", api_key="tvly-mock")
        assert res is not None
        assert "Clean Article" in res
        assert "extracted by Tavily" in res

    # Test sync fetcher fallback
    mock_http_resp = MagicMock()
    mock_http_resp.status_code = 200
    mock_http_resp.headers = {"content-type": "text/html; charset=utf-8"}
    mock_http_resp.text = "<article><h1>Sync Extracted</h1><p>Sync paragraph content.</p></article>"

    with patch("codex.proxy.web_fetch.get_tavily_api_key", return_value=None):
        with patch("httpx.Client.get", return_value=mock_http_resp):
            sync_res = fetch_webpage_content_sync("https://example.com/sync-page")
            assert "Sync Extracted" in sync_res
            assert "Sync paragraph content." in sync_res

