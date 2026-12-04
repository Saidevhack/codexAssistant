import json
import time
import pytest
import httpx
from unittest.mock import patch, MagicMock

from codex.proxy.search_server import (
    start_in_process_search_server,
    _fetch_search_results,
)
from codex.proxy.search_provider import execute_web_search

TEST_SEARCH_PORT = 18889

def test_fetch_search_results_mocked():
    sample_html = """
    <html><body>
    <li class="b_algo">
        <h2><a href="https://python.org">Python Language</a></h2>
        <div class="b_caption"><p>The official home of Python.</p></div>
    </li>
    </body></html>
    """
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = sample_html

    with patch("codex.proxy.search_server._fetch_duckduckgo_lite_results", return_value=[]):
        with patch("httpx.Client.get", return_value=mock_resp):
            res = _fetch_search_results("python", max_results=5)
            assert len(res) == 1
            assert res[0]["title"] == "Python Language"
            assert res[0]["url"] == "https://python.org"
            assert "official home" in res[0]["content"]


def test_search_server_lifecycle_and_api():
    server = start_in_process_search_server(port=TEST_SEARCH_PORT)
    time.sleep(0.2)
    try:
        # 1. Health check
        with httpx.Client(timeout=2.0) as client:
            h_resp = client.get(f"http://127.0.0.1:{TEST_SEARCH_PORT}/health")
            assert h_resp.status_code == 200
            assert "local-search-server" in h_resp.text

        # 2. Mock search backend for search endpoint
        with patch("codex.proxy.search_server._fetch_search_results") as mock_fetch:
            mock_fetch.return_value = [
                {"title": "Test Result", "url": "https://example.com/test", "content": "Sample content"}
            ]
            with httpx.Client(timeout=2.0) as client:
                s_resp = client.get(f"http://127.0.0.1:{TEST_SEARCH_PORT}/search?q=test&format=json")
                assert s_resp.status_code == 200
                data = s_resp.json()
                assert data["query"] == "test"
                assert len(data["results"]) == 1
                assert data["results"][0]["title"] == "Test Result"

        # 3. Test through search_provider with env override
        with patch("codex.proxy.search_provider.get_tavily_api_key", return_value=None):
            with patch.dict("os.environ", {"SEARXNG_URL": f"http://127.0.0.1:{TEST_SEARCH_PORT}"}):
                with patch("codex.proxy.search_server._fetch_search_results") as mock_fetch:
                    mock_fetch.return_value = [
                        {"title": "Provider Test", "url": "https://example.org", "content": "Provider snippet"}
                    ]
                    results = execute_web_search("provider test")
                    assert len(results) == 1
                    assert results[0]["title"] == "Provider Test"
                    assert results[0]["url"] == "https://example.org"
    finally:
        server.shutdown()
        server.server_close()


def test_sanitize_search_query_normalizes_boolean_sites():
    from codex.proxy.search_server import sanitize_search_query
    q = "Infosys coding round experience last 2 months site:geeksforgeeks.org OR site:leetcode.com"
    sanitized = sanitize_search_query(q)
    assert "site:" not in sanitized
    assert " OR " not in sanitized
    assert "geeksforgeeks" in sanitized
    assert "leetcode" in sanitized
    assert "Infosys" in sanitized


def test_deduplicate_results_caps_single_domain():
    from codex.proxy.search_server import _deduplicate_results, _extract_base_domain
    items = [
        {"title": "Home", "url": "https://www.infosys.com/", "content": "1"},
        {"title": "Careers", "url": "https://www.infosys.com/careers.html", "content": "2"},
        {"title": "Portal", "url": "https://career.infosys.com/", "content": "3"},
        {"title": "Sign In", "url": "https://infyme.infosys.com/lncweb/", "content": "4"},
        {"title": "GFG Prep", "url": "https://www.geeksforgeeks.org/infosys-prep/", "content": "5"},
        {"title": "Leetcode Discuss", "url": "https://leetcode.com/discuss/infosys", "content": "6"},
    ]
    filtered = _deduplicate_results(items, max_per_domain=2, max_results=5)
    infosys_count = sum(1 for x in filtered if _extract_base_domain(x["url"]) == "infosys.com")
    assert infosys_count == 2
    assert any("geeksforgeeks" in x["url"] for x in filtered)
    assert any("leetcode" in x["url"] for x in filtered)
    assert len(filtered) <= 5


def test_fetch_duckduckgo_lite_results_parsing():
    from codex.proxy.search_server import _parse_duckduckgo_lite_html
    sample_html = """
    <html><body><table>
    <tr><td><a class="result-link" href="https://example.com/interview">Interview Questions</a></td></tr>
    <tr><td class="result-snippet">Top questions asked in coding round.</td></tr>
    </table></body></html>
    """
    res = _parse_duckduckgo_lite_html(sample_html, max_results=5)
    assert len(res) == 1
    assert res[0]["title"] == "Interview Questions"
    assert res[0]["url"] == "https://example.com/interview"
    assert "Top questions" in res[0]["content"]

