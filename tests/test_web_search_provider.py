import os
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import codex.proxy.search_provider as sp
from codex.proxy.search_provider import (
    execute_web_search,
    format_search_results_markdown,
)

def test_no_ddgs_dependency_in_search_provider():
    # Verify ddgs or duckduckgo_search is NOT imported in search_provider
    import inspect
    source = inspect.getsource(sp)
    assert "import DDGS" not in source
    assert "from ddgs" not in source
    assert "duckduckgo_search" not in source

def test_execute_web_search_empty():
    assert execute_web_search("") == []
    assert execute_web_search("   ") == []

@patch("httpx.Client")
def test_execute_web_search_searxng_success(mock_httpx_cls):
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "results": [
            {
                "title": "Python Documentation",
                "url": "https://docs.python.org/3/",
                "content": "Official Python 3 documentation and tutorials.",
            }
        ]
    }
    mock_resp.raise_for_status = MagicMock()
    mock_client.get.return_value = mock_resp
    mock_httpx_cls.return_value.__enter__.return_value = mock_client

    results = execute_web_search("python docs", engine="auto", max_results=3)
    assert len(results) == 1
    assert results[0]["title"] == "Python Documentation"
    assert results[0]["url"] == "https://docs.python.org/3/"
    assert results[0]["snippet"] == "Official Python 3 documentation and tutorials."
    
    # Verify params sent to SearXNG
    call_args = mock_client.get.call_args
    params = call_args[1].get("params", {})
    assert params["q"] == "python docs"
    assert params["format"] == "json"
    assert "google,bing,duckduckgo,brave" in params["engines"]

@patch("httpx.Client")
def test_execute_web_search_searxng_engine_selection(mock_httpx_cls):
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"results": []}
    mock_resp.raise_for_status = MagicMock()
    mock_client.get.return_value = mock_resp
    mock_httpx_cls.return_value.__enter__.return_value = mock_client

    execute_web_search("google specific", engine="google")
    call_args = mock_client.get.call_args
    params = call_args[1].get("params", {})
    assert params["engines"] == "google"

@patch("httpx.Client")
def test_execute_web_search_searxng_connection_error_returns_empty(mock_httpx_cls):
    mock_client = MagicMock()
    mock_client.get.side_effect = Exception("Connection refused on port 8888")
    mock_httpx_cls.return_value.__enter__.return_value = mock_client

    results = execute_web_search("failing query")
    assert results == []

def test_format_search_results_markdown():
    sample = [
        {"title": "Python Docs", "url": "https://python.org", "snippet": "Official docs."},
    ]
    md = format_search_results_markdown(sample)
    assert "[Python Docs](https://python.org)" in md
    assert "Official docs." in md
