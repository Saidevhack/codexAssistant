import json
import sys
from pathlib import Path
from unittest.mock import patch
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codex.proxy.stream import iter_sse_blocks, transform_responses_stream

def test_transform_responses_stream_converts_search_to_native_web_search_call():
    upstream_frames = [
        "event: response.created\ndata: {\"type\": \"response.created\", \"response\": {\"id\": \"resp_1\", \"status\": \"in_progress\", \"output\": []}}\n\n",
        "event: response.output_item.added\ndata: {\"type\": \"response.output_item.added\", \"output_index\": 0, \"item\": {\"id\": \"fc_ws_1\", \"type\": \"function_call\", \"call_id\": \"call_ws_1\", \"name\": \"web_search\", \"arguments\": \"\"}}\n\n",
        "event: response.function_call_arguments.done\ndata: {\"type\": \"response.function_call_arguments.done\", \"item_id\": \"fc_ws_1\", \"arguments\": \"{\\\"query\\\": \\\"latest python release\\\"}\"}\n\n",
        "event: response.output_item.done\ndata: {\"type\": \"response.output_item.done\", \"output_index\": 0, \"item\": {\"id\": \"fc_ws_1\", \"type\": \"function_call\", \"call_id\": \"call_ws_1\", \"name\": \"web_search\", \"arguments\": \"{\\\"query\\\": \\\"latest python release\\\"}\"}}\n\n",
        "event: response.completed\ndata: {\"type\": \"response.completed\", \"response\": {\"id\": \"resp_1\", \"status\": \"completed\"}}\n\n",
    ]
    
    def line_generator():
        for frame in upstream_frames:
            for line in frame.splitlines():
                yield line

    with patch("codex.proxy.search_provider.execute_web_search") as mock_search:
        mock_search.return_value = [
            {"title": "Python 3.12", "url": "https://python.org", "snippet": "New features in 3.12"}
        ]
        transformed = list(transform_responses_stream(iter_sse_blocks(line_generator())))
        
    all_output = "\n".join(transformed)
    assert "web_search_call" in all_output
    assert "latest python release" in all_output
    assert "Python 3.12" in all_output
    # Must ALSO emit the function_call frame so Codex CLI triggers tool execution continuation
    assert "function_call" in all_output
    from codex.proxy.handler import INTERCEPTED_TOOL_CACHE
    assert "call_ws_1" in INTERCEPTED_TOOL_CACHE
    assert "Python 3.12" in INTERCEPTED_TOOL_CACHE["call_ws_1"]

def test_transform_responses_stream_converts_fetch_to_native_open_page_call():
    upstream_frames = [
        "event: response.created\ndata: {\"type\": \"response.created\", \"response\": {\"id\": \"resp_2\", \"status\": \"in_progress\", \"output\": []}}\n\n",
        "event: response.output_item.added\ndata: {\"type\": \"response.output_item.added\", \"output_index\": 0, \"item\": {\"id\": \"fc_wf_1\", \"type\": \"function_call\", \"call_id\": \"call_wf_1\", \"name\": \"web_fetch\", \"arguments\": \"\"}}\n\n",
        "event: response.function_call_arguments.done\ndata: {\"type\": \"response.function_call_arguments.done\", \"item_id\": \"fc_wf_1\", \"arguments\": \"{\\\"url\\\": \\\"https://docs.python.org/3/\\\"}\"}\n\n",
        "event: response.output_item.done\ndata: {\"type\": \"response.output_item.done\", \"output_index\": 0, \"item\": {\"id\": \"fc_wf_1\", \"type\": \"function_call\", \"call_id\": \"call_wf_1\", \"name\": \"web_fetch\", \"arguments\": \"{\\\"url\\\": \\\"https://docs.python.org/3/\\\"}\"}}\n\n",
        "event: response.completed\ndata: {\"type\": \"response.completed\", \"response\": {\"id\": \"resp_2\", \"status\": \"completed\"}}\n\n",
    ]

    def line_generator():
        for frame in upstream_frames:
            for line in frame.splitlines():
                yield line

    transformed = list(transform_responses_stream(iter_sse_blocks(line_generator())))
    all_output = "\n".join(transformed)
    assert "open_page" in all_output
    assert "https://docs.python.org/3/" in all_output
    # Must ALSO emit the function_call frame so Codex CLI triggers tool execution continuation
    assert "function_call" in all_output
    assert "web_fetch" in all_output

def test_execute_tool_web_search():
    from codex.tools.discovery import execute_tool
    with patch("codex.proxy.search_provider.execute_web_search") as mock_search:
        mock_search.return_value = [
            {"title": "Test Title", "url": "https://example.com", "snippet": "Test snippet"}
        ]
        res = execute_tool("web_search", {"query": "test query"})
        assert "[Test Title](https://example.com)" in res
        assert "Test snippet" in res

def test_execute_tool_passes_engine_selection():
    from codex.tools.discovery import execute_tool
    with patch("codex.proxy.search_provider.execute_web_search") as mock_search:
        mock_search.return_value = [{"title": "Google Result", "url": "https://google.com", "snippet": "Result"}]
        res = execute_tool("web_search", {"query": "python", "engine": "google"})
        mock_search.assert_called_with("python", engine="google")
        assert "[Google Result](https://google.com)" in res

def test_execute_tool_web_fetch():
    from codex.tools.discovery import execute_tool
    with patch("codex.proxy.web_fetch.fetch_webpage_content") as mock_fetch:
        async def fake_fetch(url, max_chars=8000):
            return f"# Extracted Page for {url}"
        mock_fetch.side_effect = fake_fetch
        res = execute_tool("web_fetch", {"url": "https://example.com/api"})
        assert "# Extracted Page for https://example.com/api" in res
