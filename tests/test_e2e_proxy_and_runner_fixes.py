"""
End-to-end regression tests for local proxy, runner, MCP pooling, and tool-interception fixes.
"""
from __future__ import annotations

import json
import socket
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def test_free_port_skips_powershell_when_port_is_free():
    """free_port should check socket availability in Python and avoid spawning PowerShell when free."""
    from codex.runner import free_port

    # Pick an ephemeral free port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_p = s.getsockname()[1]

    with patch("codex.runner.subprocess.run") as mock_run:
        free_port(free_p)
        mock_run.assert_not_called()


def test_cleanup_stale_daemons_skips_powershell_when_no_pid_files(tmp_path):
    """cleanup_stale_daemons should not spawn slow PowerShell Get-CimInstance when no daemon files exist."""
    from codex.runner import cleanup_stale_daemons

    with patch("codex.runner.get_appdata_dir", return_value=tmp_path), \
         patch("codex.runner.subprocess.run") as mock_run:
        cleanup_stale_daemons()
        mock_run.assert_not_called()


def test_sanitize_upstream_request_does_not_reexecute_normal_output_with_error_substring():
    """
    A normal tool output containing words like 'not supported' or 'error=' in content
    must NOT be misclassified as an unsupported-tool error or re-executed.
    """
    from codex.proxy.handler import sanitize_upstream_request, INTERCEPTED_TOOL_CACHE

    INTERCEPTED_TOOL_CACHE.clear()
    normal_output = "Webpage content: Legacy browser is not supported. Query param error=none."
    req = {
        "model": "qwen36-35b",
        "input": [
            {"type": "message", "role": "user", "content": "read page"},
            {"type": "function_call", "id": "fc_99", "call_id": "call_99", "name": "web_fetch", "arguments": '{"url": "https://example.com"}'},
            {"type": "function_call_output", "call_id": "call_99", "output": normal_output},
        ],
    }

    with patch("codex.tools.discovery.execute_tool") as mock_exec:
        out_bytes = sanitize_upstream_request(
            req_json=req,
            path="/v1/responses",
            think_tag="<|think_low|>",
            guidance="Be concise",
            thinking_on=False,
            effort="low",
            active_model="qwen36-35b",
            remote_base="https://example.com",
            auth_key="test-key",
        )
        mock_exec.assert_not_called()

    data = json.loads(out_bytes.decode("utf-8"))
    fco = [i for i in data["input"] if i.get("type") == "function_call_output"][0]
    assert fco["output"] == normal_output

    # Top-level tools MUST remain fixed to search_tools and call_tool
    tool_names = [t.get("name") or t.get("function", {}).get("name") for t in data.get("tools", [])]
    assert tool_names == ["search_tools", "call_tool"]


def test_sanitize_upstream_request_intercepts_actual_unsupported_call_and_keeps_gateway_tools():
    """
    An actual 'error=unsupported call: ...' output is intercepted and replaced,
    while top-level tools stay fixed to ['search_tools', 'call_tool'].
    """
    from codex.proxy.handler import sanitize_upstream_request, INTERCEPTED_TOOL_CACHE

    INTERCEPTED_TOOL_CACHE.clear()
    req = {
        "model": "qwen36-35b",
        "input": [
            {"type": "message", "role": "user", "content": "what time is it?"},
            {"type": "function_call", "id": "fc_time", "call_id": "call_time_1", "name": "call_tool", "arguments": '{"tool_name": "clock__curr_time", "arguments": {}}'},
            {"type": "function_call_output", "call_id": "call_time_1", "output": "error=unsupported call: clock__curr_time"},
        ],
    }

    out_bytes = sanitize_upstream_request(
        req_json=req,
        path="/v1/responses",
        think_tag="<|think_low|>",
        guidance="Be concise",
        thinking_on=False,
        effort="low",
        active_model="qwen36-35b",
        remote_base="https://example.com",
        auth_key="test-key",
    )
    data = json.loads(out_bytes.decode("utf-8"))
    fco = [i for i in data["input"] if i.get("type") == "function_call_output"][0]
    assert "UTC" in fco["output"]
    assert "error=unsupported call" not in fco["output"]

    tool_names = [t.get("name") or t.get("function", {}).get("name") for t in data.get("tools", [])]
    assert tool_names == ["search_tools", "call_tool"]


def test_mcp_call_remote_gpu_slot_stops_immediately_on_401():
    """call_remote_gpu_slot should not retry all 3 slots on 401/400 client errors."""
    from codex.mcp.base import call_remote_gpu_slot

    mock_resp = MagicMock()
    mock_resp.status = 401
    mock_resp.data = b'{"error": "unauthorized"}'

    with patch("codex.mcp.base.get_tunnel_endpoint", return_value="https://example.trycloudflare.com"), \
         patch("codex.mcp.base.get_worker_auth_key", return_value="bad-key"), \
         patch("codex.mcp.base._MCP_HTTP_POOL.request", return_value=mock_resp) as mock_req:
        ok, msg = call_remote_gpu_slot("sys", "hi", timeout=5.0)
        assert ok is False
        assert "401" in msg
        assert mock_req.call_count == 1


def test_stream_web_search_emits_in_progress_before_blocking_search():
    """
    During SSE streaming, web_search should emit 'in_progress' BEFORE execute_web_search runs
    so the Codex CLI TUI immediately displays the searching indicator.
    """
    from codex.proxy.stream import transform_responses_stream

    events_order = []

    def fake_search(query, engine="auto"):
        events_order.append("execute_web_search")
        return [{"title": "Example", "url": "https://example.com", "snippet": "Test"}]

    blocks = [
        ("response.created", {"type": "response.created", "response": {"id": "r1"}}, ""),
        (
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_ws_1",
                    "call_id": "call_ws_1",
                    "name": "web_search",
                    "arguments": '{"query": "python 3.13"}',
                },
            },
            "",
        ),
        ("response.completed", {"type": "response.completed", "response": {"id": "r1", "output": []}}, ""),
    ]

    with patch("codex.proxy.search_provider.execute_web_search", side_effect=fake_search):
        gen = transform_responses_stream(iter(blocks), show_thinking=False)
        for frame in gen:
            if '"in_progress"' in frame:
                events_order.append("in_progress_emitted")
            elif '"completed"' in frame and '"web_search_call"' in frame:
                events_order.append("completed_emitted")

    assert events_order.index("in_progress_emitted") < events_order.index("execute_web_search")
    assert events_order.index("execute_web_search") < events_order.index("completed_emitted")


def test_resolve_vision_projector_matches_mmproj_source_slug(tmp_path):
    """
    When Kaggle mounts the mmproj dataset as e.g. qwen36-35b-mmproj/mmproj-F16.gguf,
    resolve_vision_projector should match it via mmproj_source slug rather than dropping to text-only.
    """
    from kaggle.config.model_config.catalog import get_qwen36_35b
    from kaggle.deploy_notebook.modules.model_resolver import resolve_vision_projector

    model_dir = tmp_path / "qwen36-35b-a3b-q4km"
    model_dir.mkdir()
    model_file = model_dir / "Qwen3.6-35B-A3B-Q4_K_M.gguf"
    model_file.write_bytes(b"GGUF")

    mmproj_dir = tmp_path / "qwen36-35b-mmproj"
    mmproj_dir.mkdir()
    mmproj_file = mmproj_dir / "mmproj-F16.gguf"
    mmproj_file.write_bytes(b"GGUF")

    profile = get_qwen36_35b(slots=1)
    ok, matched_path, msg = resolve_vision_projector(profile, model_file, search_root=tmp_path)
    assert ok is True, f"Expected mmproj match, got: {msg}"
    assert matched_path == mmproj_file.resolve()


def test_deployer_phase_6_2_fills_actual_max_queue():
    """
    Phase 6.2 in deployer.py must fill GLOBAL_SCHEDULER._max_queue and each queued worker
    must release its own slot immediately upon acquiring so no slot is leaked for Phase 6.3+.
    """
    from pathlib import Path
    deployer_src = (Path(__file__).resolve().parent.parent / "kaggle" / "deploy_notebook" / "deployer.py").read_text(encoding="utf-8")
    assert "GLOBAL_SCHEDULER._max_queue" in deployer_src

    # Simulate the exact Phase 6.2 sequence against a real SingleSlotScheduler
    import threading, time
    from kaggle.deploy_notebook.modules.auth_gateway import SingleSlotScheduler

    sched = SingleSlotScheduler(max_queue=4, queue_timeout=5.0, total_slots=2)
    ok1, _ = sched.acquire("holder")
    assert ok1 is True

    results = []
    threads = []

    def worker(i):
        rid = f"q-{i}"
        ok, reason = sched.acquire(rid)
        results.append((i, ok, reason))
        if ok:
            sched.release(rid)

    for i in range(sched._max_queue):
        t = threading.Thread(target=worker, args=(i,))
        t.start()
        threads.append(t)
    time.sleep(0.1)

    ok_over, reason_over = sched.acquire("overflow")
    assert ok_over is False and reason_over == "QUEUE_FULL"

    sched.release("holder")
    for t in threads:
        t.join(timeout=2.0)

    assert len(results) == 4
    assert all(ok for _, ok, _ in results)
    # Verify scheduler is completely idle afterwards (no leaked active slot)
    ok_after, _ = sched.acquire("post-test")
    assert ok_after is True
    sched.release("post-test")


def test_search_tools_excludes_phantom_complete_schema_tools():
    """
    search_tools must only expose working core coding tools (codex_core_coding_tools_schema.json)
    and registered MCP tools—never unimplemented phantom tools like web__run or functions__exec.
    """
    from codex.tools.discovery import search_tools

    res = search_tools("web search")
    names = [t.get("name") for t in res["tools"]]
    assert "web_search" in names
    assert "web_fetch" in names
    assert "web__run" not in names
    assert "functions__exec" not in names


def test_search_tools_discovers_gmail_and_core_tools():
    """search_tools should cleanly surface registered MCP tools (e.g. Gmail) and core coding tools."""
    from codex.tools.discovery import search_tools

    gmail_names = [t.get("name") for t in search_tools("gmail")["tools"]]
    assert "gmail_search_messages" in gmail_names

    exec_names = [t.get("name") for t in search_tools("exec_command")["tools"]]
    assert "exec_command" in exec_names


@pytest.mark.skip(reason="normalize_patch_text bypassed per user instruction")
def test_normalize_patch_text_strips_unified_diff_line_numbers():
    """
    Codex CLI's apply_patch parser treats text after '@@ ' as a literal context string to search for.
    Unified-diff line numbers like '@@ -3,2 +3,2 @@' must be normalized to '@@' (or '@@ <fn>').
    """
    from codex.proxy.stream import normalize_patch_text

    patch = (
        "*** Begin Patch\n"
        "*** Update File: 01_EXAM_DETAILS.md\n"
        "@@ -3,2 +3,2 @@\n"
        " ## Official Information\n"
        "-- **Exam Date:** [To be extracted from Gmail]\n"
        "+- **Exam Date:** 29 Nov\n"
        "*** End Patch\n"
    )
    normalized = normalize_patch_text(patch)
    assert "@@ -3,2 +3,2 @@" not in normalized
    assert "\n@@\n" in normalized

    patch_with_ctx = (
        "*** Begin Patch\n"
        "*** Update File: app.py\n"
        "@@ -10,4 +10,4 @@ def main():\n"
        "     pass\n"
        "*** End Patch\n"
    )
    norm_ctx = normalize_patch_text(patch_with_ctx)
    assert "@@ def main():" in norm_ctx

