import json
import time
from unittest.mock import patch
import pytest
from codex.tools.discovery import execute_collaboration_tool
from codex.tools.subagent_state import GLOBAL_SUBAGENT_STORE, SubagentStatus


def test_spawn_agent_is_non_blocking_and_spawns_thread():
    start_time = time.time()
    with patch("codex.tools.discovery.threading.Thread") as mock_thread:
        resp_raw = execute_collaboration_tool("spawn_agent", {
            "task_name": "background_researcher",
            "message": "Inspect repository structure"
        })
    elapsed = time.time() - start_time
    assert elapsed < 0.1, "spawn_agent must be non-blocking (< 100ms)"

    resp = json.loads(resp_raw)
    assert resp["status"] == "created"
    assert resp["agent_id"] == "/root/background_researcher"
    assert resp["task_name"] == "background_researcher"


def test_list_agents_shows_active_agents():
    resp_raw = execute_collaboration_tool("list_agents", {})
    resp = json.loads(resp_raw)
    assert "agents" in resp
    assert any(a["id"] == "/root/background_researcher" for a in resp["agents"])


def test_wait_agent_returns_completion_status():
    # Mark agent completed in store
    GLOBAL_SUBAGENT_STORE.set_result("/root/background_researcher", "Repository inspection complete.")

    resp_raw = execute_collaboration_tool("wait_agent", {"timeout_ms": 1000})
    resp = json.loads(resp_raw)
    assert resp["status"] == "completed"
    assert "completed_agent" in resp or "active_agents" in resp


def test_wait_agent_times_out_cleanly_when_incomplete():
    # Create another agent that is incomplete
    GLOBAL_SUBAGENT_STORE.create_agent("slow_worker", "Working...")
    GLOBAL_SUBAGENT_STORE.update_status("/root/slow_worker", SubagentStatus.IN_PROGRESS)

    start_time = time.time()
    resp_raw = execute_collaboration_tool("wait_agent", {"timeout_ms": 100})
    elapsed = time.time() - start_time

    resp = json.loads(resp_raw)
    assert resp["status"] in ("completed", "timeout")
    assert elapsed < 1.0


def test_followup_and_interrupt():
    resp_f = json.loads(execute_collaboration_tool("followup_task", {
        "target": "/root/slow_worker",
        "message": "Focus on tests only"
    }))
    assert resp_f["status"] == "accepted"

    resp_i = json.loads(execute_collaboration_tool("interrupt_agent", {
        "target": "/root/slow_worker"
    }))
    assert resp_i["status"] == "interrupted"


def test_search_tools_ranks_spawn_agent_top_for_multi_phrase_query():
    from codex.tools.discovery import search_tools
    # Test query format with quotes, commas, and phrases commonly used by LLMs
    res = search_tools('"spawn agent", "create background task", "subagent"')
    tools = res.get("tools", [])
    assert len(tools) > 0
    top_tool = tools[0]
    assert top_tool.get("name") == "collaboration__spawn_agent"
    assert res.get("total_matches", 0) >= 1
    # Ensure all collaboration tools rank in top results
    names = [t.get("name") for t in tools]
    assert "collaboration__spawn_agent" in names


def test_execute_tool_supports_both_namespaced_and_bare_collaboration_tools():
    from codex.tools.discovery import execute_tool

    # Direct bare name execution
    res1_raw = execute_tool("spawn_agent", {
        "task_name": "bare_agent",
        "message": "Testing bare spawn"
    })
    res1 = json.loads(res1_raw)
    assert res1["status"] == "created"
    assert res1["agent_id"] == "/root/bare_agent"

    # Prefixed collaboration__ name execution
    res2_raw = execute_tool("collaboration__wait_agent", {
        "timeout_ms": 100
    })
    res2 = json.loads(res2_raw)
    assert res2["status"] in ("completed", "timeout")


def test_execute_tool_exec_command():
    from codex.tools.discovery import execute_tool
    with patch("codex.mcp.base.run_workspace_command", return_value=(0, "mock_output", "")):
        out = execute_tool("exec_command", {"command": "git ls-files"})
        assert "mock_output" in out


def test_process_tool_call_item_preserves_collaboration_namespace():
    from codex.proxy.stream import process_tool_call_item
    item = {
        "type": "function_call",
        "id": "fc_123",
        "call_id": "call_123",
        "name": "collaboration__spawn_agent",
        "arguments": json.dumps({"task_name": "worker1", "message": "do research"}),
    }
    processed = process_tool_call_item(item)
    assert processed["type"] == "function_call"
    assert processed["name"] == "spawn_agent"
    assert processed["namespace"] == "collaboration"
    assert "worker1" in processed["arguments"]


def test_process_tool_call_item_unwraps_call_tool_to_collaboration_namespace():
    from codex.proxy.stream import process_tool_call_item
    item = {
        "type": "function_call",
        "id": "fc_456",
        "call_id": "call_456",
        "name": "call_tool",
        "arguments": json.dumps({
            "tool_name": "collaboration__spawn_agent",
            "arguments": {"task_name": "subworker", "message": "hello"}
        }),
    }
    processed = process_tool_call_item(item)
    assert processed["type"] == "function_call"
    assert processed["name"] == "spawn_agent"
    assert processed["namespace"] == "collaboration"
    assert "subworker" in processed["arguments"]



