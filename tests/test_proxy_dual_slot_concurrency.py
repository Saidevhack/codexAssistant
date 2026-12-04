import copy
import json
import pytest
from codex.proxy.handler import sanitize_upstream_request


def _call_sanitize(req, path="/v1/chat/completions"):
    raw_bytes = sanitize_upstream_request(
        req_json=copy.deepcopy(req),
        path=path,
        think_tag="",
        guidance="Be helpful",
        thinking_on=False,
        effort="none",
        active_model="qwen"
    )
    return json.loads(raw_bytes.decode("utf-8"))


def test_main_agent_slot_0_and_orchestrator_instructions():
    req = {
        "messages": [
            {"role": "user", "content": "How do I build a binary search tree?"}
        ]
    }
    sanitized = _call_sanitize(req)
    assert sanitized.get("id_slot") == 0
    # Should contain Lead Orchestrator identity
    sys_content = sanitized["messages"][0]["content"]
    assert "You are the Lead Orchestrator" in sys_content
    assert "search_tools" in sys_content


def test_subagent_slot_1_and_worker_instructions():
    req = {
        "id_slot": 1,
        "messages": [
            {"role": "user", "content": "Task Assignment (crawler): Inspect docs/superpowers"}
        ]
    }
    sanitized = _call_sanitize(req)
    assert sanitized.get("id_slot") == 1
    # Should contain Worker Subagent instructions, not Lead Orchestrator role
    sys_content = sanitized["messages"][0]["content"]
    assert "Custom Worker Subagent Instructions" in sys_content
    assert "You are the Lead Orchestrator" not in sys_content


def test_subagent_cue_detection_routes_to_slot_1():
    req = {
        "messages": [
            {"role": "user", "content": "Task for canonical task name /root/worker_subagent: run pytest"}
        ]
    }
    sanitized = _call_sanitize(req)
    assert sanitized.get("id_slot") == 1
    sys_content = sanitized["messages"][0]["content"]
    assert "Custom Worker Subagent Instructions" in sys_content


def test_casual_user_query_mentioning_subagent_stays_on_slot_0():
    req = {
        "messages": [
            {"role": "user", "content": "explore this project using subagent"}
        ]
    }
    sanitized = _call_sanitize(req)
    assert sanitized.get("id_slot") == 0
    sys_content = sanitized["messages"][0]["content"]
    assert "Custom Worker Subagent Instructions" not in sys_content


def test_sanitize_responses_wire_with_system_role_no_name_error():
    req = {
        "input": [
            {"role": "system", "content": "Built-in instructions"},
            {"role": "user", "content": "List files"}
        ]
    }
    sanitized = _call_sanitize(req, path="/v1/responses")
    assert "input" in sanitized or "messages" in sanitized


def test_sanitize_responses_wire_normalizes_unknown_item_types():
    req = {
        "input": [
            {"type": "message", "role": "user", "content": "Hello"},
            {"type": "item", "content": "Started /root/project_overview"},
            {"type": "custom_tool_call_output", "call_id": "call_1", "output": "ok"},
            {"type": "unknown_event", "name": "something", "arguments": "{}"},
            {"type": "pure_metadata", "status": "info"}
        ]
    }
    sanitized = _call_sanitize(req, path="/v1/responses")
    assert "input" in sanitized
    for item in sanitized["input"]:
        assert item.get("type") in ("message", "function_call", "function_call_output")


