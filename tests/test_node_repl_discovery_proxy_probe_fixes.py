"""Regression tests for node_repl, discovery, proxy, and probe fixes."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

from codex.probe import sync_config_with_live_model
from codex.proxy.handler import rewrap_history_tool_calls, sanitize_upstream_request
from codex.proxy.stream import process_tool_call_item
from codex.tools.discovery import GLOBAL_TOOL_REGISTRY, execute_tool


def test_codex_profile_node_repl_does_not_override_codex_home():
    profile_path = Path(__file__).resolve().parent.parent / "codex" / "config" / "codex_profile.toml"
    data = tomllib.loads(profile_path.read_text(encoding="utf-8"))
    node_repl_env = data.get("mcp_servers", {}).get("node_repl", {}).get("env", {})
    assert "CODEX_HOME" not in node_repl_env, (
        "node_repl.env must not hardcode CODEX_HOME to ~/.codex when runner.py sets %APPDATA%/Assistant"
    )


def test_rewrap_history_handles_namespaced_mcp_node_repl_without_cache():
    GLOBAL_TOOL_REGISTRY.register_tool_search_output_tools([
        {
            "type": "namespace",
            "name": "mcp__node_repl",
            "tools": [{"name": "node_repl", "description": "Run JS"}],
        }
    ])
    req = {
        "input": [
            {
                "type": "function_call",
                "namespace": "mcp__node_repl",
                "name": "node_repl",
                "arguments": '{"code": "1 + 1"}',
                "call_id": "call_nr_uncached",
            }
        ]
    }
    rewrap_history_tool_calls(req, raw_call_cache={})
    item = req["input"][0]
    assert item["name"] == "call_tool"
    parsed = json.loads(item["arguments"])
    assert parsed["tool_name"] == "mcp__node_repl__node_repl"
    assert parsed["arguments"] == {"code": "1 + 1"}


def test_rewrap_history_handles_chat_completions_tool_calls():
    req = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_cc_1",
                        "type": "function",
                        "function": {
                            "name": "exec_command",
                            "arguments": '{"cmd": "echo hi"}',
                        },
                    }
                ],
            }
        ]
    }
    rewrap_history_tool_calls(req, raw_call_cache={})
    tc = req["messages"][0]["tool_calls"][0]
    assert tc["function"]["name"] == "call_tool"
    parsed = json.loads(tc["function"]["arguments"])
    assert parsed["tool_name"] == "exec_command"
    assert parsed["arguments"] == {"cmd": "echo hi"}


def test_process_tool_call_item_splits_registered_non_mcp_namespace():
    GLOBAL_TOOL_REGISTRY.register_tool_search_output_tools([
        {
            "type": "namespace",
            "name": "node_repl",
            "tools": [{"name": "eval_js", "description": "Eval JS"}],
        }
    ])
    out = process_tool_call_item({
        "type": "function_call",
        "name": "call_tool",
        "call_id": "call_ns_1",
        "arguments": json.dumps({"tool_name": "node_repl__eval_js", "arguments": {"code": "2+2"}}),
    })
    assert out["namespace"] == "node_repl"
    assert out["name"] == "eval_js"


def test_sanitize_upstream_request_does_not_inject_command_key_on_exec_command():
    req = {
        "input": [
            {"role": "user", "content": "list files"},
            {
                "type": "function_call",
                "name": "exec_command",
                "call_id": "call_exec_1",
                "arguments": '{"cmd": "Get-ChildItem"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_exec_1",
                "output": "file1.py",
            },
        ]
    }
    raw = sanitize_upstream_request(
        req_json=req,
        path="/v1/responses",
        think_tag="<|think_low|>",
        guidance="brief",
        thinking_on=True,
        effort="low",
        active_model="qwen36-35b",
    )
    sanitized = json.loads(raw.decode("utf-8"))
    fc = next(i for i in sanitized["input"] if i.get("type") == "function_call")
    outer = json.loads(fc["arguments"])
    inner = outer["arguments"] if isinstance(outer["arguments"], dict) else json.loads(outer["arguments"])
    assert inner == {"cmd": "Get-ChildItem"}
    assert "command" not in inner


def test_execute_search_tools_omits_duplicate_matches_array():
    res_str = execute_tool("search_tools", {"query": "exec_command"})
    assert res_str is not None
    data = json.loads(res_str)
    assert "tools" in data
    assert "matches" not in data


def test_sync_config_with_live_model_inserts_agents_true_and_missing_context_keys(tmp_path, monkeypatch):
    cfg = tmp_path / "config.toml"
    cfg.write_text('model = "gpt-5.5"\nmodel_provider = "assistant-gpu-proxy"\n', encoding="utf-8")
    monkeypatch.setenv("CODEX_CONFIG_PATH", str(cfg))

    ok = sync_config_with_live_model("qwen36-35b", context_size=64000, reasoning_effort="low")
    assert ok is True

    parsed = tomllib.loads(cfg.read_text(encoding="utf-8"))
    assert parsed["agents"]["enabled"] is True
    assert parsed["model_context_window"] == 64000
    assert parsed["model_auto_compact_token_limit"] == int(64000 * 0.88)
