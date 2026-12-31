"""Tests for request tool normalization."""

from __future__ import annotations

import orjson

from src.domain.tool_normalizer import normalize_tools_payload, normalize_tools_with_map


def test_unwraps_only_request_user_input_and_drops_unsupported_tools() -> None:
    """Verify `message_user.request_user_input` is unwrapped and others are dropped."""
    payload = {
        "model": "muse-glimmer-1.5",
        "tools": [
            {"type": "function", "name": "exec_command"},
            {
                "type": "namespace",
                "name": "message_user",
                "tools": [{"type": "function", "name": "request_user_input"}],
            },
            {
                "type": "namespace",
                "name": "multi_agent_v1",
                "tools": [{"type": "function", "name": "spawn_agent"}],
            },
            {"type": "web_search"},
        ],
    }

    result = orjson.loads(normalize_tools_payload(orjson.dumps(payload)))
    names = [t["name"] for t in result["tools"]]
    assert names == ["exec_command", "request_user_input"]


def test_converts_custom_apply_patch_to_function_tool() -> None:
    """Verify `custom | apply_patch` is converted into a standard `function` tool."""
    payload = {
        "model": "muse-glimmer-1.5",
        "tools": [
            {"type": "function", "name": "exec_command"},
            {"type": "custom", "name": "apply_patch", "format": {"type": "grammar"}},
        ],
    }

    result = orjson.loads(normalize_tools_payload(orjson.dumps(payload)))
    apply_patch = result["tools"][1]
    assert apply_patch["type"] == "function"
    assert apply_patch["name"] == "apply_patch"
    assert "patch" in apply_patch["parameters"]["properties"]


def test_fast_path_returns_original_bytes_when_no_tools() -> None:
    """Verify requests without `tools` are returned untouched."""
    raw = b'{"model":"muse-glimmer-1.5","input":"hi"}'
    assert normalize_tools_payload(raw) is raw


def test_converts_custom_tool_call_history_items_for_llama_server() -> None:
    """Verify `custom_tool_call` and `custom_tool_call_output` become `function_call*`."""
    payload = {
        "model": "muse-glimmer-1.5",
        "input": [
            {
                "type": "custom_tool_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "apply_patch",
                "input": "*** Begin Patch\n*** Add File: a.txt\n+hi\n*** End Patch",
            },
            {
                "type": "custom_tool_call_output",
                "id": "fco_1",
                "call_id": "call_1",
                "output": "Success",
            },
        ],
    }

    result = orjson.loads(normalize_tools_payload(orjson.dumps(payload)))
    assert result["input"][0]["type"] == "function_call"
    assert orjson.loads(result["input"][0]["arguments"]) == {
        "patch": "*** Begin Patch\n*** Add File: a.txt\n+hi\n*** End Patch"
    }
    assert result["input"][1]["type"] == "function_call_output"
    assert result["input"][1]["output"] == "Success"


def test_json_schema_conflict_strips_tools_for_metadata_and_keeps_for_coding() -> None:
    """Verify metadata requests drop `tools`, while multi-tool turns drop `text.format`."""
    meta_payload = {
        "model": "muse-glimmer-1.5",
        "tools": [{"type": "custom", "name": "apply_patch"}],
        "text": {"format": {"type": "json_schema", "name": "codex_output_schema"}},
    }
    meta_out = orjson.loads(normalize_tools_payload(orjson.dumps(meta_payload)))
    assert "tools" not in meta_out
    assert meta_out["text"]["format"]["type"] == "json_schema"

    coding_payload = {
        "model": "muse-glimmer-1.5",
        "tools": [
            {"type": "function", "name": "exec_command"},
            {"type": "custom", "name": "apply_patch"},
        ],
        "text": {"format": {"type": "json_schema", "name": "codex_output_schema"}},
    }
    coding_out = orjson.loads(normalize_tools_payload(orjson.dumps(coding_payload)))
    assert len(coding_out["tools"]) == 2
    assert "format" not in coding_out["text"]


def test_converts_tool_search_to_function_and_defers_apps_upfront() -> None:
    """Verify `tool_search` becomes a function tool and app namespaces are deferred."""
    payload = {
        "model": "muse-glimmer-1.5",
        "tools": [
            {"type": "function", "name": "exec_command"},
            {"type": "tool_search"},
            {
                "type": "namespace",
                "name": "message_user",
                "tools": [{"type": "function", "name": "request_user_input"}],
            },
            {
                "type": "namespace",
                "name": "mcp__codex_apps__gmail",
                "tools": [{"type": "function", "name": "send_email"}],
            },
            {
                "type": "namespace",
                "name": "mcp__codex_apps__tavily",
                "tools": [{"type": "function", "name": "search"}],
            },
        ],
    }

    result = orjson.loads(normalize_tools_payload(orjson.dumps(payload)))
    names = [t["name"] for t in result["tools"]]
    assert names == ["exec_command", "tool_search", "call_dynamic_tool", "request_user_input"]
    ts_tool = result["tools"][1]
    assert ts_tool["type"] == "function"
    assert "query" in ts_tool["parameters"]["properties"]
    disp_tool = result["tools"][2]
    assert disp_tool["type"] == "function"
    assert {"name", "arguments"} <= set(disp_tool["parameters"]["properties"])


def test_extracts_flattens_and_injects_tool_search_output_tools() -> None:
    """Verify `tool_search_output` tools are flattened into `tools` and history is compacted."""
    payload = {
        "model": "muse-glimmer-1.5",
        "tools": [
            {"type": "function", "name": "exec_command"},
            {"type": "tool_search"},
        ],
        "input": [
            {
                "type": "tool_search_call",
                "id": "ts_1",
                "call_id": "call_ts_1",
                "arguments": {"query": "gmail send"},
            },
            {
                "type": "tool_search_output",
                "execution": "client",
                "call_id": "call_ts_1",
                "status": "completed",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "mcp__codex_apps__gmail",
                        "tools": [{"type": "function", "name": "send_email"}],
                    },
                    {
                        "type": "namespace",
                        "name": "mcp__codex_apps__github",
                        "tools": [{"type": "function", "name": "list_issues"}],
                    },
                    {"type": "function", "name": "exec_command"},
                ],
            },
        ],
    }

    raw_out, ns_map = normalize_tools_with_map(orjson.dumps(payload))
    result = orjson.loads(raw_out)

    # History converted cleanly for llama-server without duplicating schemas or `execution`.
    assert result["input"][0]["type"] == "function_call"
    assert result["input"][0]["name"] == "tool_search"
    assert orjson.loads(result["input"][0]["arguments"]) == {"query": "gmail send"}

    assert result["input"][1]["type"] == "function_call_output"
    assert "execution" not in result["input"][1]
    assert "tools" not in result["input"][1]
    assert "call_dynamic_tool" in result["input"][1]["output"]
    assert "mcp__codex_apps__gmail_send_email" in result["input"][1]["output"]
    assert "mcp__codex_apps__github_list_issues" in result["input"][1]["output"]

    # Top-level `tools` stays frozen so llama-server's KV cache prefix never resets.
    names = [t["name"] for t in result["tools"]]
    assert names == ["exec_command", "tool_search", "call_dynamic_tool"]
    assert ns_map["mcp__codex_apps__gmail_send_email"] == ("mcp__codex_apps__gmail", "send_email")
    assert ns_map["mcp__codex_apps__github_list_issues"] == (
        "mcp__codex_apps__github",
        "list_issues",
    )


def test_wraps_past_namespaced_function_calls_into_call_dynamic_tool() -> None:
    """Verify past namespaced app calls in history are wrapped in `call_dynamic_tool`."""
    payload = {
        "model": "muse-glimmer-1.5",
        "input": [
            {
                "type": "function_call",
                "id": "fc_g1",
                "call_id": "call_g1",
                "namespace": "mcp__codex_apps__gmail",
                "name": "send_email",
                "arguments": '{"to":"a@b.com","subject":"Hi"}',
            }
        ],
    }

    result = orjson.loads(normalize_tools_payload(orjson.dumps(payload)))
    item = result["input"][0]
    assert item["type"] == "function_call"
    assert item["name"] == "call_dynamic_tool"
    assert "namespace" not in item
    args = orjson.loads(item["arguments"])
    assert args == {
        "name": "mcp__codex_apps__gmail_send_email",
        "arguments": {"to": "a@b.com", "subject": "Hi"},
    }


def test_deduplicates_repeated_tool_search_outputs_and_wraps_unnamespaced_calls() -> None:
    """Verify duplicate dynamic schemas are skipped and flat dynamic calls are wrapped."""
    payload = {
        "model": "muse-glimmer-1.5",
        "input": [
            {
                "type": "tool_search_output",
                "call_id": "c1",
                "tools": [{"type": "function", "name": "flat_tool", "description": "desc"}],
            },
            {
                "type": "tool_search_output",
                "call_id": "c2",
                "tools": [{"type": "function", "name": "flat_tool", "description": "desc"}],
            },
            {
                "type": "function_call",
                "id": "fc_flat",
                "call_id": "call_flat",
                "name": "flat_tool",
                "arguments": '{"x":1}',
            },
        ],
    }

    result = orjson.loads(normalize_tools_payload(orjson.dumps(payload)))
    assert "Loaded tools" in result["input"][0]["output"]
    assert "Already loaded: flat_tool" in result["input"][1]["output"]
    assert "Loaded tools" not in result["input"][1]["output"]
    assert result["input"][2]["name"] == "call_dynamic_tool"
    assert orjson.loads(result["input"][2]["arguments"]) == {
        "name": "flat_tool",
        "arguments": {"x": 1},
    }


def test_write_stdin_number_params_converted_to_integer() -> None:
    """Verify `write_stdin` integer-typed fields are rewritten from `number` to `integer`."""
    payload = {
        "model": "muse-glimmer-1.5",
        "tools": [
            {
                "type": "function",
                "name": "write_stdin",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chars": {"type": "string"},
                        "session_id": {"type": "number"},
                        "yield_time_ms": {"type": "number"},
                        "max_output_tokens": {"type": "number"},
                    },
                    "required": ["session_id"],
                },
            }
        ],
    }

    result = orjson.loads(normalize_tools_payload(orjson.dumps(payload)))
    props = result["tools"][0]["parameters"]["properties"]
    assert props["chars"]["type"] == "string"
    assert props["session_id"]["type"] == "integer"
    assert props["yield_time_ms"]["type"] == "integer"
    assert props["max_output_tokens"]["type"] == "integer"


def test_compaction_preserves_cached_frozen_tools_with_tool_choice_none() -> None:
    """Verify compaction requests reuse the last frozen tools with `tool_choice: 'none'`."""
    session_id = "test-compaction-kv-preserve"
    normal_payload = {
        "model": "muse-glimmer-1.5",
        "prompt_cache_key": session_id,
        "tools": [
            {"type": "function", "name": "exec_command"},
            {"type": "tool_search"},
        ],
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
    }
    first_out = orjson.loads(normalize_tools_payload(orjson.dumps(normal_payload)))
    expected_names = [t["name"] for t in first_out["tools"]]

    compaction_payload = {
        "model": "muse-glimmer-1.5",
        "prompt_cache_key": session_id,
        "tools": [],
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary.",
                    }
                ],
            }
        ],
    }
    comp_out = orjson.loads(normalize_tools_payload(orjson.dumps(compaction_payload)))
    assert [t["name"] for t in comp_out["tools"]] == expected_names
    assert comp_out["tool_choice"] == "none"


def test_converts_orphan_function_call_output_without_call_id_to_developer_message() -> None:
    """Verify synthetic `function_call_output` items lacking `call_id` become `developer` messages."""
    payload = {
        "model": "muse-glimmer-1.5",
        "input": [
            {
                "type": "function_call_output",
                "id": "fco_ctx",
                "name": "mcp_app_context",
                "namespace": "agent",
                "output": '{"sessionId":"s1","context":null}',
            },
            {
                "type": "function_call_output",
                "id": "fco_real",
                "call_id": "call_123",
                "output": "ok",
            },
        ],
    }

    result = orjson.loads(normalize_tools_payload(orjson.dumps(payload)))
    orphan, real = result["input"]
    assert orphan["type"] == "message"
    assert orphan["role"] == "developer"
    assert "[agent.mcp_app_context]" in orphan["content"][0]["text"]
    assert '"sessionId":"s1"' in orphan["content"][0]["text"]
    assert real["type"] == "function_call_output"
    assert real["call_id"] == "call_123"

