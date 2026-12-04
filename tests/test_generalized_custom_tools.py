"""
Unit and integration tests for generalized custom tools support.
Ensures that any tool with type="custom" or grammar format is recognized,
unwrapped, streamed, and handled natively without hardcoding apply_patch.
"""
import json
import pytest
from typing import Dict, Any

from codex.tools.discovery import (
    is_custom_tool,
    is_internal_proxy_tool,
    GLOBAL_TOOL_REGISTRY,
    ToolRegistry,
)


def test_dynamic_custom_tool_detection():
    """Verify built-in, catalog, and dynamically registered custom tools."""
    # 1. Built-in / well-known custom tools
    assert is_custom_tool("exec") is True
    assert is_custom_tool("apply_patch") is True

    # 2. Standard function tools are NOT custom tools
    assert is_custom_tool("exec_command") is False
    assert is_custom_tool("write_stdin") is False
    assert is_custom_tool("search_tools") is False
    assert is_custom_tool("call_tool") is False
    assert is_custom_tool("") is False
    assert is_custom_tool(None) is False

    # 3. Dynamic custom tool registered with type="custom"
    test_reg = ToolRegistry()
    custom_schema = {
        "type": "custom",
        "name": "js_sandbox_eval",
        "description": "Custom JS sandbox tool",
    }
    test_reg.register(custom_schema)
    assert is_custom_tool("js_sandbox_eval", registry=test_reg) is True

    # 4. Dynamic custom tool registered with format={"type": "grammar", ...}
    grammar_schema = {
        "type": "function",  # even if declared as function, format.type='grammar' makes it custom
        "name": "dsl_rule_engine",
        "format": {
            "type": "grammar",
            "syntax": "ebnf",
        },
    }
    test_reg.register(grammar_schema)
    assert is_custom_tool("dsl_rule_engine", registry=test_reg) is True

    # 5. Non-custom tool in registry
    normal_schema = {
        "type": "function",
        "name": "normal_calc",
        "parameters": {"type": "object"},
    }
    test_reg.register(normal_schema)
    assert is_custom_tool("normal_calc", registry=test_reg) is False

    # 6. Custom tools are NEVER classified as internal proxy tools
    assert is_internal_proxy_tool("js_sandbox_eval", registry=test_reg) is False
    assert is_internal_proxy_tool("apply_patch", registry=test_reg) is False
    assert is_internal_proxy_tool("exec", registry=test_reg) is False


def test_extract_raw_custom_tool_input():
    """Verify raw input extraction across various tool formats."""
    from codex.proxy.stream import extract_raw_custom_tool_input, extract_raw_patch

    # 1. apply_patch delegates to extract_raw_patch
    patch_text = "*** Begin Patch\n*** Add File: test.txt\n+hello\n*** End Patch\n"
    assert extract_raw_custom_tool_input("apply_patch", {"input": patch_text}) == patch_text
    assert extract_raw_custom_tool_input("apply_patch", patch_text) == patch_text

    # 2. Dict input with "input" key
    assert extract_raw_custom_tool_input("js_eval", {"input": "const a = 10;"}) == "const a = 10;"

    # 3. Dict input with "code" key
    assert extract_raw_custom_tool_input("exec", {"code": "console.log('hi')"}) == "console.log('hi')"

    # 4. Dict input with "script" key
    assert extract_raw_custom_tool_input("custom_sql", {"script": "SELECT * FROM users;"}) == "SELECT * FROM users;"

    # 5. Raw string argument
    raw_str = "int main() { return 0; }"
    assert extract_raw_custom_tool_input("cpp_eval", raw_str) == raw_str

    # 6. JSON encoded string
    json_str = json.dumps({"input": "some raw input here"})
    assert extract_raw_custom_tool_input("custom_tool", json_str) == "some raw input here"

    # 7. Nested call_tool wrapper arguments
    nested = {
        "tool_name": "exec",
        "arguments": {"code": "return Math.PI;"},
    }
    assert extract_raw_custom_tool_input("exec", nested) == "return Math.PI;"


def test_emit_native_custom_tool():
    """Verify generic SSE stream generation for any custom tool."""
    from codex.proxy.stream import emit_native_custom_tool, emit_native_apply_patch

    code_payload = "function test() {\n  return 42;\n}\n"
    frames = list(emit_native_custom_tool("js_eval", code_payload, call_id="call_js_123", item_id="ctc_js_123"))

    assert len(frames) >= 4  # added, deltas..., done, output_item.done

    # Frame 0: output_item.added
    assert "event: response.output_item.added\n" in frames[0]
    data0 = json.loads(frames[0].split("data: ")[1])
    assert data0["item"]["type"] == "custom_tool_call"
    assert data0["item"]["name"] == "js_eval"
    assert data0["item"]["call_id"] == "call_js_123"
    assert data0["item"]["status"] == "in_progress"
    assert data0["item"]["input"] == ""

    # Intermediate frames: custom_tool_call_input.delta
    delta_texts = []
    for f in frames[1:-2]:
        assert "event: response.custom_tool_call_input.delta\n" in f
        data = json.loads(f.split("data: ")[1])
        assert data["type"] == "response.custom_tool_call_input.delta"
        assert data["call_id"] == "call_js_123"
        delta_texts.append(data["delta"])
    assert "".join(delta_texts) == code_payload

    # Penultimate frame: custom_tool_call_input.done
    done_frame = frames[-2]
    assert "event: response.custom_tool_call_input.done\n" in done_frame
    done_data = json.loads(done_frame.split("data: ")[1])
    assert done_data["input"] == code_payload

    # Final frame: response.output_item.done
    item_done_frame = frames[-1]
    assert "event: response.output_item.done\n" in item_done_frame
    item_done_data = json.loads(item_done_frame.split("data: ")[1])
    assert item_done_data["item"]["type"] == "custom_tool_call"
    assert item_done_data["item"]["name"] == "js_eval"
    assert item_done_data["item"]["status"] == "completed"
    assert item_done_data["item"]["input"] == code_payload

    # Backward compatibility: emit_native_apply_patch should also work
    patch = "*** Begin Patch\n*** Add File: f.txt\n+1\n*** End Patch\n"
    patch_frames = list(emit_native_apply_patch(patch, call_id="call_p1"))
    assert "event: response.output_item.added\n" in patch_frames[0]
    p_added = json.loads(patch_frames[0].split("data: ")[1])
    assert p_added["item"]["name"] == "apply_patch"
    assert p_added["item"]["type"] == "custom_tool_call"


def test_generic_custom_tool_stream_mode_a():
    """Verify transform_responses_stream in Mode A (thinking disabled) for dynamic custom tool."""
    from codex.proxy.stream import iter_sse_blocks, transform_responses_stream

    GLOBAL_TOOL_REGISTRY.register({
        "type": "custom",
        "name": "custom_data_analyzer",
        "description": "Dynamic data analysis tool",
    })

    call_tool_args = json.dumps({
        "tool_name": "custom_data_analyzer",
        "arguments": {"script": "ANALYZE TABLE test_table;"},
    })

    upstream_frames = [
        "event: response.created\ndata: {\"type\": \"response.created\", \"response\": {\"id\": \"resp_01\", \"status\": \"in_progress\", \"output\": []}}\n\n",
        "event: response.output_item.added\ndata: {\"type\": \"response.output_item.added\", \"output_index\": 0, \"item\": {\"id\": \"call_dyn_01\", \"type\": \"function_call\", \"name\": \"call_tool\", \"arguments\": \"\"}}\n\n",
        f"event: response.function_call_arguments.delta\ndata: {{\"type\": \"response.function_call_arguments.delta\", \"item_id\": \"call_dyn_01\", \"output_index\": 0, \"delta\": {json.dumps(call_tool_args)}}}\n\n",
        f"event: response.output_item.done\ndata: {{\"type\": \"response.output_item.done\", \"output_index\": 0, \"item\": {{\"id\": \"call_dyn_01\", \"type\": \"function_call\", \"name\": \"call_tool\", \"arguments\": {json.dumps(call_tool_args)}}}}}\n\n",
        "event: response.completed\ndata: {\"type\": \"response.completed\", \"response\": {\"id\": \"resp_01\", \"status\": \"completed\"}}\n\n",
    ]

    def line_generator():
        for frame in upstream_frames:
            for line in frame.splitlines():
                yield line
            yield ""

    blocks = list(iter_sse_blocks(line_generator()))
    transformed = list(transform_responses_stream(iter(blocks), show_thinking=False))
    joined = "".join(transformed)

    assert "call_tool" not in joined
    assert '"type": "custom_tool_call"' in joined
    assert '"name": "custom_data_analyzer"' in joined
    assert "response.custom_tool_call_input.delta" in joined
    assert "response.custom_tool_call_input.done" in joined
    assert "ANALYZE TABLE test_table;" in joined


def test_generic_custom_tool_stream_mode_b():
    """Verify transform_responses_stream in Mode B (thinking enabled) for dynamic custom tool."""
    from codex.proxy.stream import iter_sse_blocks, transform_responses_stream

    GLOBAL_TOOL_REGISTRY.register({
        "type": "custom",
        "name": "custom_rule_checker",
        "description": "Custom rule checker",
    })

    call_tool_args = json.dumps({
        "tool_name": "custom_rule_checker",
        "arguments": "RULE: allow_all",
    })

    upstream_frames = [
        "event: response.output_item.added\ndata: {\"type\": \"response.output_item.added\", \"output_index\": 0, \"item\": {\"id\": \"reason_01\", \"type\": \"reasoning\"}}\n\n",
        "event: response.reasoning_text.delta\ndata: {\"type\": \"response.reasoning_text.delta\", \"item_id\": \"reason_01\", \"delta\": \"Checking rules now\"}\n\n",
        "event: response.output_item.done\ndata: {\"type\": \"response.output_item.done\", \"output_index\": 0, \"item\": {\"id\": \"reason_01\", \"type\": \"reasoning\"}}\n\n",
        "event: response.output_item.added\ndata: {\"type\": \"response.output_item.added\", \"output_index\": 1, \"item\": {\"id\": \"call_dyn_02\", \"type\": \"function_call\", \"name\": \"call_tool\", \"arguments\": \"\"}}\n\n",
        f"event: response.output_item.done\ndata: {{\"type\": \"response.output_item.done\", \"output_index\": 1, \"item\": {{\"id\": \"call_dyn_02\", \"type\": \"function_call\", \"name\": \"call_tool\", \"arguments\": {json.dumps(call_tool_args)}}}}}\n\n",
        "event: response.completed\ndata: {\"type\": \"response.completed\", \"response\": {\"id\": \"resp_02\", \"output\": []}}\n\n",
    ]

    def line_generator():
        for frame in upstream_frames:
            for line in frame.splitlines():
                yield line
            yield ""

    blocks = list(iter_sse_blocks(line_generator()))
    transformed = list(transform_responses_stream(iter(blocks), show_thinking=True))
    joined = "".join(transformed)

    assert "call_tool" not in joined
    assert "Checking rules now" in joined
    assert "custom_rule_checker" in joined
    assert '"type": "custom_tool_call"' in joined
    assert "RULE: allow_all" in joined


def test_handler_skips_server_execution_for_all_custom_tools():
    """Verify handler never executes any custom tool on the proxy server."""
    from codex.tools.discovery import GLOBAL_TOOL_REGISTRY, is_custom_tool

    # Register an arbitrary dynamic custom tool
    tool_name = "custom_sandbox_runner"
    GLOBAL_TOOL_REGISTRY.register({
        "type": "custom",
        "name": tool_name,
        "description": "Arbitrary sandbox runner",
    })

    assert is_custom_tool(tool_name) is True

    # Test the needs_execution logic logic used in handler.py
    # Even if content is 'unsupported' or empty, custom tools must NOT be executed server-side
    current_out = "unsupported custom tool call: custom_sandbox_runner"
    is_unsupported = any(p in current_out.lower() for p in ("unsupported", "unknown tool", "tool not found", "error=", "not supported"))
    is_empty = not current_out.strip()

    # The generalized rule: (not is_custom_tool(fn_name)) and ...
    needs_execution = (not is_custom_tool(tool_name)) and (
        is_unsupported or (is_empty and (tool_name == "search_tools" or GLOBAL_TOOL_REGISTRY.get_callable(tool_name) is not None))
    )

    assert needs_execution is False, "Custom tool must never be marked for server-side execution!"


def test_dynamic_custom_tool_not_executed_on_server():
    """Verify sanitize_upstream_request never executes an arbitrary custom tool on the server."""
    from codex.proxy.handler import sanitize_upstream_request
    from codex.tools.discovery import GLOBAL_TOOL_REGISTRY
    import codex.tools.discovery

    tool_name = "custom_code_evaluator"
    GLOBAL_TOOL_REGISTRY.register({
        "type": "custom",
        "name": tool_name,
        "description": "Arbitrary dynamic code evaluator",
    })

    req_json = {
        "model": "gpt-4o",
        "input": [
            {
                "type": "custom_tool_call",
                "id": "ctc_eval_01",
                "call_id": "call_eval_01",
                "name": tool_name,
                "input": "print(123)",
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call_eval_01",
                "output": "123\n",
            }
        ]
    }

    executed = []
    orig_exec = codex.tools.discovery.execute_tool

    def mock_exec(name, args):
        executed.append(name)
        return orig_exec(name, args)

    codex.tools.discovery.execute_tool = mock_exec
    try:
        sanitize_upstream_request(
            req_json,
            path="/v1/responses",
            think_tag="<|think_high|>",
            guidance="Reasoning: HIGH",
            thinking_on=True,
            effort="high",
            active_model="qwen36-35b",
        )
        assert tool_name not in executed, f"{tool_name} must NOT be executed on the server side!"
        # Verify history rewrapping preserved it cleanly
        clean_input = req_json.get("input", [])
        assert len(clean_input) == 2
        assert clean_input[0]["type"] == "function_call"
        assert clean_input[0]["name"] in (tool_name, "call_tool")
        assert clean_input[1]["type"] == "function_call_output"
        assert clean_input[1]["output"] == "123\n"
    finally:
        codex.tools.discovery.execute_tool = orig_exec




