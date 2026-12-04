"""
Tests for native apply_patch custom tool wire protocol and TUI streaming.
Verifies that:
1. apply_patch is a custom tool in Codex CLI v0.170.0 (is_custom_tool is True).
2. call_tool(tool_name="apply_patch", arguments=...) unwraps to custom_tool_call with raw patch text in 'input'.
3. Freeform patch grammar/text is preserved without JSON escaping.
4. Fake success output fallback is completely removed.
5. SSE stream emits native custom tool frames:
   - response.output_item.added (type: "custom_tool_call", name: "apply_patch")
   - response.custom_tool_call_input.delta (streaming lines for TUI diff)
   - response.custom_tool_call_input.done
   - response.output_item.done (type: "custom_tool_call", status: "completed")
6. The proxy never executes apply_patch on the server side (Codex CLI owns client execution).
"""
import json
import pytest
from codex.proxy.stream import (
    is_custom_tool,
    process_tool_call_item,
    transform_responses_stream,
    extract_raw_patch,
    GATEWAY_RAW_CALL_CACHE,
)
from codex.proxy.handler import sanitize_upstream_request

SAMPLE_PATCH = """*** Begin Patch
*** Update File: src/main.py
@@
-print("hello")
+print("hello world")
*** End Patch
"""


def test_is_custom_tool_includes_apply_patch():
    # apply_patch is a custom tool in Codex CLI v0.170.0 for native TUI diff rendering
    assert is_custom_tool("apply_patch") is True
    assert is_custom_tool("exec") is True
    assert is_custom_tool("exec_command") is False
    assert is_custom_tool("search_tools") is False


def test_process_tool_call_item_direct_apply_patch_raw_string():
    item = {
        "type": "function_call",
        "id": "fc_123",
        "call_id": "call_123",
        "name": "apply_patch",
        "arguments": SAMPLE_PATCH,
    }
    processed = process_tool_call_item(item)
    assert processed["type"] == "custom_tool_call"
    assert processed["name"] == "apply_patch"
    assert processed["input"] == SAMPLE_PATCH


def test_process_tool_call_item_direct_apply_patch_json_with_input():
    item = {
        "type": "function_call",
        "id": "fc_123b",
        "call_id": "call_123b",
        "name": "apply_patch",
        "arguments": json.dumps({"input": SAMPLE_PATCH}),
    }
    processed = process_tool_call_item(item)
    assert processed["type"] == "custom_tool_call"
    assert processed["name"] == "apply_patch"
    assert processed["input"] == SAMPLE_PATCH


def test_process_tool_call_item_direct_apply_patch_json_with_patch_key():
    # Model emits {"patch": "..."} instead of {"input": "..."}
    item = {
        "type": "function_call",
        "id": "fc_123c",
        "call_id": "call_123c",
        "name": "apply_patch",
        "arguments": json.dumps({"patch": SAMPLE_PATCH}),
    }
    processed = process_tool_call_item(item)
    assert processed["type"] == "custom_tool_call"
    assert processed["name"] == "apply_patch"
    assert processed["input"] == SAMPLE_PATCH


def test_process_tool_call_item_unwraps_call_tool_apply_patch():
    call_args = json.dumps({
        "tool_name": "apply_patch",
        "arguments": SAMPLE_PATCH,
    })
    item = {
        "type": "function_call",
        "id": "fc_456",
        "call_id": "call_456",
        "name": "call_tool",
        "arguments": call_args,
    }
    processed = process_tool_call_item(item)
    assert processed["type"] == "custom_tool_call"
    assert processed["name"] == "apply_patch"
    assert processed["input"] == SAMPLE_PATCH
    # Verify cached for KV-cache preservation
    assert "call_456" in GATEWAY_RAW_CALL_CACHE


def test_process_tool_call_item_preserves_standard_function_tools():
    item = {
        "type": "function_call",
        "id": "fc_789",
        "call_id": "call_789",
        "name": "exec_command",
        "arguments": json.dumps({"cmd": "git status"}),
    }
    processed = process_tool_call_item(item)
    assert processed["type"] == "function_call"
    assert processed["name"] == "exec_command"
    assert json.loads(processed["arguments"]) == {"cmd": "git status"}


def test_transform_responses_stream_emits_apply_patch_as_native_custom_tool():
    events = [
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "item": {
                    "id": "fc_1",
                    "type": "function_call",
                    "name": "apply_patch",
                    "call_id": "call_1",
                    "arguments": SAMPLE_PATCH,
                },
            },
            "",
        ),
        (
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "item": {
                    "id": "fc_1",
                    "type": "function_call",
                    "name": "apply_patch",
                    "call_id": "call_1",
                    "arguments": SAMPLE_PATCH,
                },
            },
            "",
        ),
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "output": [
                        {
                            "id": "fc_1",
                            "type": "function_call",
                            "name": "apply_patch",
                            "call_id": "call_1",
                            "arguments": SAMPLE_PATCH,
                        }
                    ],
                },
            },
            "",
        ),
    ]

    out_frames = list(transform_responses_stream((ev for ev in events), show_thinking=False))
    joined = "".join(out_frames)

    # Must emit native custom_tool_call and delta events for TUI rendering
    assert "custom_tool_call" in joined
    assert "response.custom_tool_call_input.delta" in joined
    assert "response.custom_tool_call_input.done" in joined
    assert '"name": "apply_patch"' in joined


def test_transform_responses_stream_emits_apply_patch_with_thinking():
    events = [
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "item": {"id": "rs_1", "type": "reasoning"},
            },
            "",
        ),
        (
            "response.reasoning_text.delta",
            {"type": "response.reasoning_text.delta", "delta": "Let's update the file..."},
            "",
        ),
        (
            "response.output_item.done",
            {"type": "response.output_item.done", "item": {"id": "rs_1", "type": "reasoning"}},
            "",
        ),
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "item": {
                    "id": "fc_1",
                    "type": "function_call",
                    "name": "apply_patch",
                    "call_id": "call_1",
                    "arguments": SAMPLE_PATCH,
                },
            },
            "",
        ),
        (
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "item": {
                    "id": "fc_1",
                    "type": "function_call",
                    "name": "apply_patch",
                    "call_id": "call_1",
                    "arguments": SAMPLE_PATCH,
                },
            },
            "",
        ),
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "output": [
                        {
                            "id": "fc_1",
                            "type": "function_call",
                            "name": "apply_patch",
                            "call_id": "call_1",
                            "arguments": SAMPLE_PATCH,
                        }
                    ],
                },
            },
            "",
        ),
    ]

    out_frames = list(transform_responses_stream((ev for ev in events), show_thinking=True))
    joined = "".join(out_frames)

    assert "custom_tool_call" in joined
    assert "response.custom_tool_call_input.delta" in joined
    assert '"name": "apply_patch"' in joined
    assert "**Calling tool:** `apply_patch`" in joined


def test_fake_success_fallback_removed_from_handler():
    # If a function_call has no output, handler must NOT inject any synthetic output
    req = {
        "input": [
            {
                "type": "function_call",
                "id": "fc_patch_1",
                "call_id": "call_patch_1",
                "name": "apply_patch",
                "arguments": json.dumps({"input": SAMPLE_PATCH}),
            }
        ]
    }
    out_bytes = sanitize_upstream_request(
        req_json=req,
        path="/v1/responses",
        think_tag="<|think_off|>",
        guidance="standard",
        thinking_on=False,
        effort="none",
        active_model="qwen",
    )
    out_obj = json.loads(out_bytes.decode("utf-8"))
    out_input = out_obj.get("input", [])

    # Exactly 1 item: the original tool call. Zero synthetic output injected!
    assert len(out_input) == 1
    assert not any(item.get("type") == "function_call_output" for item in out_input)


def test_stream_buffers_call_tool_and_unwraps_cleanly_for_apply_patch():
    patch_args = json.dumps({"tool_name": "apply_patch", "arguments": SAMPLE_PATCH})
    events = [
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "item": {"id": "rs_1", "type": "reasoning"},
            },
            "",
        ),
        (
            "response.reasoning_text.delta",
            {"type": "response.reasoning_text.delta", "delta": "Let me create the file with apply_patch..."},
            "",
        ),
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "item": {
                    "id": "fc_ct_1",
                    "type": "function_call",
                    "name": "call_tool",
                    "call_id": "call_ct_1",
                    "arguments": "",
                },
            },
            "",
        ),
        (
            "response.function_call_arguments.delta",
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_ct_1",
                "delta": patch_args,
            },
            "",
        ),
        (
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "item": {
                    "id": "fc_ct_1",
                    "type": "function_call",
                    "name": "call_tool",
                    "call_id": "call_ct_1",
                    "arguments": patch_args,
                },
            },
            "",
        ),
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_ct_1",
                    "output": [
                        {
                            "id": "fc_ct_1",
                            "type": "function_call",
                            "name": "call_tool",
                            "call_id": "call_ct_1",
                            "arguments": patch_args,
                        }
                    ],
                },
            },
            "",
        ),
    ]

    out_frames = list(transform_responses_stream((ev for ev in events), show_thinking=True))
    joined = "".join(out_frames)

    # Codex CLI must NEVER receive name "call_tool"
    assert '"name": "call_tool"' not in joined
    assert "Calling tool: call_tool" not in joined

    # Codex CLI must receive apply_patch as native custom_tool_call with streaming deltas
    assert "**Calling tool:** `apply_patch`" in joined
    assert '"type": "custom_tool_call"' in joined
    assert '"name": "apply_patch"' in joined
    assert "response.custom_tool_call_input.delta" in joined


def test_stream_buffers_call_tool_and_unwraps_cleanly_for_exec_command():
    exec_args = json.dumps({"tool_name": "exec_command", "arguments": {"cmd": "dir"}})
    events = [
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "item": {
                    "id": "fc_ct_2",
                    "type": "function_call",
                    "name": "call_tool",
                    "call_id": "call_ct_2",
                    "arguments": "",
                },
            },
            "",
        ),
        (
            "response.function_call_arguments.delta",
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_ct_2",
                "delta": exec_args,
            },
            "",
        ),
        (
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "item": {
                    "id": "fc_ct_2",
                    "type": "function_call",
                    "name": "call_tool",
                    "call_id": "call_ct_2",
                    "arguments": exec_args,
                },
            },
            "",
        ),
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_ct_2",
                    "output": [
                        {
                            "id": "fc_ct_2",
                            "type": "function_call",
                            "name": "call_tool",
                            "call_id": "call_ct_2",
                            "arguments": exec_args,
                        }
                    ],
                },
            },
            "",
        ),
    ]

    out_frames = list(transform_responses_stream((ev for ev in events), show_thinking=False))
    joined = "".join(out_frames)

    assert '"name": "call_tool"' not in joined
    assert '"type": "function_call"' in joined
    assert '"name": "exec_command"' in joined
    assert 'dir' in joined


def test_apply_patch_execution_in_discovery(tmp_path, monkeypatch):
    from codex.tools.discovery import execute_tool

    monkeypatch.setenv("ASSISTANT_WORKSPACE", str(tmp_path))
    patch_text = f"""*** Begin Patch
*** Add File: hello.txt
+Hello World
*** End Patch
"""
    result = execute_tool("apply_patch", {"input": patch_text})
    assert result is not None
    assert "Success. Modified the following files: hello.txt" in result

    # Check file exists on disk
    target = tmp_path / "hello.txt"
    assert target.exists()
    assert target.read_text(encoding="utf-8").strip() == "Hello World"


@pytest.mark.skip(reason="normalize_patch_text bypassed per user instruction")
def test_normalize_patch_heals_markdown_file_with_blank_lines():
    from codex.proxy.stream import normalize_patch_text
    raw = (
        "*** Begin Patch\n"
        "*** Add File: README.md\n"
        "# My Project Title\n"
        "\n"
        "This is an amazing project.\n"
        "\n"
        "## Installation\n"
        "- Step 1\n"
        "- Step 2\n"
        "*** End Patch\n"
    )
    normalized = normalize_patch_text(raw)
    for line in normalized.splitlines():
        if line.startswith("***"):
            continue
        assert line.startswith("+"), f"Line '{line}' does not start with +"


def test_apply_patch_creates_markdown_file_with_unprefixed_lines(tmp_path, monkeypatch):
    from codex.tools.discovery import execute_tool

    monkeypatch.setenv("ASSISTANT_WORKSPACE", str(tmp_path))
    patch_text = (
        "*** Begin Patch\n"
        "*** Add File: README.md\n"
        "# Title\n"
        "\n"
        "Some description.\n"
        "*** End Patch\n"
    )
    result = execute_tool("apply_patch", {"input": patch_text})
    assert result is not None
    assert "Success. Modified the following files: README.md" in result

    target = tmp_path / "README.md"
    assert target.exists()
    content = target.read_text(encoding="utf-8")
    assert "# Title" in content
    assert "Some description." in content


def test_extract_raw_patch_auto_appends_missing_end_patch():
    patch_no_end = (
        "*** Begin Patch\n"
        "*** Add File: LOG.md\n"
        "+# Infosys Prep Progress Log\n"
        "+\n"
        "+## Notes\n"
    )
    result = extract_raw_patch(patch_no_end)
    lines = result.splitlines()
    assert lines[0] == "*** Begin Patch"
    assert lines[-1] == "*** End Patch"


def test_extract_raw_patch_handles_nested_tool_name_dict_without_end_patch():
    nested_dict = {
        "tool_name": "apply_patch",
        "arguments": (
            "*** Begin Patch\n"
            "*** Add File: LOG.md\n"
            "+# Infosys Prep Progress Log\n"
        )
    }
    result = extract_raw_patch(nested_dict)
    lines = result.splitlines()
    assert lines[0] == "*** Begin Patch"
    assert lines[-1] == "*** End Patch"


def test_extract_raw_patch_handles_quoted_json_string():
    quoted = json.dumps(
        "*** Begin Patch\n*** Add File: LOG.md\n+# Infosys Prep Progress Log\n*** End Patch\n"
    )
    result = extract_raw_patch(quoted)
    lines = result.splitlines()
    assert lines[0] == "*** Begin Patch"
    assert lines[-1] == "*** End Patch"


def test_unwrap_call_tool_guarantees_begin_patch_line_one():
    item = {
        "type": "function_call",
        "name": "call_tool",
        "id": "fc_test",
        "arguments": json.dumps({
            "tool_name": "apply_patch",
            "arguments": {
                "tool_name": "apply_patch",
                "arguments": "*** Begin Patch\n*** Add File: LOG.md\n+Content\n"
            }
        })
    }
    unwrapped = process_tool_call_item(item)
    assert unwrapped["type"] == "custom_tool_call"
    assert unwrapped["name"] == "apply_patch"
    first_line = unwrapped["input"].splitlines()[0]
    assert first_line == "*** Begin Patch", f"First line must be '*** Begin Patch', got: {first_line!r}"

