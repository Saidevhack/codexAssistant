import json
import pytest
from codex.proxy.stream import (
    extract_raw_patch,
    emit_native_apply_patch,
    transform_responses_stream,
    iter_sse_blocks,
)

SAMPLE_PATCH = """*** Begin Patch
*** Update File: demo.py
@@
-print("old")
+print("new")
*** End Patch
"""

def test_extract_raw_patch_from_raw_string():
    extracted = extract_raw_patch(SAMPLE_PATCH)
    assert extracted == SAMPLE_PATCH

def test_extract_raw_patch_from_json_dict():
    extracted = extract_raw_patch({"input": SAMPLE_PATCH})
    assert extracted == SAMPLE_PATCH

def test_extract_raw_patch_from_json_string():
    extracted = extract_raw_patch(json.dumps({"input": SAMPLE_PATCH}))
    assert extracted == SAMPLE_PATCH

def test_extract_raw_patch_from_nested_call_tool():
    nested = json.dumps({"tool_name": "apply_patch", "arguments": SAMPLE_PATCH})
    extracted = extract_raw_patch(nested)
    assert extracted == SAMPLE_PATCH

def test_extract_raw_patch_invalid_raises():
    with pytest.raises(ValueError, match="Invalid patch start marker"):
        extract_raw_patch("print('not a patch')")

def test_emit_native_apply_patch_events():
    events = list(emit_native_apply_patch(
        patch=SAMPLE_PATCH,
        call_id="call_test_123",
        item_id="ctc_test_123",
        output_index=0,
    ))
    # Should have: 1 added + N deltas (lines) + 1 input.done + 1 output_item.done
    parsed_events = []
    for ev in events:
        lines = ev.strip().split("\n")
        ev_name = lines[0].replace("event: ", "").strip()
        data = json.loads(lines[1].replace("data: ", "").strip())
        parsed_events.append((ev_name, data))

    # Event 1: response.output_item.added
    name0, data0 = parsed_events[0]
    assert name0 == "response.output_item.added"
    assert data0["item"]["type"] == "custom_tool_call"
    assert data0["item"]["name"] == "apply_patch"
    assert data0["item"]["call_id"] == "call_test_123"
    assert data0["item"]["input"] == ""
    assert data0["item"]["status"] == "in_progress"

    # Delta events: response.custom_tool_call_input.delta
    delta_events = [p for p in parsed_events if p[0] == "response.custom_tool_call_input.delta"]
    assert len(delta_events) == len(SAMPLE_PATCH.splitlines(keepends=True))
    reconstructed = "".join(d[1]["delta"] for d in delta_events)
    assert reconstructed == SAMPLE_PATCH
    for _, d in delta_events:
        assert d["call_id"] == "call_test_123"
        assert d["item_id"] == "ctc_test_123"

    # Input done event: response.custom_tool_call_input.done
    done_events = [p for p in parsed_events if p[0] == "response.custom_tool_call_input.done"]
    assert len(done_events) == 1
    assert done_events[0][1]["input"] == SAMPLE_PATCH

    # Completed output item event: response.output_item.done
    item_done = [p for p in parsed_events if p[0] == "response.output_item.done"]
    assert len(item_done) == 1
    item = item_done[0][1]["item"]
    assert item["type"] == "custom_tool_call"
    assert item["name"] == "apply_patch"
    assert item["call_id"] == "call_test_123"
    assert item["status"] == "completed"
    assert item["input"] == SAMPLE_PATCH

def test_transform_responses_stream_emits_native_custom_tool_for_apply_patch():
    # Upstream model generates a function call for apply_patch or call_tool
    upstream_frames = [
        "event: response.created\ndata: {\"type\": \"response.created\", \"response\": {\"id\": \"resp_1\", \"status\": \"in_progress\", \"output\": []}}\n\n",
        "event: response.output_item.added\ndata: {\"type\": \"response.output_item.added\", \"output_index\": 0, \"item\": {\"id\": \"fc_1\", \"type\": \"function_call\", \"call_id\": \"call_1\", \"name\": \"apply_patch\", \"arguments\": \"\"}}\n\n",
        f"event: response.function_call_arguments.done\ndata: {{\"type\": \"response.function_call_arguments.done\", \"item_id\": \"fc_1\", \"arguments\": {json.dumps(SAMPLE_PATCH)}}}\n\n",
        f"event: response.output_item.done\ndata: {{\"type\": \"response.output_item.done\", \"output_index\": 0, \"item\": {{\"id\": \"fc_1\", \"type\": \"function_call\", \"call_id\": \"call_1\", \"name\": \"apply_patch\", \"arguments\": {json.dumps(SAMPLE_PATCH)}}}}}\n\n",
        "event: response.completed\ndata: {\"type\": \"response.completed\", \"response\": {\"id\": \"resp_1\", \"status\": \"completed\"}}\n\n",
    ]

    def line_generator():
        for frame in upstream_frames:
            for line in frame.splitlines():
                yield line
            yield ""

    blocks = list(iter_sse_blocks(line_generator()))
    transformed_frames = list(transform_responses_stream(iter(blocks), show_thinking=False))
    transformed_text = "".join(transformed_frames)

    assert "custom_tool_call" in transformed_text
    assert "response.custom_tool_call_input.delta" in transformed_text
    assert "response.custom_tool_call_input.done" in transformed_text
    assert "apply_patch" in transformed_text
