"""
End-to-End Test for Codex CLI Native apply_patch 3-Step Flow:
1. Turn 1 (Generation): Model emits apply_patch (or call_tool wrapping apply_patch).
   Proxy generates native custom_tool_call SSE stream with line-by-line deltas.
2. Turn 1 (Client Execution): Client runtime parses patch, renders diff, modifies disk,
   and outputs custom_tool_call_output.
3. Turn 2 (Next Request): Proxy translates custom_tool_call and custom_tool_call_output
   into upstream format for model reasoning, with zero server-side duplicate execution.
4. Turn 3 (Verification): Model verifies Apple, Mango, Orange.
"""
import json
import pytest
from pathlib import Path
from codex.proxy.stream import (
    extract_raw_patch,
    emit_native_apply_patch,
    transform_responses_stream,
    iter_sse_blocks,
)
from codex.proxy.handler import sanitize_upstream_request
from codex.tools.patch_engine import apply_codex_patch

STEP1_PATCH = """*** Begin Patch
*** Add File: patch_test.txt
+Apple
+Banana
+Orange
*** End Patch
"""

STEP2_PATCH = """*** Begin Patch
*** Update File: patch_test.txt
@@
 Apple
-Banana
+Mango
 Orange
*** End Patch
"""


def test_native_apply_patch_3_step_e2e_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSISTANT_WORKSPACE", str(tmp_path))
    workspace = tmp_path
    test_file = workspace / "patch_test.txt"

    # -------------------------------------------------------------
    # Step 1: Upstream model emits apply_patch via call_tool
    # -------------------------------------------------------------
    upstream_frames_turn1 = [
        "event: response.created\ndata: {\"type\": \"response.created\", \"response\": {\"id\": \"resp_1\", \"status\": \"in_progress\", \"output\": []}}\n\n",
        "event: response.output_item.added\ndata: {\"type\": \"response.output_item.added\", \"output_index\": 0, \"item\": {\"id\": \"fc_1\", \"type\": \"function_call\", \"call_id\": \"call_1\", \"name\": \"call_tool\", \"arguments\": \"\"}}\n\n",
        f"event: response.output_item.done\ndata: {{\"type\": \"response.output_item.done\", \"output_index\": 0, \"item\": {{\"id\": \"fc_1\", \"type\": \"function_call\", \"call_id\": \"call_1\", \"name\": \"call_tool\", \"arguments\": {json.dumps(json.dumps({'tool_name': 'apply_patch', 'arguments': STEP1_PATCH}))}}}}}\n\n",
        "event: response.completed\ndata: {\"type\": \"response.completed\", \"response\": {\"id\": \"resp_1\", \"status\": \"completed\"}}\n\n",
    ]

    def line_gen1():
        for frame in upstream_frames_turn1:
            for line in frame.splitlines():
                yield line
            yield ""

    blocks1 = list(iter_sse_blocks(line_gen1()))
    downstream_events1 = list(transform_responses_stream(iter(blocks1), show_thinking=False))
    downstream_text1 = "".join(downstream_events1)

    # Verify native SSE stream was delivered to Codex CLI
    assert "response.output_item.added" in downstream_text1
    assert "custom_tool_call" in downstream_text1
    assert "response.custom_tool_call_input.delta" in downstream_text1
    assert "response.custom_tool_call_input.done" in downstream_text1
    assert "response.output_item.done" in downstream_text1

    # Client-side: Codex CLI native runtime applies the patch locally
    success, msg = apply_codex_patch(STEP1_PATCH, base_dir=str(workspace))
    assert success is True
    assert test_file.exists()
    assert test_file.read_text(encoding="utf-8").splitlines() == ["Apple", "Banana", "Orange"]

    # -------------------------------------------------------------
    # Step 2: Codex CLI sends Turn 2 request with client execution result
    # -------------------------------------------------------------
    req_turn2 = {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Create patch_test.txt"}]},
            {
                "type": "custom_tool_call",
                "id": "ctc_1",
                "call_id": "call_1",
                "name": "apply_patch",
                "input": STEP1_PATCH,
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call_1",
                "output": "Success. Modified the following files:\nA patch_test.txt\n",
            },
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Now update Banana to Mango"}]},
        ]
    }

    out2_bytes = sanitize_upstream_request(
        req_json=req_turn2,
        path="/v1/responses",
        think_tag="<|think_off|>",
        guidance="standard",
        thinking_on=False,
        effort="none",
        active_model="qwen",
    )
    out2_obj = json.loads(out2_bytes.decode("utf-8"))
    out2_input = out2_obj.get("input", [])

    # Verify Turn 2 request was cleanly translated without server-side re-execution
    fco_turn2 = next(itm for itm in out2_input if itm.get("type") == "function_call_output" and itm.get("call_id") == "call_1")
    assert "Success. Modified the following files" in fco_turn2["output"]

    # -------------------------------------------------------------
    # Step 3: Model emits Step 2 patch (update Banana to Mango)
    # -------------------------------------------------------------
    upstream_frames_turn2 = [
        "event: response.created\ndata: {\"type\": \"response.created\", \"response\": {\"id\": \"resp_2\", \"status\": \"in_progress\", \"output\": []}}\n\n",
        "event: response.output_item.added\ndata: {\"type\": \"response.output_item.added\", \"output_index\": 0, \"item\": {\"id\": \"fc_2\", \"type\": \"function_call\", \"call_id\": \"call_2\", \"name\": \"apply_patch\", \"arguments\": \"\"}}\n\n",
        f"event: response.output_item.done\ndata: {{\"type\": \"response.output_item.done\", \"output_index\": 0, \"item\": {{\"id\": \"fc_2\", \"type\": \"function_call\", \"call_id\": \"call_2\", \"name\": \"apply_patch\", \"arguments\": {json.dumps(STEP2_PATCH)}}}}}\n\n",
        "event: response.completed\ndata: {\"type\": \"response.completed\", \"response\": {\"id\": \"resp_2\", \"status\": \"completed\"}}\n\n",
    ]

    def line_gen2():
        for frame in upstream_frames_turn2:
            for line in frame.splitlines():
                yield line
            yield ""

    blocks2 = list(iter_sse_blocks(line_gen2()))
    downstream_events2 = list(transform_responses_stream(iter(blocks2), show_thinking=False))
    downstream_text2 = "".join(downstream_events2)

    assert "response.custom_tool_call_input.delta" in downstream_text2
    assert "Mango" in downstream_text2

    # Client-side: Codex CLI applies the Step 2 hunk
    success2, msg2 = apply_codex_patch(STEP2_PATCH, base_dir=str(workspace))
    assert success2 is True
    assert test_file.read_text(encoding="utf-8").splitlines() == ["Apple", "Mango", "Orange"]
