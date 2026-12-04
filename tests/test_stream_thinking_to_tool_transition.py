import json
import pytest
from codex.proxy.stream import transform_responses_stream, iter_sse_blocks

def parse_sse_events(frames):
    data_events = []
    for f in frames:
        for block in f.strip().split("\n\n"):
            if not block.strip():
                continue
            lines = block.strip().split("\n")
            ev_name = ""
            for l in lines:
                if l.startswith("event:"):
                    ev_name = l[6:].strip()
                elif l.startswith("data:"):
                    data_events.append((ev_name, json.loads(l[5:].strip())))
    return data_events

def test_thinking_to_call_tool_search_tools_has_output_index_and_commentary_phase():
    """
    Simulate Qwen emitting reasoning deltas followed by call_tool (search_tools).
    Verify that:
    1. All output_item.added and output_item.done have valid output_index >= 0.
    2. The message before the tool call has phase 'commentary', NOT 'final_answer'.
    3. In response.completed, output[0] has phase 'commentary', NOT 'final_answer'.
    4. The function_call item has output_index == 1.
    """
    events = [
        'event: response.created\ndata: {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}}\n\n',
        'event: response.output_item.added\ndata: {"type": "response.output_item.added", "output_index": 0, "item": {"id": "rs_1", "type": "reasoning"}}\n\n',
        'event: response.reasoning_text.delta\ndata: {"type": "response.reasoning_text.delta", "item_id": "rs_1", "delta": "I should start by discovering tools.", "content_index": 0}\n\n',
        'event: response.output_item.done\ndata: {"type": "response.output_item.done", "output_index": 0, "item": {"id": "rs_1", "type": "reasoning"}}\n\n',
        'event: response.output_item.added\ndata: {"type": "response.output_item.added", "output_index": 1, "item": {"id": "fc_1", "type": "function_call", "call_id": "call_1", "name": "call_tool", "arguments": ""}}\n\n',
        'event: response.function_call_arguments.delta\ndata: {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": "{\\"tool_name\\": \\"search_tools\\", \\"arguments\\": {\\"query\\": \\"read files\\"}}"}\n\n',
        'event: response.output_item.done\ndata: {"type": "response.output_item.done", "output_index": 1, "item": {"id": "fc_1", "type": "function_call", "call_id": "call_1", "name": "call_tool", "arguments": "{\\"tool_name\\": \\"search_tools\\", \\"arguments\\": {\\"query\\": \\"read files\\"}}"}}\n\n',
        'event: response.completed\ndata: {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "output": [{"id": "fc_1", "type": "function_call", "name": "call_tool", "arguments": "{\\"tool_name\\": \\"search_tools\\", \\"arguments\\": {\\"query\\": \\"read files\\"}}"}]}}\n\n'
    ]

    def gen():
        for e in events:
            for line in e.splitlines():
                yield line
            yield ""

    blocks = list(iter_sse_blocks(gen()))
    out_frames = list(transform_responses_stream(iter(blocks), show_thinking=True))
    data_events = parse_sse_events(out_frames)

    # 1. Check all output_item.added and output_item.done have output_index
    item_events = [d for d in data_events if d[0] in ("response.output_item.added", "response.output_item.done")]
    assert len(item_events) >= 4, f"Expected at least 4 item events, got {len(item_events)}"
    for name, data in item_events:
        assert "output_index" in data, f"{name} is missing output_index: {data}"
        assert isinstance(data["output_index"], int), f"{name} output_index must be int: {data}"

    # 2. Check message phase when followed by tool call is 'commentary'
    msg_dones = [d[1] for d in item_events if d[0] == "response.output_item.done" and d[1].get("item", {}).get("type") == "message"]
    assert len(msg_dones) == 1
    assert msg_dones[0]["item"].get("phase") == "commentary", f"Expected phase 'commentary', got: {msg_dones[0]['item'].get('phase')}"

    # 3. Check tool call output_index is 1
    tool_added = [d[1] for d in item_events if d[0] == "response.output_item.added" and d[1].get("item", {}).get("type") in ("function_call", "custom_tool_call")]
    assert len(tool_added) == 1
    assert tool_added[0]["output_index"] == 1
    assert tool_added[0]["item"]["name"] == "search_tools"

    # 4. Check response.completed output phase
    resp_completed = [d[1] for d in data_events if d[0] == "response.completed"]
    assert len(resp_completed) == 1
    resp_obj = resp_completed[0]["response"]
    output = resp_obj["output"]
    assert len(output) == 2
    assert output[0]["type"] == "message"
    assert output[0].get("phase") == "commentary", f"Expected output[0] phase 'commentary', got: {output[0].get('phase')}"
    assert output[1]["type"] == "function_call"
    assert output[1]["name"] == "search_tools"

def test_thinking_with_tool_leaked_in_reasoning():
    """
    Simulate Qwen emitting tool XML inside reasoning tokens when backend does not split function_call.
    Verify that proxy extracts the tool call and emits it with commentary phase.
    """
    events = [
        'event: response.created\ndata: {"type": "response.created", "response": {"id": "resp_2", "status": "in_progress"}}\n\n',
        'event: response.output_item.added\ndata: {"type": "response.output_item.added", "output_index": 0, "item": {"id": "rs_2", "type": "reasoning"}}\n\n',
        'event: response.reasoning_text.delta\ndata: {"type": "response.reasoning_text.delta", "item_id": "rs_2", "delta": "I will explore the files.\\n<tool_call>\\n{\\"name\\": \\"search_tools\\", \\"arguments\\": {\\"query\\": \\"codebase\\"}}\\n</tool_call>", "content_index": 0}\n\n',
        'event: response.output_item.done\ndata: {"type": "response.output_item.done", "output_index": 0, "item": {"id": "rs_2", "type": "reasoning"}}\n\n',
        'event: response.completed\ndata: {"type": "response.completed", "response": {"id": "resp_2", "status": "completed", "output": []}}\n\n'
    ]

    def gen():
        for e in events:
            for line in e.splitlines():
                yield line
            yield ""

    blocks = list(iter_sse_blocks(gen()))
    out_frames = list(transform_responses_stream(iter(blocks), show_thinking=True))
    data_events = parse_sse_events(out_frames)

    # Tool call should be recovered
    tool_calls = [d[1] for d in data_events if d[0] == "response.output_item.added" and d[1].get("item", {}).get("type") in ("function_call", "custom_tool_call")]
    assert len(tool_calls) == 1
    assert tool_calls[0]["item"]["name"] == "search_tools"
    assert tool_calls[0]["output_index"] == 1

    # Final response output should contain both message and tool call
    resp_completed = [d[1] for d in data_events if d[0] == "response.completed"]
    assert len(resp_completed) == 1
    output = resp_completed[0]["response"]["output"]
    assert len(output) == 2
    assert output[0]["phase"] == "commentary"
    assert output[1]["name"] == "search_tools"

def test_direct_search_tools_function_call_from_upstream_has_added_and_done():
    events = [
        'event: response.created\ndata: {"type": "response.created", "response": {"id": "resp_3", "status": "in_progress"}}\n\n',
        'event: response.output_item.added\ndata: {"type": "response.output_item.added", "output_index": 0, "item": {"id": "rs_3", "type": "reasoning"}}\n\n',
        'event: response.reasoning_text.delta\ndata: {"type": "response.reasoning_text.delta", "item_id": "rs_3", "delta": "I will search tools.\\n", "content_index": 0}\n\n',
        'event: response.output_item.added\ndata: {"type": "response.output_item.added", "output_index": 1, "item": {"id": "fc_3", "type": "function_call", "call_id": "call_3", "name": "search_tools", "arguments": ""}}\n\n',
        'event: response.function_call_arguments.delta\ndata: {"type": "response.function_call_arguments.delta", "item_id": "fc_3", "delta": "{\\"query\\": \\"coding tools\\"}"}\n\n',
        'event: response.output_item.done\ndata: {"type": "response.output_item.done", "output_index": 0, "item": {"id": "rs_3", "type": "reasoning"}}\n\n',
        'event: response.output_item.done\ndata: {"type": "response.output_item.done", "output_index": 1, "item": {"id": "fc_3", "type": "function_call", "call_id": "call_3", "name": "search_tools", "arguments": "{\\"query\\": \\"coding tools\\"}"}}\n\n',
        'event: response.completed\ndata: {"type": "response.completed", "response": {"id": "resp_3", "status": "completed", "output": [{"id": "fc_3", "type": "function_call", "name": "search_tools", "arguments": "{\\"query\\": \\"coding tools\\"}"}]}}\n\n'
    ]

    def gen():
        for e in events:
            for line in e.splitlines():
                yield line
            yield ""

    blocks = list(iter_sse_blocks(gen()))
    out_frames = list(transform_responses_stream(iter(blocks), show_thinking=True))
    data_events = parse_sse_events(out_frames)

    # 1. Check all output_item.added and output_item.done have output_index
    item_events = [d for d in data_events if d[0] in ("response.output_item.added", "response.output_item.done")]
    tool_added = [d[1] for d in item_events if d[0] == "response.output_item.added" and d[1].get("item", {}).get("type") in ("function_call", "custom_tool_call")]
    tool_done = [d[1] for d in item_events if d[0] == "response.output_item.done" and d[1].get("item", {}).get("type") in ("function_call", "custom_tool_call")]

    assert len(tool_added) == 1, f"Expected 1 tool added, got {len(tool_added)}"
    assert len(tool_done) == 1, f"Expected 1 tool done, got {len(tool_done)}"
    assert tool_added[0]["item"]["name"] == "search_tools"
    assert tool_done[0]["item"]["name"] == "search_tools"
    assert tool_done[0]["output_index"] == 1

