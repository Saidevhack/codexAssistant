"""Tests for `ApplyPatchStreamTranslator` SSE rewriting."""

from __future__ import annotations

from src.domain.apply_patch_stream import ApplyPatchStreamTranslator


def test_translates_apply_patch_function_call_to_custom_tool_call() -> None:
    """Verify `apply_patch` SSE events are rewritten to `custom_tool_call`."""
    translator = ApplyPatchStreamTranslator()
    patch = "*** Begin Patch\n*** Add File: a.txt\n+hello\n*** End Patch"
    raw_sse = (
        'event: response.output_item.added\n'
        'data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_1","type":"function_call","status":"in_progress","call_id":"call_1","name":"apply_patch","arguments":""}}\n\n'
        'event: response.function_call_arguments.delta\n'
        'data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\\"patch\\":\\"*** Begin Patch\\\\n*** Add File: a.txt\\\\n+hello\\\\n*** End Patch\\"}"}\n\n'
        'event: response.output_item.done\n'
        'data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_1","type":"function_call","status":"completed","call_id":"call_1","name":"apply_patch","arguments":""}}\n\n'
        'event: response.completed\n'
        'data: {"type":"response.completed","response":{"output":[{"id":"fc_1","type":"function_call","status":"completed","call_id":"call_1","name":"apply_patch","arguments":""}]}}\n\n'
    ).encode("utf-8")

    output = (translator.feed(raw_sse) + translator.flush()).decode("utf-8")

    assert '"type":"custom_tool_call"' in output
    assert "event: response.custom_tool_call_input.delta" in output
    assert "event: response.custom_tool_call_input.done" in output
    assert "event: response.function_call_arguments.delta" not in output
    assert patch.replace("\n", "\\n") in output


def test_non_apply_patch_events_pass_through_unchanged() -> None:
    """Verify unrelated SSE events are passed through byte-for-byte."""
    translator = ApplyPatchStreamTranslator()
    raw = b'data: {"type":"response.output_text.delta","delta":"hello"}\n\n'
    assert translator.feed(raw) + translator.flush() == raw


def test_bulk_multi_file_apply_patch_fragmented_chunks() -> None:
    """Verify a large 50-file patch split into tiny 17-byte chunks translates cleanly."""
    import orjson

    hunks = []
    for i in range(50):
        hunks.append(f"*** Add File: src/bulk_{i:02d}.py\n+def fn_{i}():\n+    return {i}\n")
    big_patch = "*** Begin Patch\n" + "".join(hunks) + "*** End Patch"
    args_json = orjson.dumps({"patch": big_patch}).decode("utf-8")

    # Split the JSON argument string into multiple delta events.
    arg_chunks = [args_json[i : i + 120] for i in range(0, len(args_json), 120)]
    events = [
        'event: response.output_item.added\n'
        'data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_bulk","type":"function_call","status":"in_progress","call_id":"call_bulk","name":"apply_patch","arguments":""}}\n\n'
    ]
    for frag in arg_chunks:
        delta_json = orjson.dumps(
            {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": frag}
        ).decode("utf-8")
        events.append(f"event: response.function_call_arguments.delta\ndata: {delta_json}\n\n")
    events.append(
        'event: response.function_call_arguments.done\n'
        'data: {"type":"response.function_call_arguments.done","output_index":0,"arguments":""}\n\n'
    )
    events.append(
        'event: response.output_item.done\n'
        'data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_bulk","type":"function_call","status":"completed","call_id":"call_bulk","name":"apply_patch","arguments":""}}\n\n'
    )
    events.append(
        'event: response.completed\n'
        'data: {"type":"response.completed","response":{"output":[{"id":"fc_bulk","type":"function_call","status":"completed","call_id":"call_bulk","name":"apply_patch","arguments":""}]}}\n\n'
    )
    raw = "".join(events).encode("utf-8")

    translator = ApplyPatchStreamTranslator()
    out_parts = [translator.feed(raw[i : i + 17]) for i in range(0, len(raw), 17)]
    out_parts.append(translator.flush())
    output = b"".join(out_parts).decode("utf-8")

    assert "event: response.function_call_arguments.delta" not in output
    assert "event: response.function_call_arguments.done" not in output
    assert output.count('"type":"custom_tool_call"') == 3  # added + done + completed

    # Parse the final `response.completed` event and verify exact patch fidelity.
    completed_line = [
        line[5:].strip()
        for line in output.splitlines()
        if line.startswith("data:") and '"response.completed"' in line
    ][-1]
    completed = orjson.loads(completed_line)
    assert completed["response"]["output"][0]["input"] == big_patch


def test_mixed_tools_in_same_stream_only_rewrites_apply_patch() -> None:
    """Verify `exec_command` stays `function_call` while `apply_patch` becomes `custom_tool_call`."""
    import orjson

    raw = (
        'event: response.output_item.added\n'
        'data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_cmd","type":"function_call","status":"in_progress","call_id":"call_cmd","name":"exec_command","arguments":""}}\n\n'
        'event: response.function_call_arguments.delta\n'
        'data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\\"cmd\\":\\"ls\\"}"}\n\n'
        'event: response.output_item.done\n'
        'data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_cmd","type":"function_call","status":"completed","call_id":"call_cmd","name":"exec_command","arguments":"{\\"cmd\\":\\"ls\\"}"}}\n\n'
        'event: response.output_item.added\n'
        'data: {"type":"response.output_item.added","output_index":1,"item":{"id":"fc_p","type":"function_call","status":"in_progress","call_id":"call_p","name":"apply_patch","arguments":""}}\n\n'
        'event: response.function_call_arguments.delta\n'
        'data: {"type":"response.function_call_arguments.delta","output_index":1,"delta":"{\\"patch\\":\\"*** Begin Patch\\\\n*** Delete File: old.txt\\\\n*** End Patch\\"}"}\n\n'
        'event: response.output_item.done\n'
        'data: {"type":"response.output_item.done","output_index":1,"item":{"id":"fc_p","type":"function_call","status":"completed","call_id":"call_p","name":"apply_patch","arguments":""}}\n\n'
        'event: response.completed\n'
        'data: {"type":"response.completed","response":{"output":[{"id":"fc_cmd","type":"function_call","status":"completed","call_id":"call_cmd","name":"exec_command","arguments":"{\\"cmd\\":\\"ls\\"}"},{"id":"fc_p","type":"function_call","status":"completed","call_id":"call_p","name":"apply_patch","arguments":""}]}}\n\n'
    ).encode("utf-8")

    translator = ApplyPatchStreamTranslator()
    output = (translator.feed(raw) + translator.flush()).decode("utf-8")

    completed_line = [
        line[5:].strip()
        for line in output.splitlines()
        if line.startswith("data:") and '"response.completed"' in line
    ][-1]
    out_items = orjson.loads(completed_line)["response"]["output"]
    assert out_items[0]["type"] == "function_call"
    assert out_items[0]["name"] == "exec_command"
    assert out_items[1]["type"] == "custom_tool_call"
    assert out_items[1]["name"] == "apply_patch"
    assert out_items[1]["input"] == "*** Begin Patch\n*** Delete File: old.txt\n*** End Patch"


def test_crlf_line_endings_and_malformed_args_do_not_crash() -> None:
    """Verify CRLF SSE blocks and non-JSON arguments are handled safely."""
    raw = (
        'event: response.output_item.added\r\n'
        'data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_bad","type":"function_call","status":"in_progress","call_id":"call_bad","name":"apply_patch","arguments":""}}\r\n\r\n'
        'event: response.function_call_arguments.delta\r\n'
        'data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"*** Begin Patch\\nnot-json"}\r\n\r\n'
        'event: response.output_item.done\r\n'
        'data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_bad","type":"function_call","status":"completed","call_id":"call_bad","name":"apply_patch","arguments":""}}\r\n\r\n'
    ).encode("utf-8")

    translator = ApplyPatchStreamTranslator()
    output = (translator.feed(raw) + translator.flush()).decode("utf-8")
    assert "event: response.custom_tool_call_input.done" in output
    assert '"input":"*** Begin Patch\\nnot-json"' in output


def test_translates_tool_search_function_call_to_tool_search_call() -> None:
    """Verify `tool_search` `function_call` SSE events are rewritten to `tool_search_call`."""
    import orjson

    raw = (
        'event: response.output_item.added\n'
        'data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_ts","type":"function_call","status":"in_progress","call_id":"call_ts","name":"tool_search","arguments":""}}\n\n'
        'event: response.function_call_arguments.delta\n'
        'data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\\"query\\":\\"gmail send\\"}"}\n\n'
        'event: response.output_item.done\n'
        'data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_ts","type":"function_call","status":"completed","call_id":"call_ts","name":"tool_search","arguments":"{\\"query\\":\\"gmail send\\"}"}}\n\n'
        'event: response.completed\n'
        'data: {"type":"response.completed","response":{"output":[{"id":"fc_ts","type":"function_call","status":"completed","call_id":"call_ts","name":"tool_search","arguments":"{\\"query\\":\\"gmail send\\"}"}]}}\n\n'
    ).encode("utf-8")

    translator = ApplyPatchStreamTranslator()
    output = (translator.feed(raw) + translator.flush()).decode("utf-8")

    assert '"type":"tool_search_call"' in output
    assert "event: response.function_call_arguments.delta" not in output

    completed_line = [
        line[5:].strip()
        for line in output.splitlines()
        if line.startswith("data:") and '"response.completed"' in line
    ][-1]
    out_item = orjson.loads(completed_line)["response"]["output"][0]
    assert out_item["type"] == "tool_search_call"
    assert out_item["call_id"] == "call_ts"
    assert out_item["arguments"] == {"query": "gmail send"}


def test_unwraps_call_dynamic_tool_to_namespaced_function_call() -> None:
    """Verify `call_dynamic_tool` SSE events unwrap back to the original namespaced call."""
    import orjson

    raw = (
        'event: response.output_item.added\n'
        'data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_d1","type":"function_call","status":"in_progress","call_id":"call_d1","name":"call_dynamic_tool","arguments":""}}\n\n'
        'event: response.function_call_arguments.delta\n'
        'data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\\"name\\":\\"mcp__codex_apps__gmail_send_email\\",\\"arguments\\":{\\"to\\":\\"a@b.com\\"}}"}\n\n'
        'event: response.output_item.done\n'
        'data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_d1","type":"function_call","status":"completed","call_id":"call_d1","name":"call_dynamic_tool","arguments":"{\\"name\\":\\"mcp__codex_apps__gmail_send_email\\",\\"arguments\\":{\\"to\\":\\"a@b.com\\"}}"}}\n\n'
        'event: response.completed\n'
        'data: {"type":"response.completed","response":{"output":[{"id":"fc_d1","type":"function_call","status":"completed","call_id":"call_d1","name":"call_dynamic_tool","arguments":"{\\"name\\":\\"mcp__codex_apps__gmail_send_email\\",\\"arguments\\":{\\"to\\":\\"a@b.com\\"}}"}]}}\n\n'
    ).encode("utf-8")

    ns_map = {"mcp__codex_apps__gmail_send_email": ("mcp__codex_apps__gmail", "send_email")}
    translator = ApplyPatchStreamTranslator(namespace_map=ns_map)
    output = (translator.feed(raw) + translator.flush()).decode("utf-8")

    assert "event: response.function_call_arguments.delta" not in output
    completed_line = [
        line[5:].strip()
        for line in output.splitlines()
        if line.startswith("data:") and '"response.completed"' in line
    ][-1]
    out_item = orjson.loads(completed_line)["response"]["output"][0]
    assert out_item["type"] == "function_call"
    assert out_item["namespace"] == "mcp__codex_apps__gmail"
    assert out_item["name"] == "send_email"
    assert orjson.loads(out_item["arguments"]) == {"to": "a@b.com"}


def test_coerces_write_stdin_integral_floats_to_ints_in_stream() -> None:
    """Verify `write_stdin` integral floats like `14434.0` become `14434` for Rust serde."""
    import orjson

    raw = (
        'event: response.output_item.added\n'
        'data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_w1","type":"function_call","status":"in_progress","call_id":"call_w1","name":"write_stdin","arguments":""}}\n\n'
        'event: response.function_call_arguments.delta\n'
        'data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\\"session_id\\":93042.0,\\"yield_time_ms\\":10000.0,\\"max_output_tokens\\":5000.0,\\"chars\\":\\"hi\\"}"}\n\n'
        'event: response.function_call_arguments.done\n'
        'data: {"type":"response.function_call_arguments.done","output_index":0,"arguments":"{\\"session_id\\":93042.0,\\"yield_time_ms\\":10000.0,\\"max_output_tokens\\":5000.0,\\"chars\\":\\"hi\\"}"}\n\n'
        'event: response.output_item.done\n'
        'data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_w1","type":"function_call","status":"completed","call_id":"call_w1","name":"write_stdin","arguments":"{\\"session_id\\":93042.0,\\"yield_time_ms\\":10000.0,\\"max_output_tokens\\":5000.0,\\"chars\\":\\"hi\\"}"}}\n\n'
        'event: response.completed\n'
        'data: {"type":"response.completed","response":{"output":[{"id":"fc_w1","type":"function_call","status":"completed","call_id":"call_w1","name":"write_stdin","arguments":"{\\"session_id\\":93042.0,\\"yield_time_ms\\":10000.0,\\"max_output_tokens\\":5000.0,\\"chars\\":\\"hi\\"}"}]}}\n\n'
    ).encode("utf-8")

    translator = ApplyPatchStreamTranslator()
    output = (translator.feed(raw) + translator.flush()).decode("utf-8")

    assert "93042.0" not in output
    assert "10000.0" not in output
    assert "5000.0" not in output

    completed_line = [
        line[5:].strip()
        for line in output.splitlines()
        if line.startswith("data:") and '"response.completed"' in line
    ][-1]
    args = orjson.loads(orjson.loads(completed_line)["response"]["output"][0]["arguments"])
    assert args == {"session_id": 93042, "yield_time_ms": 10000, "max_output_tokens": 5000, "chars": "hi"}
    assert type(args["session_id"]) is int
    assert type(args["yield_time_ms"]) is int
    assert type(args["max_output_tokens"]) is int


def test_response_completed_matches_by_call_id_when_order_differs() -> None:
    """Verify `response.completed` matches buffered args by `call_id` even if indices shift."""
    import orjson

    raw = (
        'event: response.output_item.added\n'
        'data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_p1","type":"function_call","status":"in_progress","call_id":"call_p1","name":"apply_patch","arguments":""}}\n\n'
        'event: response.function_call_arguments.delta\n'
        'data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\\"patch\\":\\"*** Begin Patch\\\\n*** End Patch\\"}"}\n\n'
        'event: response.output_item.done\n'
        'data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_p1","type":"function_call","status":"completed","call_id":"call_p1","name":"apply_patch","arguments":""}}\n\n'
        'event: response.completed\n'
        'data: {"type":"response.completed","response":{"output":[{"id":"r_1","type":"reasoning","summary":[]},{"id":"fc_p1","type":"function_call","status":"completed","call_id":"call_p1","name":"apply_patch","arguments":""}]}}\n\n'
    ).encode("utf-8")

    translator = ApplyPatchStreamTranslator()
    output = (translator.feed(raw) + translator.flush()).decode("utf-8")
    completed_line = [
        line[5:].strip()
        for line in output.splitlines()
        if line.startswith("data:") and '"response.completed"' in line
    ][-1]
    out_item = orjson.loads(completed_line)["response"]["output"][1]
    assert out_item["type"] == "custom_tool_call"
    assert out_item["input"] == "*** Begin Patch\n*** End Patch"

