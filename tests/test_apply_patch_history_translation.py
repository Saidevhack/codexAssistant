import json
import pytest
from codex.proxy.handler import sanitize_upstream_request

SAMPLE_PATCH = """*** Begin Patch
*** Update File: demo.py
@@
-print("old")
+print("new")
*** End Patch
"""

def _call_sanitize(req_json, path="/v1/responses"):
    sanitize_upstream_request(
        req_json,
        path=path,
        think_tag="<|think_high|>",
        guidance="Reasoning: HIGH",
        thinking_on=True,
        effort="high",
        active_model="qwen36-35b",
    )

def test_custom_tool_call_in_input_translated_to_upstream_function_call():
    req_json = {
        "model": "gpt-4o",
        "input": [
            {
                "type": "custom_tool_call",
                "id": "ctc_001",
                "call_id": "call_patch_001",
                "name": "apply_patch",
                "input": SAMPLE_PATCH,
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call_patch_001",
                "output": "Success. Modified the following files:\nM demo.py\n",
            }
        ]
    }

    _call_sanitize(req_json, path="/v1/responses")
    
    clean_input = req_json.get("input", [])
    assert len(clean_input) == 2
    
    # Item 0 should be function_call (rewrapped to call_tool for KV cache)
    item0 = clean_input[0]
    assert item0["type"] == "function_call"
    assert item0["name"] in ("apply_patch", "call_tool")
    parsed_args = json.loads(item0["arguments"])
    if item0["name"] == "call_tool":
        assert parsed_args["tool_name"] == "apply_patch"
        assert "demo.py" in parsed_args["arguments"]
    else:
        assert parsed_args == {"input": SAMPLE_PATCH}
    
    # Item 1 should be function_call_output preserving the client output without server re-execution
    item1 = clean_input[1]
    assert item1["type"] == "function_call_output"
    assert item1["call_id"] == "call_patch_001"
    assert "Success. Modified the following files" in item1["output"]
    assert "M demo.py" in item1["output"]

def test_apply_patch_not_executed_on_server():
    # If client sends an output for apply_patch, the server proxy must NEVER execute it locally
    req_json = {
        "model": "gpt-4o",
        "input": [
            {
                "type": "custom_tool_call",
                "id": "ctc_002",
                "call_id": "call_patch_002",
                "name": "apply_patch",
                "input": SAMPLE_PATCH,
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call_patch_002",
                "output": "Success. Modified the following files:\nM demo.py\n",
            }
        ]
    }
    
    import codex.tools.discovery
    executed = []
    orig_exec = codex.tools.discovery.execute_tool
    
    def mock_exec(name, args):
        executed.append(name)
        return orig_exec(name, args)
        
    codex.tools.discovery.execute_tool = mock_exec
    try:
        _call_sanitize(req_json, path="/v1/responses")
        assert "apply_patch" not in executed, "apply_patch must NOT be executed on the server side!"
    finally:
        codex.tools.discovery.execute_tool = orig_exec


def test_rewrap_cached_val_missing_tool_name():
    # If cache has raw args without tool_name, rewrap must ensure tool_name is present
    from codex.proxy.handler import rewrap_history_tool_calls

    fake_cache = {"call_exec_001": json.dumps({"cmd": "npm test"})}
    req = {
        "input": [
            {
                "type": "function_call",
                "call_id": "call_exec_001",
                "name": "exec_command",
                "arguments": json.dumps({"cmd": "npm test"})
            }
        ]
    }
    rewrap_history_tool_calls(req, raw_call_cache=fake_cache)
    item = req["input"][0]
    assert item["name"] == "call_tool"
    parsed = json.loads(item["arguments"])
    assert parsed["tool_name"] == "exec_command"
    assert parsed["arguments"] == {"cmd": "npm test"}


def test_instructions_enforce_read_before_patch():
    from pathlib import Path
    instr_path = Path(__file__).parent.parent / "codex" / "config" / "instructions.md"
    content = instr_path.read_text(encoding="utf-8").lower()
    assert "read-before-patch" in content
    assert "apply_patch" in content
    assert "git grep" in content or "select-string" in content
    assert "never dump entire file" in content or "never dump whole file" in content or "dump" in content


def test_instructions_mandate_proactive_web_research():
    from pathlib import Path
    instr_path = Path(__file__).parent.parent / "codex" / "config" / "instructions.md"
    content = instr_path.read_text(encoding="utf-8").lower()
    assert "web_search" in content or "web research" in content
    assert "training data" in content
    assert "hallucinat" in content or "guessing" in content or "guess" in content


def test_instructions_enforce_check_and_proceed():
    from pathlib import Path
    instr_path = Path(__file__).parent.parent / "codex" / "config" / "instructions.md"
    content = instr_path.read_text(encoding="utf-8").lower()
    assert "check-and-proceed" in content or "check and proceed" in content
    assert "verify" in content or "verification" in content
    assert "never blindly proceed" in content or "never proceed without" in content






def test_apply_patch_not_executed_even_if_output_empty():
    req_json = {
        "model": "gpt-4o",
        "input": [
            {
                "type": "custom_tool_call",
                "id": "ctc_003",
                "call_id": "call_patch_003",
                "name": "apply_patch",
                "input": SAMPLE_PATCH,
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call_patch_003",
                "output": "",
            }
        ]
    }
    
    import codex.tools.discovery
    executed = []
    orig_exec = codex.tools.discovery.execute_tool
    
    def mock_exec(name, args):
        executed.append(name)
        return orig_exec(name, args)
        
    codex.tools.discovery.execute_tool = mock_exec
    try:
        _call_sanitize(req_json, path="/v1/responses")
        assert "apply_patch" not in executed, "apply_patch must NEVER be executed on server even if output is empty!"
    finally:
        codex.tools.discovery.execute_tool = orig_exec


def test_rewrap_cached_val_missing_tool_name():
    # If cache has raw args without tool_name, rewrap must ensure tool_name is present
    from codex.proxy.handler import rewrap_history_tool_calls

    fake_cache = {"call_exec_001": json.dumps({"cmd": "npm test"})}
    req = {
        "input": [
            {
                "type": "function_call",
                "call_id": "call_exec_001",
                "name": "exec_command",
                "arguments": json.dumps({"cmd": "npm test"})
            }
        ]
    }
    rewrap_history_tool_calls(req, raw_call_cache=fake_cache)
    item = req["input"][0]
    assert item["name"] == "call_tool"
    parsed = json.loads(item["arguments"])
    assert parsed["tool_name"] == "exec_command"
    assert parsed["arguments"] == {"cmd": "npm test"}


def test_instructions_enforce_read_before_patch():
    from pathlib import Path
    instr_path = Path(__file__).parent.parent / "codex" / "config" / "instructions.md"
    content = instr_path.read_text(encoding="utf-8").lower()
    assert "read-before-patch" in content
    assert "apply_patch" in content
    assert "git grep" in content or "select-string" in content
    assert "never dump entire file" in content or "never dump whole file" in content or "dump" in content


def test_instructions_mandate_proactive_web_research():
    from pathlib import Path
    instr_path = Path(__file__).parent.parent / "codex" / "config" / "instructions.md"
    content = instr_path.read_text(encoding="utf-8").lower()
    assert "web_search" in content or "web research" in content
    assert "training data" in content
    assert "hallucinat" in content or "guessing" in content or "guess" in content


def test_instructions_enforce_check_and_proceed():
    from pathlib import Path
    instr_path = Path(__file__).parent.parent / "codex" / "config" / "instructions.md"
    content = instr_path.read_text(encoding="utf-8").lower()
    assert "check-and-proceed" in content or "check and proceed" in content
    assert "verify" in content or "verification" in content
    assert "never blindly proceed" in content or "never proceed without" in content




