import json
from codex.proxy.handler import sanitize_upstream_request
from codex.tools.discovery import GLOBAL_TOOL_REGISTRY

def test_codex_cli_native_execution_output_preserved():
    # When Codex CLI executes exec_command, it returns the real command execution output
    req = {
        "model": "qwen36-35b",
        "tools": [
            {
                "type": "function",
                "name": "exec_command",
                "description": "Runs a shell command in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"]
                }
            }
        ],
        "input": [
            {"type": "message", "role": "user", "content": "run dir"},
            {"type": "function_call", "id": "fc_exec_1", "call_id": "call_exec_1", "name": "exec_command", "arguments": '{"cmd": "dir"}'},
            {
                "type": "function_call_output",
                "call_id": "call_exec_1",
                "output": "Directory: C:\\Users\\teja9\nVolume in drive C has no label.\n01/01/2026  12:00 PM    <DIR>          ."
            }
        ]
    }

    sanitized_bytes = sanitize_upstream_request(
        req_json=req,
        path="/v1/responses",
        think_tag="<|think_medium|>",
        guidance="Be direct",
        thinking_on=True,
        effort="medium",
        active_model="qwen36-35b",
        remote_base="https://example.com",
        auth_key="test-key",
    )
    data = json.loads(sanitized_bytes.decode("utf-8"))

    # Verify that the native CLI execution output is preserved verbatim
    items = data.get("input", [])
    fco = [itm for itm in items if itm.get("type") == "function_call_output"][0]
    assert "Directory: C:\\Users\\teja9" in fco["output"]
    # search_tools and native exec_command are available, MCP tools remain deferred
    tool_names = [t.get("name") or t.get("function", {}).get("name") for t in data.get("tools", [])]
    assert "search_tools" in tool_names
    assert "exec_command" in tool_names
    assert "subagent_delegate" not in tool_names


def test_mcp_tool_execution_routed_to_python_callable():
    req = {
        "model": "qwen36-35b",
        "input": [
            {"type": "message", "role": "user", "content": "inspect codebase"},
            {"type": "function_call", "id": "fc_sub_1", "call_id": "call_sub_1", "name": "subagent_inspect", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "call_sub_1",
                "output": "error=unsupported call: subagent_inspect"
            }
        ]
    }

    sanitized_bytes = sanitize_upstream_request(
        req_json=req,
        path="/v1/responses",
        think_tag="<|think_medium|>",
        guidance="Be direct",
        thinking_on=True,
        effort="medium",
        active_model="qwen36-35b",
        remote_base="https://example.com",
        auth_key="test-key",
    )
    data = json.loads(sanitized_bytes.decode("utf-8"))

    # Verify that the MCP tool was executed by Python callable and replaced the error
    items = data.get("input", [])
    fco = [itm for itm in items if itm.get("type") == "function_call_output"][0]
    assert "error=unsupported call" not in fco["output"]
    assert "codexAssistant" in fco["output"]
