import json
from codex.proxy.handler import sanitize_upstream_request
from codex.tools.discovery import resolve_active_tools_for_request

def test_unsupported_tool_resolution_preserves_native_frames():
    req = {
        "model": "qwen36-35b",
        "input": [
            {"type": "message", "role": "user", "content": "what files?"},
            {"type": "message", "role": "assistant", "content": "Let me inspect the files."},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "subagent_inspect", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "error=unsupported call: subagent_inspect"}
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
    
    # 1. search_tools is active and MCP tools remain deferred until discovered
    tool_names = [t.get("name") or t.get("function", {}).get("name") for t in data.get("tools", [])]
    assert "search_tools" in tool_names
    assert "subagent_delegate" not in tool_names

    # 2. Input must preserve function_call and function_call_output
    items = data.get("input", [])
    fc_items = [itm for itm in items if itm.get("type") == "function_call"]
    fco_items = [itm for itm in items if itm.get("type") == "function_call_output"]
    user_items = [itm for itm in items if itm.get("type") == "message" and itm.get("role") == "user"]
    
    assert len(fc_items) == 1
    assert fc_items[0]["name"] == "subagent_inspect"
    assert len(fco_items) == 1
    # Real output replaced the error
    assert "error=unsupported call" not in fco_items[0]["output"]
    assert "codexAssistant" in fco_items[0]["output"]

    # 3. User message must NOT have [Retrieved Context / Tool Data] appended
    user_content = str(user_items[0]["content"])
    assert "[Retrieved Context / Tool Data]" not in user_content


def test_search_tools_discovers_mcp_servers():
    from codex.tools.discovery import search_tools
    res = search_tools("subagent inspect codebase audit")
    assert res["total_matches"] >= 1
    names = [m["name"] for m in res["matches"]]
    assert any("subagent" in n for n in names)


def test_dynamic_tool_activation_after_search():
    from codex.tools.discovery import resolve_active_tools_for_request, GLOBAL_TOOL_REGISTRY
    
    # Simulate dynamic client tool registration from Codex CLI request
    GLOBAL_TOOL_REGISTRY.register_client_tools([
        {
            "type": "function",
            "name": "exec_command",
            "description": "Runs a shell command in the workspace.",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}
        }
    ])
    
    # Given a history where search_tools discovered exec_command and subagent_inspect
    raw_input = [
        {"type": "message", "role": "user", "content": "check if exec is working"},
        {"type": "function_call", "name": "search_tools", "call_id": "call_1", "arguments": '{"query": "exec"}'},
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": json.dumps({
                "query": "exec",
                "summary": "Discovered capabilities: exec_command, subagent_inspect.",
                "matches": [{"name": "exec_command"}, {"name": "subagent_inspect"}],
                "status": "activated"
            })
        }
    ]
    
    active_tools = resolve_active_tools_for_request(raw_input, is_responses_api=True)
    tool_names = [t.get("name") or t.get("function", {}).get("name") for t in active_tools]
    
    # After search_tools discovers exec_command, it is dynamically activated
    assert "search_tools" in tool_names
    assert "exec_command" in tool_names

    # While discovered tools are retrieved directly through execute_custom_tool with invocation syntax
    from codex.tools.discovery import execute_custom_tool
    res = execute_custom_tool("search_tools", {"query": "exec"})
    assert "exec_command" in res
    assert "<tool_call>" in res


