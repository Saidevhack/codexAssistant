import json
from codex.tools.discovery import execute_custom_tool, resolve_active_tools_for_request, GLOBAL_TOOL_REGISTRY
from codex.proxy.stream import extract_leaked_tools

def test_initial_system_tools_is_strictly_search_tools():
    # At Token 0 before any discovery, API-level tools MUST strictly remain [search_tools]
    # to guarantee 100% KV cache hit rate at Token 0.
    initial_history = [
        {"type": "message", "role": "user", "content": "run command"},
    ]
    tools = resolve_active_tools_for_request(initial_history, is_responses_api=True)
    tool_names = [t.get("name") or t.get("function", {}).get("name") for t in tools]
    
    assert tool_names == ["search_tools"]


def test_dynamic_activation_of_discovered_tools():
    # Register client tool dynamically as Codex CLI would
    GLOBAL_TOOL_REGISTRY.register_client_tools([
        {
            "type": "function",
            "name": "exec_command",
            "description": "Runs a shell command.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string", "description": "Command string"}},
                "required": ["cmd"]
            }
        }
    ])

    # When search_tools output is in history, discovered tools are dynamically activated
    history_with_search = [
        {"type": "message", "role": "user", "content": "run command"},
        {"type": "function_call", "name": "search_tools", "call_id": "c1", "arguments": '{"query": "exec"}'},
        {"type": "function_call_output", "call_id": "c1", "output": '{"status": "activated", "tools_attached": ["exec_command"]}'}
    ]
    tools = resolve_active_tools_for_request(history_with_search, is_responses_api=True)
    tool_names = [t.get("name") or t.get("function", {}).get("name") for t in tools]
    
    assert "search_tools" in tool_names
    assert "exec_command" in tool_names


def test_search_tools_returns_exact_invocation_syntax():
    # Register client tool
    GLOBAL_TOOL_REGISTRY.register_client_tools([
        {
            "type": "function",
            "name": "exec_command",
            "description": "Runs a shell command.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string", "description": "Command string"}},
                "required": ["cmd"]
            }
        }
    ])

    res_str = execute_custom_tool("search_tools", {"query": "exec_command"})
    res = json.loads(res_str)

    assert res["status"] == "activated"
    # New format: tools_attached list and directive (not old summary/instruction)
    assert "exec_command" in res["tools_attached"]
    assert "NOW ATTACHED" in res["directive"]
    # Must contain clear invocation syntax in match templates
    assert "<tool_call>" in res_str
    assert "<function=exec_command>" in res_str
    assert "<parameter=cmd>" in res_str


def test_extract_leaked_tools_handles_qwen_xml_format():
    model_output = """I will now execute the command to check the files.
<tool_call>
<function=exec_command>
<parameter=cmd>Get-ChildItem</parameter>
</function>
</tool_call>"""
    clean_text, tools = extract_leaked_tools(model_output)
    
    assert len(tools) == 1
    tool_name, args_json = tools[0]
    assert tool_name == "exec_command"
    args = json.loads(args_json)
    assert args["cmd"] == "Get-ChildItem"
    assert clean_text == "I will now execute the command to check the files."
