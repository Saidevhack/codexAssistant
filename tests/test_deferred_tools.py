import json
from codex.tools.discovery import execute_custom_tool, resolve_active_tools_for_request, GLOBAL_TOOL_REGISTRY
from codex.proxy.stream import extract_leaked_tools

def test_initial_system_tools_includes_native_and_defers_mcp():
    # When client tools are registered, native operational tools and search_tools are available immediately at Token 0,
    # while dynamic MCP tools remain strictly deferred until discovered via search_tools.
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
    initial_history = [
        {"type": "message", "role": "user", "content": "run command"},
    ]
    tools = resolve_active_tools_for_request(initial_history, is_responses_api=True)
    tool_names = [t.get("name") or t.get("function", {}).get("name") for t in tools]
    
    assert "search_tools" in tool_names
    assert "exec_command" in tool_names
    assert "subagent_delegate" not in tool_names
    assert "web_search" not in tool_names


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


def test_search_tools_bm25_matches_registered_tools():
    from codex.tools.discovery import search_tools
    res = search_tools("shell command")
    match_names = [m["name"] for m in res.get("matches", [])]
    assert "exec_command" in match_names

    res_mcp = search_tools("whatsapp status")
    match_mcp = [m["name"] for m in res_mcp.get("matches", [])]
    assert "whatsapp_get_status" in match_mcp


def test_sanitize_json_arguments_deduplicates_duplicate_keys():
    from codex.proxy.stream import sanitize_json_arguments
    raw_with_dups = '{"cmd": "dir", "workdir": "C:\\\\", "shell": "powershell", "workdir": "C:\\\\Users"}'
    cleaned = sanitize_json_arguments(raw_with_dups)
    assert cleaned.count('"workdir"') == 1
    parsed = json.loads(cleaned)
    assert parsed["workdir"] == "C:\\Users"
    assert parsed["cmd"] == "dir"
