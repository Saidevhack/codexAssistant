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
    assert "subagent_delegate" in tool_names
    assert "web_search" in tool_names
    assert "telegram_send_message" in tool_names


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


def test_kv_cache_prefix_preservation_across_discovery():
    GLOBAL_TOOL_REGISTRY.register_client_tools([
        {"type": "function", "name": "exec_command", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}
    ])
    # Turn 1
    t1 = resolve_active_tools_for_request([{"type": "message", "role": "user", "content": "search tools"}])
    t1_names = [t.get("name") or t.get("function", {}).get("name") for t in t1]
    
    # Turn 2: search_tools returned subagent_inspect and web_search in history
    history_after_search = [
        {"type": "message", "role": "user", "content": "search tools"},
        {"type": "function_call", "name": "search_tools", "call_id": "c1", "arguments": '{"query": "inspect"}'},
        {"type": "function_call_output", "call_id": "c1", "output": '{"tools_attached": ["subagent_inspect", "web_search"], "status": "activated"}'}
    ]
    t2 = resolve_active_tools_for_request(history_after_search)
    t2_names = [t.get("name") or t.get("function", {}).get("name") for t in t2]
    
    # Top-level tools array remains 100% identical across turns: KV cache prefix is invariant
    assert t1 == t2
    assert t1_names == t2_names
    assert "search_tools" in t1_names
    assert "exec_command" in t1_names
    assert "telegram_send_message" in t1_names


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


def test_sanitize_json_arguments_resolves_and_validates_workdir():
    import os
    from codex.proxy.stream import sanitize_json_arguments

    # 1. Dynamic expansion of ~ to real user home
    cleaned_tilde = sanitize_json_arguments('{"cmd": "dir", "workdir": "~"}')
    parsed_tilde = json.loads(cleaned_tilde)
    expected_home = os.path.abspath(os.path.expanduser("~"))
    assert parsed_tilde["workdir"] == expected_home
    assert os.path.isdir(parsed_tilde["workdir"])

    # 2. Dynamic expansion of environment variable $env:USERPROFILE
    cleaned_env = sanitize_json_arguments('{"cmd": "dir", "workdir": "$env:USERPROFILE"}')
    parsed_env = json.loads(cleaned_env)
    assert os.path.isdir(parsed_env["workdir"])

    # 3. Non-existent directory dropped to allow Codex CLI to safely default to turn cwd
    cleaned_invalid = sanitize_json_arguments('{"cmd": "dir", "workdir": "non_existent_dir_random_987654"}')
    parsed_invalid = json.loads(cleaned_invalid)
    assert "workdir" not in parsed_invalid
    assert parsed_invalid["cmd"] == "dir"

    # 4. Empty or blank workdir dropped
    cleaned_blank = sanitize_json_arguments('{"cmd": "dir", "workdir": "   "}')
    parsed_blank = json.loads(cleaned_blank)
    assert "workdir" not in parsed_blank


def test_collaboration_tools_excluded_from_registration_and_history():
    from codex.tools.discovery import GLOBAL_TOOL_REGISTRY
    from codex.proxy.handler import sanitize_upstream_request

    # 1. Excluded from client tool registration
    incoming = [
        {"type": "function", "function": {"name": "collaboration", "description": "collab tool"}},
        {"type": "function", "function": {"name": "collaboration_mode", "description": "collab mode"}},
        {"type": "function", "function": {"name": "exec_command", "description": "exec command"}},
    ]
    GLOBAL_TOOL_REGISTRY.register_client_tools(incoming)
    assert not GLOBAL_TOOL_REGISTRY.is_client_tool("collaboration")
    assert not GLOBAL_TOOL_REGISTRY.is_client_tool("collaboration_mode")
    assert GLOBAL_TOOL_REGISTRY.is_client_tool("exec_command")

    # 2. Purged from upstream input history
    req = {
        "model": "qwen36-35b",
        "tools": incoming,
        "input": [
            {"type": "message", "role": "user", "content": "review codebase"},
            {"type": "function_call", "id": "fc_collab_1", "call_id": "call_collab_1", "name": "collaboration", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_collab_1", "output": "error=unsupported call: collaboration"},
            {"type": "message", "role": "assistant", "content": "Let me try another approach."},
        ]
    }
    sanitized = sanitize_upstream_request(
        req_json=req,
        path="/v1/responses",
        think_tag="<|think_off|>",
        guidance="Direct",
        thinking_on=False,
        effort="none",
        active_model="qwen36-35b",
        remote_base="https://example.com",
        auth_key="test-key",
    )
    data = json.loads(sanitized.decode("utf-8"))

    # Active tools sent upstream must not contain collaboration
    tool_names = [t.get("name") or t.get("function", {}).get("name") for t in data.get("tools", [])]
    assert "collaboration" not in tool_names
    assert "collaboration_mode" not in tool_names

    # Clean input history must not contain collaboration calls or outputs
    input_items = data.get("input", [])
    for itm in input_items:
        assert itm.get("name") != "collaboration"
        assert "collaboration" not in str(itm.get("output", ""))

