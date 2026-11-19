import json
from codex.tools.discovery import GLOBAL_TOOL_REGISTRY, execute_custom_tool, is_internal_proxy_tool
from codex.proxy.stream import extract_leaked_tools

def test_is_internal_proxy_tool_classification():
    GLOBAL_TOOL_REGISTRY.register_client_tools([
        {"type": "function", "name": "exec_command", "description": "Runs a command."},
        {"type": "function", "name": "apply_patch", "description": "Applies a patch."}
    ])
    assert is_internal_proxy_tool("search_tools") is True
    assert is_internal_proxy_tool("exec_command") is False
    assert is_internal_proxy_tool("apply_patch") is False
    assert is_internal_proxy_tool("web_search") is True
    assert is_internal_proxy_tool("subagent_delegate") is True

def test_internal_tool_execution_produces_valid_continuation():
    res = execute_custom_tool("search_tools", {"query": "web search"})
    data = json.loads(res)
    assert data["status"] == "activated"
    # tools_attached lists the discovered tool names
    assert "web_search" in data["tools_attached"]
    # directive tells the model these tools are NOW ATTACHED and to invoke immediately
    assert "NOW ATTACHED" in data["directive"]
    assert "Do NOT call search_tools again" in data["directive"]
    # Each match must have an invocation_template with XML tool call syntax
    assert any("<tool_call>" in m.get("invocation_template", "") for m in data["matches"])

def test_leaked_tool_detection_distinguishes_internal_vs_client():
    text = "<tool_call>\n<function=web_search>\n<parameter=query>India news</parameter>\n</function>\n</tool_call>"
    clean, tools = extract_leaked_tools(text)
    assert len(tools) == 1
    name, args_str = tools[0]
    assert name == "web_search"
    assert is_internal_proxy_tool(name) is True

    client_text = "<tool_call>\n<function=exec_command>\n<parameter=command>dir</parameter>\n</function>\n</tool_call>"
    clean, client_tools = extract_leaked_tools(client_text)
    assert len(client_tools) == 1
    c_name, c_args = client_tools[0]
    assert c_name == "exec_command"
    assert is_internal_proxy_tool(c_name) is False
