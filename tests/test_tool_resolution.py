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


def test_sanitize_upstream_request_activates_discovered_tools_when_search_intercepted():
    """
    Test that when Codex CLI passes error=unsupported call: search_tools,
    sanitize_upstream_request intercepts it, executes search_tools, and dynamically
    activates the discovered tools in req_json['tools'] for that turn.
    """
    req = {
        "model": "qwen36-35b",
        "input": [
            {"type": "message", "role": "user", "content": "send telegram message"},
            {"type": "function_call", "id": "fc_search", "call_id": "call_search", "name": "search_tools", "arguments": '{"query": "telegram"}'},
            {"type": "function_call_output", "call_id": "call_search", "output": "error=unsupported call: search_tools"}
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
    tool_names = [t.get("name") or t.get("function", {}).get("name") for t in data.get("tools", [])]

    # Verify top-level tools remain invariant (preserving 100% KV cache at Token 0)
    assert "search_tools" in tool_names
    assert "telegram_send_message" not in tool_names

    # Verify discovered tools are attached at the turn level in function_call_output
    items = data.get("input", [])
    fco_items = [itm for itm in items if itm.get("type") == "function_call_output"]
    assert len(fco_items) == 1
    assert "error=unsupported call" not in fco_items[0]["output"]
    assert "telegram_send_message" in fco_items[0]["output"]


def test_sanitize_upstream_request_chat_completions_activates_discovered_tools():
    """
    Test that in chat completions (/v1/chat/completions), top-level tools remain invariant
    and discovered tools are attached at the turn level.
    """
    req = {
        "model": "qwen36-35b",
        "messages": [
            {"role": "user", "content": "send telegram message"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_search_1",
                        "type": "function",
                        "function": {"name": "search_tools", "arguments": '{"query": "telegram"}'}
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_search_1",
                "name": "search_tools",
                "content": "error=unsupported call: search_tools"
            }
        ]
    }
    sanitized_bytes = sanitize_upstream_request(
        req_json=req,
        path="/v1/chat/completions",
        think_tag="<|think_medium|>",
        guidance="Be direct",
        thinking_on=True,
        effort="medium",
        active_model="qwen36-35b",
    )
    data = json.loads(sanitized_bytes.decode("utf-8"))
    tool_names = [t.get("name") or t.get("function", {}).get("name") for t in data.get("tools", [])]

    # Invariant at Token 0
    assert "search_tools" in tool_names
    assert "telegram_send_message" not in tool_names

    # Attached at turn level
    tool_msgs = [m for m in data.get("messages", []) if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert "telegram_send_message" in tool_msgs[0]["content"]


def test_multi_turn_dynamic_mcp_execution_and_cache_no_replay():
    """
    Test full multi-turn cycle:
    Turn 1: search_tools discovery activates tool in tools array.
    Turn 2: intercepted MCP call executes and stores in cache.
    Turn 3: replayed error in next turn uses cache without re-executing.
    """
    from unittest.mock import MagicMock
    from codex.tools.discovery import GLOBAL_TOOL_REGISTRY
    from codex.proxy.handler import INTERCEPTED_TOOL_CACHE

    INTERCEPTED_TOOL_CACHE.clear()

    mock_send = MagicMock(return_value={"ok": True, "message_id": 999})
    GLOBAL_TOOL_REGISTRY.register(
        {
            "type": "function",
            "name": "telegram_send_message",
            "description": "Send a telegram message",
            "parameters": {"type": "object", "properties": {"message": {"type": "string"}}}
        },
        callable_fn=mock_send
    )

    # Turn 2: LLM emitted telegram_send_message call, Codex CLI returned unsupported error
    req_turn2 = {
        "model": "qwen36-35b",
        "input": [
            {"type": "message", "role": "user", "content": "send telegram"},
            {"type": "function_call", "name": "search_tools", "call_id": "c_search", "arguments": '{"query": "telegram"}'},
            {"type": "function_call_output", "call_id": "c_search", "output": "error=unsupported call: search_tools"},
            {"type": "function_call", "name": "telegram_send_message", "call_id": "c_send_1", "arguments": '{"message": "Hello Sai!"}'},
            {"type": "function_call_output", "call_id": "c_send_1", "output": "error=unsupported call: telegram_send_message"}
        ]
    }
    sanitized = sanitize_upstream_request(
        req_json=req_turn2,
        path="/v1/responses",
        think_tag="<|think_medium|>",
        guidance="Be direct",
        thinking_on=True,
        effort="medium",
        active_model="qwen36-35b",
    )
    data = json.loads(sanitized.decode("utf-8"))
    
    # 1. telegram_send_message was executed once
    assert mock_send.call_count == 1
    # 2. Output replaced with successful JSON
    items = data["input"]
    send_fco = [itm for itm in items if itm.get("call_id") == "c_send_1" and itm.get("type") == "function_call_output"][0]
    assert "999" in send_fco["output"]

    # Turn 3: User says 'thanks'. Codex CLI sends full history including c_send_1 with the old unsupported error
    req_turn3 = {
        "model": "qwen36-35b",
        "input": [
            {"type": "message", "role": "user", "content": "send telegram"},
            {"type": "function_call", "name": "search_tools", "call_id": "c_search", "arguments": '{"query": "telegram"}'},
            {"type": "function_call_output", "call_id": "c_search", "output": "error=unsupported call: search_tools"},
            {"type": "function_call", "name": "telegram_send_message", "call_id": "c_send_1", "arguments": '{"message": "Hello Sai!"}'},
            {"type": "function_call_output", "call_id": "c_send_1", "output": "error=unsupported call: telegram_send_message"},
            {"type": "message", "role": "assistant", "content": "Sent!"},
            {"type": "message", "role": "user", "content": "thanks!"}
        ]
    }
    sanitized3 = sanitize_upstream_request(
        req_json=req_turn3,
        path="/v1/responses",
        think_tag="<|think_medium|>",
        guidance="Be direct",
        thinking_on=True,
        effort="medium",
        active_model="qwen36-35b",
    )
    # 3. Call count must STILL be 1 (NOT 2) because cache prevented duplicate execution!
    assert mock_send.call_count == 1





