from unittest.mock import MagicMock, patch
import pytest
from codex.tools.subagent_state import SubagentStateStore, SubagentStatus
from codex.tools.subagent_runner import execute_subagent_loop


def test_subagent_runner_executes_dynamic_tool_and_completes():
    store = SubagentStateStore()
    ctx = store.create_agent(task_name="audit", message="Check test output")

    # Mock responses simulating:
    # 1. Model searches for a tool
    # 2. Model executes the discovered tool
    # 3. Model returns final synthesis
    mock_responses = [
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "search_tools",
                            "arguments": '{"query": "exec_command"}'
                        }
                    }]
                }
            }]
        },
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "exec_command",
                            "arguments": '{"cmd": "pytest tests/test_subagent_state.py"}'
                        }
                    }]
                }
            }]
        },
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Status: Success\nKey Findings: All subagent state tests passed cleanly."
                }
            }]
        }
    ]

    with patch("codex.tools.subagent_runner.call_upstream_slot") as mock_call:
        mock_call.side_effect = mock_responses
        execute_subagent_loop(ctx.agent_id, store=store, max_turns=5)

    assert ctx.status == SubagentStatus.COMPLETED
    assert "Status: Success" in (ctx.result or "")
    assert mock_call.call_count == 3
    # Verify every call to upstream used slot 1
    for call_item in mock_call.call_args_list:
        payload = call_item.kwargs.get("payload") or (call_item.args[0] if call_item.args else {})
        assert payload.get("id_slot") == 1
