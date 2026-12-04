import pytest
from codex.tools.subagent_state import SubagentStateStore, SubagentStatus
from codex.config.worker_instructions import get_worker_system_instructions


def test_worker_instructions_contains_search_tools_mandate():
    instructions = get_worker_system_instructions()
    assert "search_tools" in instructions
    assert "call_tool" in instructions
    assert "Worker Subagent" in instructions
    assert "id_slot" not in instructions  # Internal transport details shouldn't leak to prompt


def test_subagent_state_lifecycle():
    store = SubagentStateStore()
    ctx = store.create_agent(task_name="crawler", message="Inspect docs")
    assert ctx.agent_id == "/root/crawler"
    assert ctx.status == SubagentStatus.READY
    assert store.get_agent("/root/crawler") is not None

    store.update_status("/root/crawler", SubagentStatus.IN_PROGRESS)
    assert store.get_agent("/root/crawler").status == SubagentStatus.IN_PROGRESS

    store.set_result("/root/crawler", "Found 3 endpoints")
    assert store.get_agent("/root/crawler").status == SubagentStatus.COMPLETED
    assert store.get_agent("/root/crawler").result == "Found 3 endpoints"


def test_subagent_wait_any_timeout():
    store = SubagentStateStore()
    ctx = store.create_agent(task_name="slow_task", message="Do long job")
    # Waiting on an incomplete agent with small timeout should return completed=False
    completed_agent = store.wait_any(timeout_seconds=0.05)
    assert completed_agent is None


def test_subagent_wait_any_completion():
    store = SubagentStateStore()
    ctx = store.create_agent(task_name="fast_task", message="Do fast job")
    store.set_result("/root/fast_task", "Done quickly")
    completed_agent = store.wait_any(timeout_seconds=0.5)
    assert completed_agent is not None
    assert completed_agent.agent_id == "/root/fast_task"


def test_subagent_wait_any_consumes_event_for_subsequent_agents():
    store = SubagentStateStore()
    store.create_agent(task_name="agent_1", message="First")
    store.create_agent(task_name="agent_2", message="Second")
    store.set_result("/root/agent_1", "First done")

    first = store.wait_any(timeout_seconds=0.2)
    assert first is not None and first.agent_id == "/root/agent_1"

    # Calling wait_any again while agent_2 is still pending must NOT re-return agent_1
    pending = store.wait_any(timeout_seconds=0.05)
    assert pending is None

    store.set_result("/root/agent_2", "Second done")
    second = store.wait_any(timeout_seconds=0.2)
    assert second is not None and second.agent_id == "/root/agent_2"

