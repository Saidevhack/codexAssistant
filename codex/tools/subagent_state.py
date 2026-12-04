"""
Thread-safe state management for parallel subagents.

Tracks agent lifecycle, mailboxes, execution events, and results.
"""
from __future__ import annotations

import enum
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class SubagentStatus(str, enum.Enum):
    READY = "ready"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


@dataclass
class SubagentContext:
    agent_id: str
    task_name: str
    initial_message: str
    status: SubagentStatus = SubagentStatus.READY
    result: Optional[str] = None
    last_message: Optional[str] = None
    inbox: List[str] = field(default_factory=list)
    outbox: List[str] = field(default_factory=list)
    completion_event: threading.Event = field(default_factory=threading.Event)
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None


class SubagentStateStore:
    """Thread-safe store managing active subagent contexts."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._agents: Dict[str, SubagentContext] = {}

    def create_agent(self, task_name: str, message: str) -> SubagentContext:
        """Create and register a new agent context."""
        with self._lock:
            # Ensure canonical naming /root/<task_name>
            clean_name = task_name.strip("/").split("/")[-1]
            agent_id = f"/root/{clean_name}"
            ctx = SubagentContext(
                agent_id=agent_id,
                task_name=clean_name,
                initial_message=message,
                last_message=message,
            )
            self._agents[agent_id] = ctx
            return ctx

    def get_agent(self, agent_id: str) -> Optional[SubagentContext]:
        """Retrieve an agent context by canonical ID or task name."""
        with self._lock:
            if agent_id in self._agents:
                return self._agents[agent_id]
            for aid, ctx in self._agents.items():
                if ctx.task_name == agent_id:
                    return ctx
            return None

    def update_status(self, agent_id: str, status: SubagentStatus) -> None:
        """Update an agent's status."""
        with self._lock:
            agent = self.get_agent(agent_id)
            if agent:
                agent.status = status
                if status in (SubagentStatus.COMPLETED, SubagentStatus.INTERRUPTED, SubagentStatus.FAILED):
                    agent.completed_at = time.time()
                    agent.completion_event.set()

    def set_result(self, agent_id: str, result: str) -> None:
        """Set agent completion result and trigger completion event."""
        with self._lock:
            agent = self.get_agent(agent_id)
            if agent:
                agent.result = result
                agent.status = SubagentStatus.COMPLETED
                agent.completed_at = time.time()
                agent.completion_event.set()

    def list_agents(self, path_prefix: str = "") -> List[Dict[str, Any]]:
        """List current agents matching optional prefix."""
        with self._lock:
            results = []
            for aid, ctx in self._agents.items():
                if not path_prefix or aid.startswith(path_prefix):
                    results.append({
                        "id": aid,
                        "task_name": ctx.task_name,
                        "status": ctx.status.value,
                        "result": ctx.result,
                        "last_message": ctx.last_message,
                    })
            return results

    def wait_any(self, timeout_seconds: Optional[float] = None) -> Optional[SubagentContext]:
        """
        Wait for any in-progress agent to finish, or until timeout.
        Returns the first completed agent context, or None if timed out.
        """
        if timeout_seconds is None or timeout_seconds <= 0:
            timeout_seconds = 60.0
        start = time.time()
        # Check if an agent is already completed and unconsumed
        with self._lock:
            for ctx in self._agents.values():
                if ctx.status in (SubagentStatus.COMPLETED, SubagentStatus.FAILED, SubagentStatus.INTERRUPTED) and ctx.completion_event.is_set():
                    ctx.completion_event.clear()
                    return ctx

        # Poll with short sleep until timeout
        while time.time() - start < timeout_seconds:
            with self._lock:
                for ctx in self._agents.values():
                    if ctx.completion_event.is_set():
                        ctx.completion_event.clear()
                        return ctx
            time.sleep(0.05)

        return None


# Global singleton store instance
GLOBAL_SUBAGENT_STORE = SubagentStateStore()
