"""
Autonomous Worker Subagent Loop.

Runs isolated subagent turns targeting Kaggle GPU Slot 1 (id_slot: 1)
with full dynamic tool discovery (search_tools) and non-blocking execution.
"""
from __future__ import annotations

import json
import os
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional

from codex.config.worker_instructions import get_worker_system_instructions
from codex.tools.discovery import execute_tool, search_tools, _load_core_tools_catalog
from codex.tools.schemas import SEARCH_TOOLS_TOOL, CALL_TOOL_TOOL
from codex.tools.subagent_state import (
    GLOBAL_SUBAGENT_STORE,
    SubagentContext,
    SubagentStateStore,
    SubagentStatus,
)


def call_upstream_slot(payload: Dict[str, Any], url: str = "http://127.0.0.1:8000/v1/chat/completions") -> Dict[str, Any]:
    """
    Sends an inference completion request to local proxy / upstream,
    strictly stamped with id_slot: 1 to isolate KV cache on Kaggle Slot 1.
    """
    payload["id_slot"] = 1

    req_data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=req_data,
        headers={"Content-Type": "application/json", "X-Subagent-Execution": "true"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        detail = f"{e} | {err_body}" if err_body else str(e)
        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": f"Subagent upstream HTTP error: {detail}",
                }
            }]
        }
    except urllib.error.URLError as e:
        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": f"Subagent upstream error: {e}",
                }
            }]
        }


def _resolve_subagent_tools(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Dynamically discover tools discovered in conversation history.
    Starts at Token 0 with only search_tools and call_tool.
    """
    active_tools: Dict[str, Dict[str, Any]] = {
        "search_tools": SEARCH_TOOLS_TOOL,
        "call_tool": CALL_TOOL_TOOL,
    }

    core_catalog = _load_core_tools_catalog()

    for msg in messages:
        # Check tool execution results from search_tools
        if msg.get("role") == "tool":
            content = msg.get("content", "")
            try:
                parsed = json.loads(content) if isinstance(content, str) else content
                if isinstance(parsed, dict) and "tools" in parsed and isinstance(parsed["tools"], list):
                    for t in parsed["tools"]:
                        t_name = t.get("name") or (t.get("function", {}).get("name") if isinstance(t.get("function"), dict) else None)
                        if t_name and t_name in core_catalog:
                            active_tools[t_name] = core_catalog[t_name]
            except Exception:
                pass

    return list(active_tools.values())


def execute_subagent_loop(
    agent_id: str,
    store: Optional[SubagentStateStore] = None,
    max_turns: int = 15,
    upstream_url: str = "http://127.0.0.1:8000/v1/chat/completions",
) -> None:
    """
    Executes the multi-turn autonomous tool execution loop for a spawned subagent.
    """
    state_store = store or GLOBAL_SUBAGENT_STORE
    ctx = state_store.get_agent(agent_id)
    if not ctx:
        return

    state_store.update_status(agent_id, SubagentStatus.IN_PROGRESS)

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": get_worker_system_instructions()},
        {"role": "user", "content": f"Task Assignment ({ctx.task_name}): {ctx.initial_message}"},
    ]

    for turn in range(max_turns):
        # Check if agent was interrupted
        current_ctx = state_store.get_agent(agent_id)
        if current_ctx and current_ctx.status == SubagentStatus.INTERRUPTED:
            break

        # Check for any queued follow-up messages in inbox
        if current_ctx and current_ctx.inbox:
            while current_ctx.inbox:
                followup = current_ctx.inbox.pop(0)
                messages.append({"role": "user", "content": f"Follow-up Guidance: {followup}"})

        tools = _resolve_subagent_tools(messages)

        payload = {
            "model": "qwen",
            "messages": messages,
            "tools": tools,
            "id_slot": 1,
            "stream": False,
        }

        resp = call_upstream_slot(payload, url=upstream_url)
        choices = resp.get("choices", [])
        if not choices:
            state_store.set_result(agent_id, "Worker terminated: No response from model.")
            return

        choice = choices[0]
        msg = choice.get("message", {})
        messages.append(msg)

        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            # Model finished turn with textual synthesis
            content = msg.get("content") or ""
            state_store.set_result(agent_id, content)
            return

        # Execute returned tool calls
        for tc in tool_calls:
            fn = tc.get("function", {})
            fn_name = fn.get("name") or tc.get("name", "")
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args_dict = json.loads(raw_args)
                except Exception:
                    args_dict = {}
            else:
                args_dict = raw_args or {}

            # Execute tool and cap output to protect Slot 1 context window
            tool_output = str(execute_tool(fn_name, args_dict) or "")
            if len(tool_output) > 24000:
                tool_output = tool_output[:24000] + "\n...[output truncated to protect context limit]..."

            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("id", f"call_{fn_name}"),
                "name": fn_name,
                "content": tool_output,
            })

    # If exceeded max turns
    if ctx.status == SubagentStatus.IN_PROGRESS:
        state_store.set_result(agent_id, "Worker completed max turns without final synthesis.")
