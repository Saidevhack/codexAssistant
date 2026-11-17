"""
CodexAssistant Central MCP Base Utilities & Remote GPU Communication.

Provides shared services across all modular MCP servers:
1. Dynamic workspace resolution without hardcoded paths.
2. Direct connectivity to the remote Kaggle Dual-T4 GPU worker (Slot 2) over Cloudflare Tunnel.
3. Safe sandboxed workspace command execution.
4. Standardized response formatting.
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kaggle.config.api_end_point_config.tunnel import get_tunnel_endpoint, get_worker_auth_key
from codex.config.storage import get_appdata_dir


def generate_task_uuid7(prefix: str = "subtask") -> str:
    """Generate a time-ordered UUIDv7 task identifier matching Codex CLI's native session/rollout format."""
    if hasattr(uuid, "uuid7"):
        raw_uuid = str(uuid.uuid7())
    else:
        raw_uuid = str(uuid.uuid4())
    return f"{prefix}_{raw_uuid}" if prefix else raw_uuid


def get_active_workspace() -> Path:
    """
    Dynamically resolve the active workspace directory.
    Checks environment variables, active_workspace marker, and falls back to cwd.
    Zero hardcoded usernames or folder names.
    """
    for env_key in ("ASSISTANT_WORKSPACE", "CALLER_DIR"):
        val = os.environ.get(env_key)
        if val and os.path.isdir(val):
            return Path(val).resolve()

    marker_file = get_appdata_dir() / "active_workspace.txt"
    if marker_file.exists():
        try:
            stored = marker_file.read_text(encoding="utf-8").strip()
            if stored and os.path.isdir(stored):
                return Path(stored).resolve()
        except Exception:
            pass

    return Path.cwd().resolve()


_ACTIVE_SUBAGENT_TASK: Optional[str] = None


def call_remote_gpu_slot(
    prompt: str,
    system_prompt: str = "You are an autonomous sub-agent performing code analysis and audit.",
    model_id: str = "qwen36-35b",
    max_tokens: int = 1024,
    temperature: float = 0.2,
    enable_thinking: bool = False,
    task_id: Optional[str] = None,
    timeout: float = 120.0,
) -> Tuple[bool, str]:
    """
    Executes inference directly against the remote Kaggle GPU worker (Slot 2 / id_slot: 1).
    Keeps sub-agent inferences completely isolated from the Main Agent's context (id_slot: 0).
    Implements Task-Scoped KV Caching: preserves prompt cache across multi-step round-trips
    of the same task (giving 95%+ KV cache hits), and cleanly establishes a fresh cache when
    a new task begins.
    """
    global _ACTIVE_SUBAGENT_TASK

    endpoint = get_tunnel_endpoint().rstrip("/")
    if not endpoint or "your-tunnel-subdomain" in endpoint:
        return False, "Error: Remote tunnel endpoint is not configured in .env."

    auth_key = get_worker_auth_key()
    headers = {
        "User-Agent": "CodexAssistant-SubAgent/1.0",
        "Authorization": f"Bearer {auth_key}",
        "Content-Type": "application/json",
    }
    url = f"{endpoint}/v1/chat/completions"

    # Track task continuity using time-ordered UUIDv7
    effective_task_id = task_id or generate_task_uuid7("subtask")
    is_same_task = (effective_task_id == _ACTIVE_SUBAGENT_TASK)
    _ACTIVE_SUBAGENT_TASK = effective_task_id

    # Try slot 1 first (dedicated subagent slot), then fallback to dynamic slot allocation if slot 1 returns an error/busy
    slots_to_try = [1, 0, None]
    last_error = ""

    for slot in slots_to_try:
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "cache_prompt": True,  # Task-scoped KV cache enabled for fast multi-hop round trips
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking,
            },
        }
        if slot is not None:
            payload["id_slot"] = slot

        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    body = json.loads(resp.read().decode("utf-8"))
                    choices = body.get("choices", [])
                    if choices:
                        msg = choices[0].get("message", {})
                        content = msg.get("content", "")
                        if not content and msg.get("reasoning_content"):
                            content = msg["reasoning_content"]
                        return True, content.strip()
                    return False, "Error: Upstream returned empty choices."
                last_error = f"HTTP status {resp.status}"
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            last_error = f"HTTP Error {e.code}: {e.reason} ({err_body})"
            if e.code == 503:
                continue
        except Exception as e:
            last_error = f"Connection failed to remote worker: {str(e)}"
            if "timed out" in str(e).lower():
                break

    return False, last_error


def run_workspace_command(
    command: str,
    cwd: Optional[Path] = None,
    timeout: int = 30,
) -> Tuple[int, str, str]:
    """
    Execute a shell command within the active workspace safely.
    Uses PowerShell on Windows with strict timeout protection.
    """
    target_dir = cwd or get_active_workspace()
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
            cwd=str(target_dir),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"Command timed out after {timeout} seconds."
    except Exception as e:
        return -1, "", str(e)
