"""
Codex Proxy Thinking State & Reasoning Control.

Features:
- Thinking toggle: 'think on', 'think off', 'think stop'
- Reasoning effort levels: 'low', 'medium', 'high', 'xhigh'
- Prompt guidance injection based on active reasoning tier
- Interception of session control commands
- Persists cleanly in %APPDATA%/Assistant/.thinking_state.json
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from codex.config.storage import get_appdata_dir

_STATE_LOCK = threading.RLock()


def _get_state_file() -> Path:
    """Return path to persisted thinking state JSON file in AppData."""
    return get_appdata_dir() / ".thinking_state.json"


DEFAULT_THINKING_STATE: Dict[str, Any] = {
    "enable_thinking": True,
    "reasoning_effort": "high",
    "auto_compact_limit": 64000,
    "context_window": 115200,
}


def get_thinking_state() -> Dict[str, Any]:
    """Return current thinking state dict."""
    state = dict(DEFAULT_THINKING_STATE)
    state_file = _get_state_file()
    if state_file.exists():
        try:
            stored = json.loads(state_file.read_text(encoding="utf-8"))
            state.update(stored)
        except Exception:
            pass
    return state


def update_thinking_state(updates: Dict[str, Any]) -> None:
    """Persist thinking state atomically."""
    with _STATE_LOCK:
        state = get_thinking_state()
        state.update(updates)
        state_file = _get_state_file()
        try:
            state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
        except Exception as e:
            sys.stderr.write(f"[Proxy Warning] Could not save thinking state: {e}\n")


def sync_config_reasoning_effort(effort: str) -> None:
    """Sync model_reasoning_effort into %APPDATA%/Assistant/config.toml."""
    from codex.config.storage import get_config_path
    cfg = get_config_path()
    if not cfg.exists():
        return
    try:
        content = cfg.read_text(encoding="utf-8")
        lines = []
        found = False
        for line in content.splitlines():
            if line.strip().startswith("model_reasoning_effort ="):
                lines.append(f'model_reasoning_effort = "{effort}"')
                found = True
            else:
                lines.append(line)
        if not found:
            new_lines = []
            for line in lines:
                new_lines.append(line)
                if line.strip().startswith("model_provider ="):
                    new_lines.append(f'model_reasoning_effort = "{effort}"')
                    found = True
            if not found:
                new_lines.insert(0, f'model_reasoning_effort = "{effort}"')
            lines = new_lines
        cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        pass


def get_thinking_enabled() -> bool:
    """Return True if thinking mode is currently active."""
    return bool(get_thinking_state().get("enable_thinking", True))


def set_thinking_enabled(enabled: bool) -> None:
    """Toggle thinking mode and sync profile."""
    val = bool(enabled)
    update_thinking_state({"enable_thinking": val})
    effort = get_reasoning_effort() if val else "none"
    sync_config_reasoning_effort(effort)


def get_reasoning_effort() -> str:
    """Return active reasoning effort level (low, medium, high, xhigh)."""
    return str(get_thinking_state().get("reasoning_effort", "high")).lower()


def set_reasoning_effort(effort: str) -> str:
    """Set reasoning effort tier and sync profile."""
    norm = effort.strip().lower()
    if norm in ("med", "mid"):
        norm = "medium"
    elif norm in ("extra", "extra-high", "very-high"):
        norm = "xhigh"
    elif norm not in ("low", "medium", "high", "xhigh"):
        norm = "high"

    update_thinking_state({"reasoning_effort": norm, "enable_thinking": True})
    sync_config_reasoning_effort(norm)
    return norm


def get_reasoning_prompt_guidance(effort: Optional[str] = None) -> str:
    """Return guidance instruction based on active reasoning effort."""
    if not get_thinking_enabled():
        return (
            "Thinking mode is DISABLED. Do not emit <think> tags or internal reasoning steps. "
            "Provide the final direct answer immediately."
        )

    tier = (effort or get_reasoning_effort()).lower()
    if tier == "low":
        return (
            "Reasoning budget: LOW (<150 tokens). Keep internal thinking minimal and brief. "
            "Reach conclusions quickly and provide direct output."
        )
    elif tier == "medium":
        return (
            "Reasoning budget: MEDIUM (~300-450 tokens). Moderate deliberation for balanced "
            "speed and depth. Cover key steps then answer."
        )
    elif tier == "xhigh":
        return (
            "Reasoning budget: EXTRA HIGH. Perform deep multi-step verification, challenge assumptions, "
            "and rigorously test edge cases before concluding."
        )
    else:  # high (default)
        return (
            "Reasoning budget: HIGH (~600-900 tokens). Comprehensive, thorough reasoning. "
            "Analyze thoroughly, address edge cases, then respond."
        )


def clean_command_text(raw_text: str) -> str:
    """Strip XML wrappers (e.g. environment_context) and leading prompt noise."""
    if not isinstance(raw_text, str):
        return ""
    # Strip <environment_context>...</environment_context>
    cleaned = re.sub(r"<environment_context>[\s\S]*?</environment_context>", "", raw_text, flags=re.IGNORECASE)
    # Strip other XML wrapper tags
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    # Strip slash commands (/think status, !status) and normalize whitespace
    cleaned = re.sub(r"^[!/]+", "", cleaned.strip().lower()).strip()
    return cleaned


_CONTROL_COMMANDS = frozenset({
    "status", "think status", "thinking status", "think state", "model status",
    "think", "thinking", "toggle think",
    "think on", "thinking on", "turn on thinking", "enable thinking", "thinking: on", "think: on",
    "think off", "thinking off", "turn off thinking", "disable thinking", "no thinking", "fast",
    "think stop", "stop thinking", "stop think",
    "think low", "think med", "think medium", "think high", "think xhigh",
})


def is_session_control_command(raw_text: str) -> bool:
    """Check if input text is a thinking control command."""
    cleaned = clean_command_text(raw_text)
    return cleaned in _CONTROL_COMMANDS


def check_session_control_command(raw_text: str) -> Optional[Tuple[bool, str]]:
    """
    Handle thinking session control commands.
    Returns: (is_handled, response_message) or None
    """
    cmd = clean_command_text(raw_text)
    if not cmd or cmd not in _CONTROL_COMMANDS:
        return None

    if cmd in ("think on", "thinking on", "turn on thinking", "enable thinking", "thinking: on", "think: on"):
        set_thinking_enabled(True)
        set_reasoning_effort("high")
        return True, "[Thinking Control] Thinking mode is now ON. Reasoning effort dynamically updated to HIGH in real time."

    if cmd in ("think off", "thinking off", "turn off thinking", "disable thinking", "no thinking", "fast", "think stop", "stop thinking", "stop think"):
        set_thinking_enabled(False)
        return True, "[Thinking Control] Thinking mode is now OFF (THINK STOP). Reasoning effort dynamically updated to NONE in real time."

    if cmd == "think low":
        set_reasoning_effort("low")
        return True, "[Thinking Control] Reasoning effort dynamically updated to LOW (brief thinking, rapid output) in real time."

    if cmd in ("think med", "think medium"):
        set_reasoning_effort("medium")
        return True, "[Thinking Control] Reasoning effort dynamically updated to MEDIUM (balanced reasoning & speed) in real time."

    if cmd == "think high":
        set_reasoning_effort("high")
        return True, "[Thinking Control] Reasoning effort dynamically updated to HIGH (thorough, in-depth analysis) in real time."

    if cmd == "think xhigh":
        set_reasoning_effort("xhigh")
        return True, "[Thinking Control] Reasoning effort dynamically updated to EXTRA HIGH (exhaustive reasoning) in real time."

    if cmd in ("status", "think status", "thinking status", "think state", "model status", "think", "thinking"):
        state = get_thinking_state()
        enabled = state.get("enable_thinking", True)
        effort = state.get("reasoning_effort", "high")
        status_line = "ENABLED" if enabled else "DISABLED (THINK STOP)"
        config_effort = effort if enabled else "none"
        return True, (
            f"[Thinking Control & Model Status]\n"
            f"  - Thinking Mode   : {status_line}\n"
            f"  - Reasoning Effort: {effort.upper()} (live config: {config_effort})\n"
            f"  - Real-Time Sync  : Dynamically synchronized to %APPDATA%\\Assistant\\config.toml\n"
            f"  - Guidance        : {get_reasoning_prompt_guidance(effort)}"
        )

    if cmd == "toggle think":
        new_val = not get_thinking_enabled()
        set_thinking_enabled(new_val)
        status_str = "ENABLED" if new_val else "DISABLED (THINK STOP)"
        return True, f"[Thinking Control] Thinking mode toggled to {status_str}."

    return None
