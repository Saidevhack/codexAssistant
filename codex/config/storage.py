"""
CodexAssistant AppData Storage Resolver.

Resolves and maintains the runtime storage directory at %APPDATA%/Assistant:
- sessions/            (active Codex chat sessions)
- skills/              (executable skills like PDF, search, file tools)
- history_store.sqlite (permanent chat turn database)
- config.toml          (dedicated Codex profile)
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional


def get_appdata_dir() -> Path:
    """Resolve the AppData/Assistant runtime root directory."""
    custom = os.environ.get("CODEX_HOME") or os.environ.get("ASSISTANT_APPDATA")
    if custom:
        return Path(custom).resolve()

    appdata = os.environ.get("APPDATA")
    if appdata:
        return (Path(appdata) / "Assistant").resolve()

    return (Path.home() / ".assistant").resolve()


def get_sessions_dir() -> Path:
    """Directory holding active Codex chat sessions."""
    return get_appdata_dir() / "sessions"


def get_skills_dir() -> Path:
    """Directory holding executable skills."""
    return get_appdata_dir() / "skills"


def get_plugins_dir() -> Path:
    """Directory holding active plugins."""
    return get_appdata_dir() / "plugins"


def get_custom_tools_dir() -> Path:
    """Directory holding custom tool definitions."""
    return get_appdata_dir() / "custom_tools"



def get_history_db_path() -> Path:
    """Path to the permanent SQLite chat history database."""
    custom = os.environ.get("CODEX_HISTORY_DB")
    if custom:
        return Path(custom).resolve()
    return get_appdata_dir() / "history_store.sqlite"


def get_config_path() -> Path:
    """Path to the Codex profile config.toml."""
    return get_appdata_dir() / "config.toml"


def get_custom_instructions_path() -> Path:
    """Path to the user-defined authoritative custom instructions file."""
    proj_instr = Path(__file__).parent / "instructions.md"
    if proj_instr.exists():
        return proj_instr
    return get_appdata_dir() / "instructions.md"


def load_authoritative_instructions() -> str:
    """Read user-defined custom system instructions, ignoring Codex internal boilerplate."""
    p = get_custom_instructions_path()
    if p.exists():
        try:
            content = p.read_text(encoding="utf-8").strip()
            if content:
                return content
        except Exception:
            pass
    return ""


def init_storage(sync_profile: bool = True) -> Path:
    """
    Ensure the AppData directory and required subdirectories exist.
    Optionally syncs codex_profile.toml into config.toml.
    """
    root = get_appdata_dir()
    root.mkdir(parents=True, exist_ok=True)
    get_sessions_dir().mkdir(parents=True, exist_ok=True)
    get_skills_dir().mkdir(parents=True, exist_ok=True)
    get_plugins_dir().mkdir(parents=True, exist_ok=True)
    get_custom_tools_dir().mkdir(parents=True, exist_ok=True)


    if sync_profile:
        template = Path(__file__).parent / "codex_profile.toml"
        target = get_config_path()
        if template.exists() and (not target.exists() or target.stat().st_size == 0):
            shutil.copy2(template, target)

    return root
