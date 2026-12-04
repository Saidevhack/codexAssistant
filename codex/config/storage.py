"""
CodexAssistant AppData Storage Resolver.

Resolves and maintains the runtime storage directory at %APPDATA%/Assistant:
- sessions/            (active Codex chat sessions)
- skills/              (executable skills directory)
- plugins/             (active plugins directory)
- history_store.sqlite (permanent chat turn database)
- config.toml          (dedicated Codex profile)
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional


def get_appdata_dir() -> Path:
    """
    Get the dedicated AppData storage directory for the Assistant.
    Defaults to %APPDATA%/Assistant on Windows, or ~/.assistant on POSIX.
    Can be overridden via ASSISTANT_APPDATA_DIR environment variable.
    """
    custom = os.environ.get("ASSISTANT_APPDATA_DIR") or os.environ.get("CODEX_HOME")
    if custom:
        p = Path(custom).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    appdata = os.environ.get("APPDATA")
    if appdata:
        p = Path(appdata) / "Assistant"
    else:
        p = Path.home() / ".assistant"

    p.mkdir(parents=True, exist_ok=True)
    return p


def get_sessions_dir() -> Path:
    """Directory holding active Codex chat sessions."""
    return get_appdata_dir() / "sessions"


def get_skills_dir() -> Path:
    """Path to the executable skills folder."""
    return get_appdata_dir() / "skills"


def get_plugins_dir() -> Path:
    """Path to the runtime plugins directory."""
    return get_appdata_dir() / "plugins"


def get_custom_tools_dir() -> Path:
    """Path to the custom tools directory."""
    return get_appdata_dir() / "custom_tools"


def get_history_db_path() -> Path:
    """Path to the permanent SQLite chat history database."""
    custom = os.environ.get("CODEX_HISTORY_DB")
    if custom:
        return Path(custom).resolve()
    return get_appdata_dir() / "history_store.sqlite"


def get_config_path() -> Path:
    """Path to the active config.toml used by Codex CLI."""
    custom = os.environ.get("CODEX_CONFIG_PATH")
    if custom:
        return Path(custom).resolve()
    return get_appdata_dir() / "config.toml"


def get_authoritative_instructions_path() -> Path:
    """
    Path to the authoritative instructions.md file.
    Prefers the repository copy, falls back to the AppData copy.
    """
    repo_copy = Path(__file__).parent / "instructions.md"
    if repo_copy.exists():
        return repo_copy.resolve()
    appdata_copy = get_appdata_dir() / "instructions.md"
    return appdata_copy.resolve()


def load_authoritative_instructions() -> str:
    """Load the full text of the authoritative instructions.md."""
    path = get_authoritative_instructions_path()
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


def init_storage(sync_profile: bool = True) -> Path:
    """
    Ensure the AppData directory and required subdirectories exist.
    Optionally syncs codex_profile.toml into config.toml.
    """
    root = get_appdata_dir()
    root.mkdir(parents=True, exist_ok=True)
    get_skills_dir().mkdir(parents=True, exist_ok=True)
    get_plugins_dir().mkdir(parents=True, exist_ok=True)
    get_custom_tools_dir().mkdir(parents=True, exist_ok=True)

    if sync_profile:
        template = Path(__file__).parent / "codex_profile.toml"
        target = get_config_path()
        if template.exists():
            shutil.copy2(template, target)

    # Sync instructions.md to AppData so Codex CLI always reads updated instructions
    proj_instr = Path(__file__).parent / "instructions.md"
    appdata_instr = root / "instructions.md"
    if proj_instr.exists():
        try:
            shutil.copy2(proj_instr, appdata_instr)
        except Exception:
            pass

    return root
