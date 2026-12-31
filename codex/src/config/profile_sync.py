"""Sync the active upstream model ID into the isolated Codex CLI profile.

Only ever reads/updates the isolated custom profile under
`%LOCALAPPDATA%\\codex-proxy\\config.toml`. Never touches the official
`%USERPROFILE%\\.codex\\config.toml`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_MODEL_LINE_RE = re.compile(r'^(model\s*=\s*)"([^"]*)"', re.MULTILINE)


def get_custom_profile_path() -> Path:
    """Return the path to the isolated custom Codex CLI `config.toml`."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "codex-proxy" / "config.toml"
    return Path.home() / "AppData" / "Local" / "codex-proxy" / "config.toml"


def sync_codex_profile_model(model_id: str, profile_path: Path | None = None) -> str:
    """Ensure `model = "<model_id>"` matches the upstream model in the custom profile.

    Returns one of: `"unchanged"`, `"updated"`, `"missing_profile"`, or `"no_model_key"`.
    """
    target = profile_path or get_custom_profile_path()
    if not target.is_file():
        return "missing_profile"

    content = target.read_text(encoding="utf-8")
    match = _MODEL_LINE_RE.search(content)
    if not match:
        return "no_model_key"

    if match.group(2) == model_id:
        return "unchanged"

    updated = _MODEL_LINE_RE.sub(rf'\1"{model_id}"', content, count=1)
    target.write_text(updated, encoding="utf-8")
    return "updated"

