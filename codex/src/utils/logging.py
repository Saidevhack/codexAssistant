"""Session-based action logger.

Groups logs by Codex's own `session-id` (or `prompt_cache_key` fallback) under
`logs/<session_id>/`:
- `proxy.log`: concise one-line timeline of every action (matches console).
- `NNN_request.json` / `NNN_error.json`: pretty-printed JSON payloads for easy debugging.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import orjson

_LOGS_ROOT = Path("logs")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._\-]+")
_SESSION_COUNTERS: dict[str, int] = {}


def _sanitize_session_id(session_id: str | None) -> str:
    """Convert a session ID into a safe folder name, defaulting to `startup`."""
    if not session_id or not session_id.strip():
        return "startup"
    cleaned = _SAFE_NAME_RE.sub("_", session_id.strip()).strip("._-")
    return cleaned or "startup"


def get_session_dir(
    session_id: str | None = None,
    base_dir: Path | None = None,
) -> Path:
    """Return the log directory for the given Codex session ID, creating it if needed."""
    root = base_dir if base_dir is not None else _LOGS_ROOT
    folder = _sanitize_session_id(session_id)
    session_dir = root / folder
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def get_logger(
    name: str,
    session_id: str | None = None,
    base_dir: Path | None = None,
) -> logging.Logger:
    """Return a logger writing concise timeline entries to `proxy.log` and console."""
    folder = _sanitize_session_id(session_id)
    logger_name = f"{name}.{folder}"
    logger = logging.getLogger(logger_name)
    if logger.handlers:
        return logger

    target_dir = get_session_dir(session_id=session_id, base_dir=base_dir)
    log_file = target_dir / "proxy.log"

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def save_payload(
    session_id: str | None,
    label: str,
    raw_body: bytes,
    base_dir: Path | None = None,
) -> str:
    """Save a request/response/error body as pretty-printed JSON inside the session folder."""
    folder = _sanitize_session_id(session_id)
    count = _SESSION_COUNTERS.get(folder, 0) + 1
    _SESSION_COUNTERS[folder] = count

    session_dir = get_session_dir(session_id=session_id, base_dir=base_dir)
    try:
        parsed = orjson.loads(raw_body)
        formatted = orjson.dumps(parsed, option=orjson.OPT_INDENT_2)
        filename = f"{count:03d}_{label}.json"
        (session_dir / filename).write_bytes(formatted)
    except orjson.JSONDecodeError:
        filename = f"{count:03d}_{label}.txt"
        (session_dir / filename).write_text(
            raw_body.decode("utf-8", errors="replace"),
            encoding="utf-8",
        )
    return filename


def log_action(logger: logging.Logger, action: str, **details: object) -> None:
    """Log a concise timestamped action line to `proxy.log` and the console."""
    formatted = " | ".join(f"{key}={value}" for key, value in details.items())
    message = f"{action} | {formatted}" if formatted else action
    logger.info(message)
