"""
Telegram Bot & Persistent History MCP Server for CodexAssistant.

Provides modular, non-bloating Telegram tools:
- telegram_get_status: Check bot credentials, connection, and identity.
- telegram_get_updates: Fetch recent messages/updates and sync to history.
- telegram_send_message: Send text message to Sai's default chat or specific chat ID.
- telegram_send_file: Send local file/document/image with optional caption.
- telegram_search_history: Search persistent chat history with query filtering and pagination.
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from mcp.server.mcpserver import MCPServer
except (ImportError, ModuleNotFoundError):
    try:
        from mcp.server.fastmcp import FastMCP as MCPServer
    except (ImportError, ModuleNotFoundError):
        from mcp.server import FastMCP as MCPServer

from codex.config.storage import get_appdata_dir
from kaggle.config.auth_config.manager import find_env_file

# Initialize MCP Server
app = MCPServer("codex-telegram")

_HISTORY_LOCK = threading.Lock()


def get_telegram_config() -> Tuple[str, str]:
    """Retrieve bot token and default chat ID from environment or .env file."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    default_chat_id = os.environ.get("TELEGRAM_DEFAULT_CHAT_ID", "").strip()

    if not token or not default_chat_id:
        env = find_env_file()
        if env and env.exists():
            try:
                for line in env.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip("'\"")
                    if k == "TELEGRAM_BOT_TOKEN" and not token:
                        token = v
                    elif k == "TELEGRAM_DEFAULT_CHAT_ID" and not default_chat_id:
                        default_chat_id = v
            except Exception:
                pass

    return token, default_chat_id


def resolve_telegram_history_file() -> Path:
    """
    Resolve persistent telegram history JSON path.
    Prioritizes TELEGRAM_HISTORY_FILE, then %APPDATA%/Assistant/telegram_history.json.
    Seeds from legacy Assistant/.telegram_history.json if present and empty.
    """
    env_file = os.environ.get("TELEGRAM_HISTORY_FILE")
    if env_file:
        return Path(env_file).resolve()

    appdata_file = get_appdata_dir() / "telegram_history.json"
    if not appdata_file.exists() or appdata_file.stat().st_size == 0:
        # Check potential legacy locations in Assistant project
        legacy_candidates = [
            Path(__file__).resolve().parent.parent.parent.parent / "Assistant" / "mcp_servers" / ".telegram_history.json",
            Path.home() / "OneDrive" / "Desktop" / "annaya" / "Assistant" / "mcp_servers" / ".telegram_history.json",
        ]
        for cand in legacy_candidates:
            if cand.exists() and cand.stat().st_size > 0:
                try:
                    appdata_file.parent.mkdir(parents=True, exist_ok=True)
                    appdata_file.write_bytes(cand.read_bytes())
                    break
                except Exception:
                    pass

    return appdata_file


def _load_history_entries() -> List[Dict[str, Any]]:
    """Thread-safe read of persistent telegram history."""
    hist_file = resolve_telegram_history_file()
    if not hist_file.exists():
        return []

    with _HISTORY_LOCK:
        try:
            with open(hist_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []


def _save_history_entries(entries: List[Dict[str, Any]], max_entries: int = 500) -> None:
    """Thread-safe write of persistent telegram history, capped to max_entries."""
    hist_file = resolve_telegram_history_file()
    hist_file.parent.mkdir(parents=True, exist_ok=True)

    with _HISTORY_LOCK:
        try:
            trimmed = entries[-max_entries:]
            with open(hist_file, "w", encoding="utf-8") as f:
                json.dump(trimmed, f, indent=2, ensure_ascii=False)
        except Exception:
            pass


def _record_telegram_message(
    message_id: int,
    text: str,
    chat_id: str,
    direction: str = "outbound",
    sender_name: str = "",
) -> None:
    """Append a single message entry into the persistent history log."""
    entries = _load_history_entries()
    now_ts = int(time.time())
    iso_str = datetime.now(timezone.utc).isoformat()

    # Deduplicate by message_id + chat_id + direction if message_id > 0
    if message_id > 0:
        for itm in entries:
            if (
                itm.get("message_id") == message_id
                and str(itm.get("chat_id")) == str(chat_id)
                and itm.get("direction") == direction
            ):
                return

    entries.append({
        "message_id": message_id,
        "chat_id": str(chat_id),
        "timestamp": now_ts,
        "iso_time": iso_str,
        "direction": direction,
        "sender_name": sender_name,
        "text": text,
    })
    _save_history_entries(entries)


def telegram_api_request(method: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 30) -> Dict[str, Any]:
    """Execute authenticated REST request to Telegram Bot API."""
    token, _ = get_telegram_config()
    if not token:
        raise ValueError("TELEGRAM_CONFIG_MISSING: TELEGRAM_BOT_TOKEN must be configured in .env")

    url = f"https://api.telegram.org/bot{token}/{method}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}

    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = ""
        try:
            raw = e.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        return {"ok": False, "error_code": e.code, "description": raw or str(e)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ----------------------------------------------------------------------
# MCP Tools
# ----------------------------------------------------------------------

@app.tool()
def telegram_get_status() -> str:
    """
    Checks the Telegram Bot connection, credentials, username, and identity.
    Use this to verify Telegram connectivity.
    """
    token, default_chat_id = get_telegram_config()
    if not token:
        return "❌ **Telegram Error**: `TELEGRAM_BOT_TOKEN` is not configured in `.env`."

    res = telegram_api_request("getMe")
    if res.get("ok"):
        bot = res.get("result", {})
        bot_id = bot.get("id")
        bot_name = bot.get("first_name", "")
        username = f"@{bot.get('username')}" if bot.get("username") else "N/A"
        can_join = bot.get("can_join_groups", False)

        hist_file = resolve_telegram_history_file()
        hist_count = len(_load_history_entries())

        return (
            f"✈️ **Telegram Bot Status**: `CONNECTED`\n"
            f"- **Bot Name**: {bot_name}\n"
            f"- **Username**: `{username}`\n"
            f"- **Bot ID**: `{bot_id}`\n"
            f"- **Default Chat ID**: `{default_chat_id or 'Not Configured'}`\n"
            f"- **Group Access**: {'Enabled' if can_join else 'Disabled'}\n"
            f"- **Stored History**: {hist_count} messages in `{hist_file.name}`"
        )

    desc = res.get("description", str(res))
    return f"❌ **Telegram Connection Failed**: {desc}"


@app.tool()
def telegram_get_updates(limit: int = 10) -> str:
    """
    Fetches recent messages and notifications sent to the Telegram bot by users,
    and automatically syncs them into persistent history.

    Parameters:
    - limit: Maximum number of recent updates to retrieve (default: 10, max: 50).
    """
    capped_limit = max(1, min(limit, 50))
    res = telegram_api_request("getUpdates", {"limit": capped_limit})
    if not res.get("ok"):
        desc = res.get("description", str(res))
        return f"❌ **Failed to fetch Telegram updates**: {desc}"

    updates = res.get("result", [])
    if not updates:
        return "📭 **No new messages received by Telegram bot.**"

    new_messages: List[Dict[str, Any]] = []
    for u in updates:
        msg = u.get("message") or u.get("channel_post") or {}
        if not msg:
            continue
        sender = msg.get("from", {})
        chat = msg.get("chat", {})
        msg_id = msg.get("message_id", 0)
        date_ts = msg.get("date", 0)
        sender_name = sender.get("first_name") or sender.get("username") or "User"
        chat_id = str(chat.get("id", ""))
        text = msg.get("text", "(Media or attachment)")

        # Record inbound message into persistent store
        _record_telegram_message(
            message_id=msg_id,
            text=text,
            chat_id=chat_id,
            direction="inbound",
            sender_name=sender_name,
        )

        date_str = datetime.fromtimestamp(date_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC") if date_ts else "Unknown"
        new_messages.append({
            "message_id": msg_id,
            "sender": sender_name,
            "chat_id": chat_id,
            "date": date_str,
            "text": text[:300] + ("..." if len(text) > 300 else ""),
        })

    lines = [f"📥 **Recent Telegram Messages ({len(new_messages)})**:"]
    for m in new_messages[-capped_limit:]:
        lines.append(
            f"- **[{m['date']}]** `{m['sender']}` (Chat: `{m['chat_id']}` | ID: `{m['message_id']}`):\n"
            f"  {m['text']}"
        )

    return "\n".join(lines)


@app.tool()
def telegram_send_message(message: str, chat_id: Optional[str] = None) -> str:
    """
    Sends a text message or notification to Sai's Telegram chat or a specific Telegram chat_id.
    Automatically logs the sent message to persistent history for idempotency tracking.

    Parameters:
    - message: The exact message text to send.
    - chat_id: Optional target chat ID (defaults to TELEGRAM_DEFAULT_CHAT_ID from .env).
    """
    token, default_chat_id = get_telegram_config()
    target_chat = str(chat_id or default_chat_id).strip()
    if not target_chat:
        return "❌ **Telegram Error**: No `chat_id` provided and `TELEGRAM_DEFAULT_CHAT_ID` is not set in `.env`."

    if not message.strip():
        return "❌ **Telegram Error**: Message text cannot be empty."

    payload = {
        "chat_id": target_chat,
        "text": message,
    }
    res = telegram_api_request("sendMessage", payload)
    if res.get("ok"):
        res_data = res.get("result", {})
        msg_id = res_data.get("message_id", 0)
        _record_telegram_message(
            message_id=msg_id,
            text=message,
            chat_id=target_chat,
            direction="outbound",
            sender_name="Assistant",
        )
        return (
            f"✅ **Telegram Message Delivered**:\n"
            f"- **Message ID**: `{msg_id}`\n"
            f"- **Recipient Chat ID**: `{target_chat}`\n"
            f"- **Status**: Transmitted successfully & logged to history."
        )

    desc = res.get("description", str(res))
    return f"❌ **Telegram Delivery Failed**: {desc}"


@app.tool()
def telegram_send_file(file_path: str, caption: Optional[str] = None, chat_id: Optional[str] = None) -> str:
    """
    Sends a local file, document, PDF, report, or image to Telegram.

    Parameters:
    - file_path: Absolute or workspace path to the file to send.
    - caption: Optional text caption accompanying the file.
    - chat_id: Optional Telegram chat ID (defaults to TELEGRAM_DEFAULT_CHAT_ID).
    """
    token, default_chat_id = get_telegram_config()
    target_chat = str(chat_id or default_chat_id).strip()
    if not target_chat:
        return "❌ **Telegram Error**: No `chat_id` provided and `TELEGRAM_DEFAULT_CHAT_ID` is not set in `.env`."

    target_path = Path(file_path).resolve()
    if not target_path.exists() or not target_path.is_file():
        return f"❌ **Telegram Error**: File not found at `{file_path}`."

    file_size = target_path.stat().st_size
    if file_size > 50 * 1024 * 1024:
        return f"❌ **Telegram Error**: File size ({file_size / (1024*1024):.1f} MB) exceeds Telegram Bot API limit of 50 MB."

    boundary = f"----WebKitFormBoundary{uuid.uuid4().hex}"
    filename = target_path.name
    mime_type, _ = mimetypes.guess_type(str(target_path))
    if not mime_type:
        mime_type = "application/octet-stream"

    try:
        with open(target_path, "rb") as f:
            file_bytes = f.read()

        body_parts = []
        # chat_id
        body_parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n{target_chat}\r\n".encode("utf-8"))
        # caption
        if caption:
            body_parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"caption\"\r\n\r\n{caption}\r\n".encode("utf-8"))
        # document
        body_parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"document\"; filename=\"{filename}\"\r\nContent-Type: {mime_type}\r\n\r\n".encode("utf-8")
        )
        body_parts.append(file_bytes)
        body_parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))

        full_body = b"".join(body_parts)
        url = f"https://api.telegram.org/bot{token}/sendDocument"

        req = urllib.request.Request(
            url,
            data=full_body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(full_body)),
            },
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=60) as resp:
            res = json.loads(resp.read().decode("utf-8"))

        if res.get("ok"):
            res_data = res.get("result", {})
            msg_id = res_data.get("message_id", 0)
            doc_info = f"[File: {filename}] {caption or ''}".strip()
            _record_telegram_message(
                message_id=msg_id,
                text=doc_info,
                chat_id=target_chat,
                direction="outbound",
                sender_name="Assistant",
            )
            return (
                f"📎 **Telegram File Delivered**:\n"
                f"- **Filename**: `{filename}`\n"
                f"- **Message ID**: `{msg_id}`\n"
                f"- **Chat ID**: `{target_chat}`\n"
                f"- **Status**: Document uploaded and delivered successfully."
            )

        desc = res.get("description", str(res))
        return f"❌ **Telegram File Delivery Failed**: {desc}"

    except Exception as e:
        return f"❌ **Telegram File Delivery Error**: {str(e)}"


@app.tool()
def telegram_search_history(
    query: Optional[str] = None,
    limit: int = 10,
    chat_id: Optional[str] = None,
) -> str:
    """
    Searches recent Telegram chat message history (both outbound sent messages and inbound user updates).
    Allows filtering by keyword query and chat_id for idempotency checks (e.g. checking if daily brief was sent).

    Parameters:
    - query: Optional search term to filter messages (e.g. 'Daily Brief', 'audit', 'alert').
    - limit: Maximum number of recent messages to return (default: 10, max: 50).
    - chat_id: Optional Telegram chat ID filter.
    """
    entries = _load_history_entries()
    if not entries:
        return "📭 **Telegram history is empty.** No messages logged yet."

    filtered: List[Dict[str, Any]] = []
    q_lower = query.lower().strip() if query else None
    target_chat = str(chat_id).strip() if chat_id else None

    for itm in entries:
        if target_chat and str(itm.get("chat_id")) != target_chat:
            continue
        if q_lower:
            text = str(itm.get("text", "")).lower()
            sender = str(itm.get("sender_name", "")).lower()
            if q_lower not in text and q_lower not in sender:
                continue
        filtered.append(itm)

    if not filtered:
        q_msg = f" matching '{query}'" if query else ""
        c_msg = f" for chat `{chat_id}`" if chat_id else ""
        return f"🔍 **No Telegram messages found{q_msg}{c_msg}.**"

    capped_limit = max(1, min(limit, 50))
    selected = filtered[-capped_limit:]

    lines = [f"📜 **Telegram Message History ({len(selected)} of {len(filtered)} matches)**:"]
    for itm in selected:
        direction = "➡️ OUT" if itm.get("direction") == "outbound" else "⬅️ IN"
        iso_time = itm.get("iso_time", "")
        time_display = iso_time[:19].replace("T", " ") if iso_time else "Unknown Date"
        sender = itm.get("sender_name") or ("Bot" if itm.get("direction") == "outbound" else "User")
        c_id = itm.get("chat_id", "")
        text = str(itm.get("text", ""))
        text_preview = text[:300] + ("..." if len(text) > 300 else "")

        lines.append(
            f"- **[{time_display}]** `{direction}` **{sender}** (Chat: `{c_id}`):\n"
            f"  {text_preview}"
        )

    return "\n".join(lines)


def main() -> None:
    app.run(transport="stdio")


if __name__ == "__main__":
    main()
