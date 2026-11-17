"""
WhatsApp MCP Server for CodexAssistant.

Provides modular, non-bloating WhatsApp tools:
- whatsapp_get_status: Check WhatsApp connection, daemon health, and pairing state.
- whatsapp_list_chats: List recent conversations with contact names, JIDs, and timestamps.
- whatsapp_get_chat_history: Fetch recent message history for a specific chat or phone number.
- whatsapp_search_contacts: Search contacts and chat titles by name or phone number.
- whatsapp_send_message: Send text message to a phone number or WhatsApp JID.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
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
app = MCPServer("codex-whatsapp")


def get_whatsapp_config() -> Tuple[int, Path]:
    """Retrieve WhatsApp MCP port and auth storage directory."""
    port_str = os.environ.get("WHATSAPP_MCP_PORT") or os.environ.get("WHATSAPP_PORT") or ""
    if not port_str:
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
                    if k in ("WHATSAPP_MCP_PORT", "WHATSAPP_PORT") and not port_str:
                        port_str = v
            except Exception:
                pass

    try:
        port = int(port_str) if port_str else 8766
    except ValueError:
        port = 8766

    # Resolve Auth / Store Directory
    auth_dir_env = os.environ.get("WHATSAPP_AUTH_DIR")
    if auth_dir_env:
        auth_dir = Path(auth_dir_env)
    else:
        # Check standard desktop preview secrets path first
        standard_path = Path.home() / ".personalAssistant" / "v2-desktop-preview" / "secrets" / "whatsapp_auth"
        if standard_path.exists():
            auth_dir = standard_path
        else:
            auth_dir = get_appdata_dir() / "whatsapp_auth"

    return port, auth_dir


def _ensure_daemon_running() -> bool:
    """Check if WhatsApp daemon is listening on port; if not, auto-spawn it in the background."""
    port, _ = get_whatsapp_config()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
            return True
    except Exception:
        pass

    candidates = [
        Path(__file__).resolve().parent.parent / "whatsapp_daemon" / "server.js",
        Path(__file__).resolve().parents[3].parent / "Assistant" / "mcp_servers" / "whatsapp" / "server.js",
    ]
    target_script = None
    working_dir = None
    for cand in candidates:
        if cand.exists():
            target_script = cand
            cand_modules = cand.parent / "node_modules"
            if cand_modules.exists():
                working_dir = cand.parent
                break

    if target_script and working_dir:
        try:
            import subprocess
            # Use DETACHED_PROCESS and CREATE_NEW_PROCESS_GROUP so daemon survives parent process termination
            DETACHED_PROCESS = 0x00000008
            CREATE_NEW_PROCESS_GROUP = 0x00000200
            flags = (DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP) if sys.platform == "win32" else 0
            subprocess.Popen(
                ["node", str(target_script)],
                cwd=str(working_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
            )
            for _ in range(12):
                time.sleep(0.4)
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                        return True
                except Exception:
                    pass
        except Exception:
            pass

    return False


def _mcp_rpc(method: str, params: Dict[str, Any], timeout: float = 8.0) -> Dict[str, Any]:
    """Execute JSON-RPC 2.0 call to the local WhatsApp daemon."""
    port, _ = get_whatsapp_config()
    _ensure_daemon_running()
    url = f"http://127.0.0.1:{port}/mcp/v1"
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _read_offline_store(filename: str) -> Dict[str, Any]:
    """Read cached JSON store file from AUTH_DIR."""
    _, auth_dir = get_whatsapp_config()
    target_file = auth_dir / filename
    if not target_file.exists():
        return {}
    try:
        with open(target_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# ----------------------------------------------------------------------
# MCP Tools
# ----------------------------------------------------------------------

@app.tool()
def whatsapp_get_status() -> str:
    """
    Checks whether WhatsApp is currently connected, pairing (QR code ready), or disconnected,
    including daemon health and user identity.
    """
    port, auth_dir = get_whatsapp_config()

    try:
        data = _mcp_rpc("tools/call", {"name": "whatsapp_get_status", "arguments": {}}, timeout=2.5)
        res_obj = data.get("result", data)
        if isinstance(res_obj, dict):
            if res_obj.get("pairingRequired"):
                return (
                    "⚠️ **WhatsApp Pairing Required**:\n"
                    f"- **Status**: Bridge daemon is active on port `{port}`.\n"
                    "- **Session**: Not linked to a phone yet.\n"
                    "- **Action**: Open WhatsApp on your phone (Settings > Linked Devices > Link a Device) and scan the pairing QR code."
                )
            if res_obj.get("connected"):
                user = res_obj.get("user") or "Connected"
                return (
                    "📱 **WhatsApp Status**: `CONNECTED`\n"
                    f"- **User**: `{user}`\n"
                    f"- **Port**: `{port}`\n"
                    "- **Ready**: Ready to send and receive WhatsApp messages."
                )

        if "result" in data and isinstance(data["result"], dict) and "content" in data["result"]:
            content_list = data["result"]["content"]
            text_parts = [c.get("text", "") for c in content_list if isinstance(c, dict)]
            if text_parts:
                res_str = "\n".join(text_parts)
                if "not connected" in res_str.lower() or "qr" in res_str.lower():
                    return (
                        "⚠️ **WhatsApp Device Not Linked**:\n"
                        "- The WhatsApp bridge is active on port 8766, but your phone account is not linked yet.\n"
                        "- **To Link**: Open WhatsApp on your phone -> Settings > Linked Devices > Link a Device -> Scan the pairing QR code."
                    )
                return res_str
        return json.dumps(data.get("result", data), indent=2)
    except Exception:
        # Daemon is offline or unreachable - check disk stores
        chats_store = auth_dir / "chats_store.json"
        msgs_store = auth_dir / "messages_store.json"
        has_auth = auth_dir.exists() and any(auth_dir.iterdir()) if auth_dir.exists() else False

        cached_chats_count = len(_read_offline_store("chats_store.json"))
        cached_msgs_count = len(_read_offline_store("messages_store.json"))

        return (
            f"📱 **WhatsApp Bridge Status**: `DAEMON_OFFLINE`\n"
            f"- **Port**: `{port}`\n"
            f"- **Auth Directory**: `{auth_dir}` (Exists: {auth_dir.exists()})\n"
            f"- **Cached Chats Available**: {cached_chats_count}\n"
            f"- **Cached Message Threads**: {cached_msgs_count}\n"
            f"- **Note**: The WhatsApp background daemon is not running on port {port}. "
            f"Offline chat history and cached contacts remain readable."
        )


@app.tool()
def whatsapp_list_chats(limit: int = 15, unread_only: bool = False) -> str:
    """
    Lists recent active conversations with contact/group names, JIDs, unread counts, and timestamps.

    Parameters:
    - limit: Maximum number of chats to return (default: 15, max: 40).
    - unread_only: If true, only returns chats with unread messages (default: false).
    """
    capped_limit = max(1, min(limit, 40))

    try:
        data = _mcp_rpc(
            "tools/call",
            {"name": "whatsapp_list_chats", "arguments": {"limit": capped_limit, "unreadOnly": unread_only}},
            timeout=3.0,
        )
        if "result" in data and isinstance(data["result"], dict) and "content" in data["result"]:
            content_list = data["result"]["content"]
            text_parts = [c.get("text", "") for c in content_list if isinstance(c, dict)]
            if text_parts:
                return "\n".join(text_parts)
    except Exception:
        pass

    # Fallback to cached disk store
    chats = _read_offline_store("chats_store.json")
    if not chats:
        return "📭 **No WhatsApp chats found in live bridge or local cache.**"

    chat_items = list(chats.items())
    # Sort by last timestamp descending
    chat_items.sort(key=lambda x: x[1].get("lastTimestamp", 0) if isinstance(x[1], dict) else 0, reverse=True)

    if unread_only:
        chat_items = [c for c in chat_items if isinstance(c[1], dict) and c[1].get("unreadCount", 0) > 0]

    if not chat_items:
        return "📭 **No unread WhatsApp chats found.**"

    lines = [f"💬 **Recent WhatsApp Chats ({min(len(chat_items), capped_limit)} of {len(chat_items)}) [Cached]**:"]
    for jid, info in chat_items[:capped_limit]:
        if not isinstance(info, dict):
            continue
        name = info.get("name") or jid.split("@")[0]
        unread = info.get("unreadCount", 0)
        last_msg = info.get("lastMessage", "")
        last_ts = info.get("lastTimestamp", 0)
        time_str = datetime.fromtimestamp(last_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M") if last_ts else ""

        unread_badge = f" `[{unread} UNREAD]`" if unread > 0 else ""
        preview = f" - \"{last_msg[:60]}...\"" if last_msg else ""
        lines.append(f"- **{name}** (`{jid}`){unread_badge}{f' [{time_str}]' if time_str else ''}{preview}")

    return "\n".join(lines)


@app.tool()
def whatsapp_get_chat_history(chat_jid: str, limit: int = 20) -> str:
    """
    Retrieves recent message history from a specific WhatsApp chat using its JID or phone number.

    Parameters:
    - chat_jid: The WhatsApp JID (e.g. '1234567890@s.whatsapp.net' or group JID) or phone number with country code.
    - limit: Number of recent messages to fetch (default: 20, max: 50).
    """
    capped_limit = max(1, min(limit, 50))
    target_jid = chat_jid.strip()
    if target_jid and "@" not in target_jid:
        clean_num = re.sub(r"[^0-9]", "", target_jid)
        target_jid = f"{clean_num}@s.whatsapp.net"

    try:
        data = _mcp_rpc(
            "tools/call",
            {"name": "whatsapp_get_chat_history", "arguments": {"chatJid": target_jid, "limit": capped_limit}},
            timeout=4.0,
        )
        if "result" in data and isinstance(data["result"], dict) and "content" in data["result"]:
            content_list = data["result"]["content"]
            text_parts = [c.get("text", "") for c in content_list if isinstance(c, dict)]
            if text_parts:
                return "\n".join(text_parts)
    except Exception:
        pass

    # Fallback to local messages store
    all_msgs = _read_offline_store("messages_store.json")
    msgs = all_msgs.get(target_jid, [])
    if not msgs and "@" in target_jid:
        prefix = target_jid.split("@")[0]
        for k, v in all_msgs.items():
            if k.startswith(prefix):
                msgs = v
                break

    if not msgs:
        return f"📭 **No message history found for `{chat_jid}` in live daemon or local store.**"

    lines = [f"📜 **WhatsApp Messages for `{chat_jid}` ({len(msgs[-capped_limit:])} of {len(msgs)}) [Cached]**:"]
    for m in msgs[-capped_limit:]:
        if not isinstance(m, dict):
            continue
        sender = "Me" if m.get("fromMe") else (m.get("sender", "Them"))
        ts = m.get("timestamp", 0)
        time_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M") if ts else ""
        text = str(m.get("text", ""))[:250]
        lines.append(f"- **[{time_str}]** `{sender}`: {text}")

    return "\n".join(lines)


@app.tool()
def whatsapp_search_contacts(query: str) -> str:
    """
    Searches known WhatsApp contacts and chat titles by name, phone number, or keyword.

    Parameters:
    - query: Name or partial phone number to search.
    """
    if not query.strip():
        return "❌ **Query cannot be empty.**"

    try:
        data = _mcp_rpc(
            "tools/call",
            {"name": "whatsapp_search_contacts", "arguments": {"query": query.strip()}},
            timeout=3.0,
        )
        if "result" in data and isinstance(data["result"], dict) and "content" in data["result"]:
            content_list = data["result"]["content"]
            text_parts = [c.get("text", "") for c in content_list if isinstance(c, dict)]
            if text_parts:
                return "\n".join(text_parts)
    except Exception:
        pass

    # Search local chats store
    chats = _read_offline_store("chats_store.json")
    q_lower = query.lower().strip()
    matches = []

    for jid, info in chats.items():
        if not isinstance(info, dict):
            continue
        name = info.get("name", "")
        if q_lower in name.lower() or q_lower in jid.lower():
            matches.append((name or jid, jid))

    if not matches:
        return f"🔍 **No WhatsApp contacts found matching '{query}'.**"

    lines = [f"👤 **WhatsApp Contacts matching '{query}' ({len(matches)}) [Cached]**:"]
    for name, jid in matches[:15]:
        lines.append(f"- **{name}**: `{jid}`")
    return "\n".join(lines)


@app.tool()
def whatsapp_send_message(recipient: str, message: str) -> str:
    """
    Sends a WhatsApp text message to an individual phone number (with country code, e.g. +919876543210)
    or chat JID.

    Parameters:
    - recipient: Phone number with country code (e.g. '+919876543210' or '15551234567') or chat JID.
    - message: The exact text message content to send.
    """
    if not recipient.strip() or not message.strip():
        return "❌ **Recipient and message must not be empty.**"

    try:
        data = _mcp_rpc(
            "tools/call",
            {"name": "whatsapp_send_message", "arguments": {"recipient": recipient.strip(), "message": message}},
            timeout=10.0,
        )
        if "result" in data and isinstance(data["result"], dict) and "content" in data["result"]:
            content_list = data["result"]["content"]
            text_parts = [c.get("text", "") for c in content_list if isinstance(c, dict)]
            if text_parts:
                res_str = "\n".join(text_parts)
                if "not connected" in res_str.lower() or "qr" in res_str.lower():
                    return (
                        "⚠️ **WhatsApp Device Not Linked**:\n"
                        "- The WhatsApp bridge is active on port 8766, but your phone account is not linked yet.\n"
                        "- **To Link**: Open WhatsApp on your phone -> Settings > Linked Devices > Link a Device -> Scan the pairing QR code."
                    )
                return res_str
        return json.dumps(data.get("result", data), indent=2)
    except Exception as e:
        port, _ = get_whatsapp_config()
        return (
            f"❌ **Failed to send WhatsApp message**: Local bridge daemon is unreachable on port {port}.\n"
            f"- **Error**: {str(e)}\n"
            f"- **Note**: Start the WhatsApp bridge daemon to send messages."
        )


def main() -> None:
    app.run(transport="stdio")


if __name__ == "__main__":
    main()
