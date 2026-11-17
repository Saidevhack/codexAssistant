"""
Gmail MCP Server for CodexAssistant.

Provides modular, non-bloating Gmail tools:
- gmail_search_messages: Compact metadata listing (IDs, dates, senders, subjects, snippets). Zero body dumps.
- gmail_read_message: Surgical single-email inspection with HTML stripping, zero-width char cleaning, and body truncation.
- gmail_get_attachment: Downloads attachments/images directly to workspace disk without bloating LLM context with base64 data.
- gmail_create_draft: Safe drafting without immediate dispatch.
- gmail_send_message: Direct email transmission.
- gmail_list_drafts: Compact draft listing.
"""
from __future__ import annotations

import base64
import email.message
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from mcp.server.mcpserver import MCPServer
except (ImportError, ModuleNotFoundError):
    try:
        from mcp.server.fastmcp import FastMCP as MCPServer
    except (ImportError, ModuleNotFoundError):
        from mcp.server import FastMCP as MCPServer

from codex.mcp.base import get_active_workspace
from kaggle.config.auth_config.manager import find_env_file

# Initialize MCP Server
app = MCPServer("codex-gmail")

# Token cache in memory
CURRENT_TOKEN = {
    "access_token": "",
    "expires_at": 0.0,
}

ZERO_WIDTH_CHARS = re.compile(r"[\ufeff\u034f\u200b\u200c\u200d\u2060\xad]")


def _format_http_error(prefix: str, err: urllib.error.HTTPError) -> RuntimeError:
    """Extract structured Google OAuth/Gmail JSON error details from an HTTPError."""
    raw_body = ""
    try:
        raw_body = err.read().decode("utf-8", errors="replace").strip()
    except Exception:
        pass
    if raw_body:
        try:
            payload = json.loads(raw_body)
            if isinstance(payload, dict):
                err_val = payload.get("error")
                if isinstance(err_val, dict):
                    msg = err_val.get("message") or raw_body
                    status = err_val.get("status") or err.code
                    return RuntimeError(f"{prefix} HTTP {err.code} ({status}): {msg}")
                err_desc = payload.get("error_description") or ""
                if err_val or err_desc:
                    return RuntimeError(
                        f"{prefix} HTTP {err.code} ({err_val or 'error'}): {err_desc or err.reason}"
                    )
        except Exception:
            pass
        return RuntimeError(f"{prefix} HTTP {err.code}: {raw_body[:300]}")
    return RuntimeError(f"{prefix} HTTP {err.code}: {err.reason}")


def get_gmail_credentials() -> Tuple[str, str, str]:
    """Retrieve OAuth credentials strictly from environment variables or .env."""
    c_id = os.environ.get("GMAIL_CLIENT_ID", "").strip()
    c_sec = os.environ.get("GMAIL_CLIENT_SECRET", "").strip()
    r_tok = os.environ.get("GMAIL_REFRESH_TOKEN", "").strip()

    if not c_id or not c_sec or not r_tok:
        env = find_env_file()
        if env and env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if k == "GMAIL_CLIENT_ID" and not c_id:
                    c_id = v
                elif k == "GMAIL_CLIENT_SECRET" and not c_sec:
                    c_sec = v
                elif k == "GMAIL_REFRESH_TOKEN" and not r_tok:
                    r_tok = v

    return c_id, c_sec, r_tok


def get_access_token() -> str:
    """Fetch or refresh the Google OAuth2 access token."""
    now = time.time()
    if CURRENT_TOKEN["access_token"] and now < CURRENT_TOKEN["expires_at"]:
        return CURRENT_TOKEN["access_token"]

    client_id, client_secret, refresh_token = get_gmail_credentials()
    if not client_id or not client_secret or not refresh_token:
        raise ValueError(
            "GMAIL_CONFIG_MISSING: GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET, and GMAIL_REFRESH_TOKEN must be set in .env"
        )

    data = urllib.parse.urlencode({
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": refresh_token,
        "grant_type": "refresh_token",
    }).encode("utf-8")

    req = urllib.request.Request("https://oauth2.googleapis.com/token", data=data)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            CURRENT_TOKEN["access_token"] = res["access_token"]
            CURRENT_TOKEN["expires_at"] = now + res.get("expires_in", 3600) - 60
            return CURRENT_TOKEN["access_token"]
    except urllib.error.HTTPError as e:
        raise _format_http_error("Gmail OAuth refresh failed", e) from e


def gmail_api_request(endpoint: str, method: str = "GET", payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute authenticated REST request to Gmail API."""
    token = get_access_token()
    url = f"https://gmail.googleapis.com/gmail/v1/users/me/{endpoint}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None

    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Content-Type", "application/json")

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        raise _format_http_error("Gmail API error", e) from e


def _clean_body_text(text: str) -> str:
    """Strip scripts, styles, HTML boilerplate, and invisible zero-width chars."""
    if not text:
        return ""
    cleaned = re.sub(r"(?is)<script[^>]*>.*?</script>", " ", text)
    cleaned = re.sub(r"(?is)<style[^>]*>.*?</style>", " ", cleaned)

    def _replace_anchor(match: re.Match) -> str:
        href = match.group(1).strip()
        label = match.group(2).strip()
        if not label:
            return href
        if href in label:
            return label
        return f"{label} ({href})"

    cleaned = re.sub(r'(?i)<a\s+[^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', _replace_anchor, cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = ZERO_WIDTH_CHARS.sub("", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n\s*\n", "\n\n", cleaned)
    return cleaned.strip()


def _extract_body_and_attachments(payload: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract plain/HTML text and attachment metadata without dumping raw base64 data into context."""
    attachments: List[Dict[str, Any]] = []
    plain_parts: List[str] = []
    html_parts: List[str] = []

    def _walk(part: Dict[str, Any]):
        mime = part.get("mimeType", "").lower()
        filename = part.get("filename", "")
        body_dict = part.get("body", {}) or {}
        att_id = body_dict.get("attachmentId")

        if att_id or (filename and filename.strip()):
            att_info = {
                "filename": filename or "unnamed_attachment",
                "attachment_id": att_id or "",
                "size_bytes": body_dict.get("size", 0),
                "mime_type": mime,
            }
            attachments.append(att_info)
            return

        data = body_dict.get("data")
        if data:
            try:
                padded_data = data + "=" * (-len(data) % 4)
                decoded = base64.urlsafe_b64decode(padded_data.encode("ascii")).decode("utf-8", errors="replace")
                if "text/plain" in mime:
                    plain_parts.append(decoded)
                elif "text/html" in mime:
                    html_parts.append(decoded)
                else:
                    plain_parts.append(decoded)
            except Exception:
                pass

        for subpart in part.get("parts", []):
            _walk(subpart)

    _walk(payload)

    cleaned_html = [_clean_body_text(h) for h in html_parts]

    if plain_parts and cleaned_html:
        plain_combined = "\n".join(plain_parts)
        links_in_html = [h for h in cleaned_html if "http://" in h or "https://" in h]
        if links_in_html and not any("http://" in p or "https://" in p for p in plain_parts):
            combined_text = plain_combined + "\n\n" + "\n".join(links_in_html)
            return _clean_body_text(combined_text), attachments
        return _clean_body_text(plain_combined), attachments
    elif plain_parts:
        return _clean_body_text("\n".join(plain_parts)), attachments
    elif cleaned_html:
        return "\n".join(cleaned_html), attachments

    # Direct single-part payload
    data = payload.get("body", {}).get("data")
    if data:
        try:
            padded_data = data + "=" * (-len(data) % 4)
            decoded = base64.urlsafe_b64decode(padded_data.encode("ascii")).decode("utf-8", errors="replace")
            return _clean_body_text(decoded), attachments
        except Exception:
            pass

    return "", attachments


# ==============================================================================
# Modular MCP Tools
# ==============================================================================

@app.tool()
def gmail_search_messages(query: str, max_results: int = 5) -> str:
    """
    Searches Gmail email messages matching standard query syntax (e.g. 'is:unread', 'from:boss', 'newer_than:2d').
    Returns a concise, lightweight list of matching message headers and snippets.
    Does NOT return full message bodies to prevent context window bloat.

    Parameters:
    - query: Gmail search query string (e.g. 'is:unread', 'subject:security').
    - max_results: Number of messages to return (default: 5, max: 15).
    """
    limit = max(1, min(max_results, 15))
    try:
        params = urllib.parse.urlencode({"q": query, "maxResults": limit})
        res = gmail_api_request(f"messages?{params}")
        messages = res.get("messages", [])
        if not messages:
            return f"📧 **No emails found** matching query: `{query}`"

        output = [
            f"📧 **Gmail Search Results** (Query: `{query}`, Total found: {res.get('resultSizeEstimate', len(messages))}):\n"
        ]

        # Fetch header summaries concisely for each message
        for item in messages:
            mid = item.get("id")
            try:
                # Use format=metadata to fetch ONLY headers without loading the heavy body
                msg_meta = gmail_api_request(f"messages/{mid}?format=metadata&metadataHeaders=Subject&metadataHeaders=From&metadataHeaders=Date")
                headers = {h.get("name", "").lower(): h.get("value", "") for h in msg_meta.get("payload", {}).get("headers", [])}
                subject = headers.get("subject", "(No Subject)")
                sender = headers.get("from", "Unknown")
                date = headers.get("date", "")
                snippet = msg_meta.get("snippet", "")

                output.append(
                    f"• **ID**: `{mid}`\n"
                    f"  - **Subject**: {subject}\n"
                    f"  - **From**: {sender}\n"
                    f"  - **Date**: {date}\n"
                    f"  - **Snippet**: {snippet[:140]}..."
                )
            except Exception as e:
                output.append(f"• **ID**: `{mid}` (Metadata read error: {e})")

        output.append("\n*Tip: Use `gmail_read_message(message_id='...')` to read a specific email.*")
        return "\n".join(output)
    except Exception as e:
        return f"Error searching Gmail: {str(e)}"


@app.tool()
def gmail_read_message(message_id: str, max_body_chars: int = 3500) -> str:
    """
    Reads the full content and details of a specific email by its message ID.
    Cleans HTML, normalizes text, lists attachment metadata, and applies a character cap
    so the conversation context is never bloated.

    Parameters:
    - message_id: Gmail message ID from gmail_search_messages.
    - max_body_chars: Maximum characters of email body to return (default: 3500).
    """
    try:
        msg = gmail_api_request(f"messages/{message_id}?format=full")
        payload = msg.get("payload", {})
        headers = {h.get("name", "").lower(): h.get("value", "") for h in payload.get("headers", [])}

        subject = headers.get("subject", "(No Subject)")
        sender = headers.get("from", "Unknown")
        to = headers.get("to", "Unknown")
        date = headers.get("date", "")

        body_text, attachments = _extract_body_and_attachments(payload)

        # Truncate body if it exceeds cap
        truncated = False
        if len(body_text) > max_body_chars:
            body_text = body_text[:max_body_chars] + f"\n\n... [Remaining {len(body_text) - max_body_chars} characters truncated to protect context window] ..."
            truncated = True

        out = [
            f"📨 **Email Details**: `{message_id}`",
            f"• **Subject**: {subject}",
            f"• **From**: {sender}",
            f"• **To**: {to}",
            f"• **Date**: {date}",
        ]

        if attachments:
            out.append("\n📎 **Attachments**:")
            for att in attachments:
                size_kb = round(att["size_bytes"] / 1024, 1)
                out.append(f"  - `{att['filename']}` ({size_kb} KB, ID: `{att['attachment_id']}`, Type: {att['mime_type']})")
            out.append("*Use `gmail_get_attachment` to download any attachment directly to disk.*")

        out.append("\n📄 **Body**:")
        out.append("```\n" + (body_text or "(Empty body)") + "\n```")

        return "\n".join(out)
    except Exception as e:
        return f"Error reading email `{message_id}`: {str(e)}"


@app.tool()
def gmail_get_attachment(message_id: str, attachment_id: str, save_filename: str) -> str:
    """
    Downloads an email attachment or image directly to the workspace disk.
    Saves the file without dumping massive base64 or binary data into the chat context.

    Parameters:
    - message_id: Gmail message ID containing the attachment.
    - attachment_id: Attachment ID obtained from gmail_read_message.
    - save_filename: Local file name to save the attachment as (e.g. 'invoice.pdf', 'report.png').
    """
    try:
        workspace = get_active_workspace()
        target_path = (workspace / save_filename).resolve()

        res = gmail_api_request(f"messages/{message_id}/attachments/{attachment_id}")
        raw_data = res.get("data", "")
        if not raw_data:
            return f"Error: Upstream returned no data for attachment `{attachment_id}`."

        padded = raw_data + "=" * (-len(raw_data) % 4)
        file_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))

        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(file_bytes)

        size_kb = round(len(file_bytes) / 1024, 1)
        return (
            f"✅ **Attachment Downloaded Successfully**\n"
            f"• **File**: `{target_path.name}`\n"
            f"• **Path**: `{target_path}`\n"
            f"• **Size**: {size_kb} KB\n"
            f"• Saved safely to workspace disk without context bloat."
        )
    except Exception as e:
        return f"Error downloading attachment: {str(e)}"


@app.tool()
def gmail_create_draft(to: str, subject: str, body: str, html: bool = False) -> str:
    """
    Composes and saves a draft email in Gmail without sending it.
    Allows user review in Gmail web interface before dispatching.

    Parameters:
    - to: Recipient email address.
    - subject: Subject line.
    - body: Email content.
    - html: Whether content contains HTML tags (default: False).
    """
    try:
        msg = email.message.EmailMessage()
        msg["To"] = to
        msg["Subject"] = subject
        if html:
            msg.add_header("Content-Type", "text/html")
            msg.set_content(body)
        else:
            msg.set_content(body)

        raw_bytes = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")
        res = gmail_api_request("messages/drafts/create", method="POST", payload={"message": {"raw": raw_bytes}})
        draft_id = res.get("id", "unknown")

        return (
            f"📝 **Gmail Draft Created**\n"
            f"• **Draft ID**: `{draft_id}`\n"
            f"• **To**: {to}\n"
            f"• **Subject**: {subject}\n"
            f"• Staged safely in your Gmail drafts."
        )
    except Exception as e:
        return f"Error creating draft: {str(e)}"


@app.tool()
def gmail_send_message(to: str, subject: str, body: str) -> str:
    """
    Composes and sends an email directly via Gmail.

    Parameters:
    - to: Recipient email address.
    - subject: Subject line.
    - body: Email content.
    """
    try:
        msg = email.message.EmailMessage()
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)

        raw_bytes = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")
        res = gmail_api_request("messages/send", method="POST", payload={"raw": raw_bytes})
        msg_id = res.get("id", "unknown")

        return (
            f"🚀 **Email Sent Successfully**\n"
            f"• **Message ID**: `{msg_id}`\n"
            f"• **To**: {to}\n"
            f"• **Subject**: {subject}"
        )
    except Exception as e:
        return f"Error sending email: {str(e)}"


@app.tool()
def gmail_list_drafts(max_results: int = 5) -> str:
    """
    Lists existing drafts in your Gmail account.

    Parameters:
    - max_results: Maximum drafts to list (default: 5).
    """
    try:
        limit = max(1, min(max_results, 15))
        params = urllib.parse.urlencode({"maxResults": limit})
        res = gmail_api_request(f"drafts?{params}")
        drafts = res.get("drafts", [])
        if not drafts:
            return "📝 No drafts currently found in Gmail."

        out = [f"📝 **Gmail Drafts** (Total: {len(drafts)}):\n"]
        for d in drafts:
            did = d.get("id")
            msg = d.get("message", {})
            headers = {h.get("name", "").lower(): h.get("value", "") for h in msg.get("payload", {}).get("headers", [])}
            subj = headers.get("subject", "(Draft without subject)")
            to = headers.get("to", "(No recipient)")
            out.append(f"• **Draft ID**: `{did}` | To: {to} | Subject: {subj}")

        return "\n".join(out)
    except Exception as e:
        return f"Error listing drafts: {str(e)}"


def main() -> None:
    """Run Gmail MCP server over stdio transport."""
    app.run(transport="stdio")


if __name__ == "__main__":
    main()
