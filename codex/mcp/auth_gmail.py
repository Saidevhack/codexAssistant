"""
One-step Google OAuth2 re-authorization helper for Gmail MCP (.env GMAIL_REFRESH_TOKEN).
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Dict

from kaggle.config.auth_config.manager import find_env_file

DEFAULT_LOOPBACK_PORT = 8769
DEFAULT_LOOPBACK_REDIRECT = f"http://127.0.0.1:{DEFAULT_LOOPBACK_PORT}/callback"
PLAYGROUND_REDIRECT = "https://developers.google.com/oauthplayground"
DEFAULT_SCOPE = "https://mail.google.com/"


def build_auth_url(client_id: str, redirect_uri: str, scope: str = DEFAULT_SCOPE) -> str:
    params = urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": scope,
        "access_type": "offline",
        "prompt": "consent",
        "include_granted_scopes": "true",
    })
    return f"https://accounts.google.com/o/oauth2/v2/auth?{params}"


def exchange_code_for_refresh_token(
    client_id: str,
    client_secret: str,
    code: str,
    redirect_uri: str,
) -> Dict[str, Any]:
    data = urllib.parse.urlencode({
        "client_id": client_id,
        "client_secret": client_secret,
        "code": code.strip(),
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
    }).encode("utf-8")
    req = urllib.request.Request("https://oauth2.googleapis.com/token", data=data)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upsert_env_var(env_path: Path, key: str, value: str) -> None:
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    updated = False
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped and stripped.split("=", 1)[0].strip() == key:
            new_lines.append(f"{key}={value}")
            updated = True
        else:
            new_lines.append(line)
    if not updated:
        new_lines.append(f"{key}={value}")
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def main() -> None:
    env_path = find_env_file() or (Path.cwd() / ".env")
    c_id = os.environ.get("GMAIL_CLIENT_ID", "").strip()
    c_sec = os.environ.get("GMAIL_CLIENT_SECRET", "").strip()

    if not c_id or not c_sec:
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("GMAIL_CLIENT_ID="):
                    c_id = line.split("=", 1)[1].strip().strip("'\"")
                elif line.strip().startswith("GMAIL_CLIENT_SECRET="):
                    c_sec = line.split("=", 1)[1].strip().strip("'\"")

    if not c_id or not c_sec:
        print("[ERROR] Missing GMAIL_CLIENT_ID or GMAIL_CLIENT_SECRET in .env", file=sys.stderr)
        sys.exit(1)

    auth_url = build_auth_url(c_id, DEFAULT_LOOPBACK_REDIRECT)
    print(f"[*] Opening browser for Google OAuth: {auth_url}")
    webbrowser.open(auth_url)

    class OAuthCallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/callback":
                qs = urllib.parse.parse_qs(parsed.query)
                code = qs.get("code", [None])[0]
                if code:
                    try:
                        token_res = exchange_code_for_refresh_token(c_id, c_sec, code, DEFAULT_LOOPBACK_REDIRECT)
                        rtok = token_res.get("refresh_token")
                        if rtok:
                            upsert_env_var(env_path, "GMAIL_REFRESH_TOKEN", rtok)
                            self.send_response(200)
                            self.send_header("Content-type", "text/html")
                            self.end_headers()
                            self.wfile.write(b"<h1>Gmail Authorization Successful!</h1><p>You can close this tab now.</p>")
                            print(f"[+] Successfully refreshed GMAIL_REFRESH_TOKEN and updated {env_path.name}!")
                        else:
                            self.send_response(200)
                            self.send_header("Content-type", "text/html")
                            self.end_headers()
                            self.wfile.write(b"<h1>No refresh token returned</h1><p>Did you check prompt=consent?</p>")
                    except Exception as e:
                        self.send_response(500)
                        self.send_header("Content-type", "text/html")
                        self.end_headers()
                        self.wfile.write(f"<h1>Error exchanging token: {e}</h1>".encode("utf-8"))
                else:
                    self.send_response(400)
                    self.end_headers()
                
                # Shut down server after handling callback
                import threading
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            return

    server = http.server.HTTPServer(("127.0.0.1", DEFAULT_LOOPBACK_PORT), OAuthCallbackHandler)
    print(f"[*] Listening on http://127.0.0.1:{DEFAULT_LOOPBACK_PORT}/callback ...")
    server.serve_forever()
    print("[+] OAuth authorization flow completed!")


if __name__ == "__main__":
    main()
