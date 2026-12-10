"""Local TabbyAPI request sanitizer middleware -> forwards to REMOTE_TUNNEL_URL."""
from __future__ import annotations

import http.server
import json
import os
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()

REMOTE_BASE = os.environ["REMOTE_TUNNEL_URL"].rstrip("/")
MASTER_KEY = os.environ.get("LITELLM_MASTER_KEY", "sk-ant-api03-fakekey1234")
TARGET_MODEL = "Qwen3.8-27B-EXL3-4.00bpw"
LISTEN_PORT = 8788


def sanitize_tabby_payload(body: bytes) -> bytes:
    try:
        payload = json.loads(body.decode("utf-8"))
    except Exception:
        return body
    if not isinstance(payload, dict):
        return body

    changed = False
    if payload.get("model") != TARGET_MODEL:
        payload["model"] = TARGET_MODEL
        changed = True

    re_map = {"high": "xhigh", "off": "low", "none": "low", "minimal": "low"}
    re_val = payload.get("reasoning_effort")
    if isinstance(re_val, str) and re_val.lower() in re_map:
        payload["reasoning_effort"] = re_map[re_val.lower()]
        changed = True

    msgs = payload.get("messages")
    if isinstance(msgs, list) and msgs:
        sys_parts = []
        non_sys = []
        for m in msgs:
            if isinstance(m, dict) and m.get("role") in ("system", "developer"):
                c = m.get("content", "")
                if isinstance(c, list):
                    c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
                if c:
                    sys_parts.append(str(c))
            else:
                non_sys.append(m)
        if sys_parts:
            payload["messages"] = [{"role": "system", "content": "\n\n".join(sys_parts)}] + non_sys
            changed = True

    return json.dumps(payload).encode("utf-8") if changed else body


class SanitizerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def _forward(self, method: str) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length > 0 else None
        if body and method == "POST" and "/chat/completions" in self.path:
            body = sanitize_tabby_payload(body)

        headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length")}
        headers["Authorization"] = f"Bearer {MASTER_KEY}"
        req = urllib.request.Request(f"{REMOTE_BASE}{self.path}", data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                self.send_response(resp.status)
                is_sse = "text/event-stream" in resp.headers.get("Content-Type", "")
                for k, v in resp.headers.items():
                    if k.lower() not in ("transfer-encoding", "content-length"):
                        self.send_header(k, v)
                if is_sse:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    while True:
                        line = resp.readline()
                        if not line:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                            break
                        self.wfile.write(f"{len(line):X}\r\n".encode("ascii") + line + b"\r\n")
                        self.wfile.flush()
                else:
                    data = resp.read()
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
        except urllib.error.HTTPError as e:
            err = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")


if __name__ == "__main__":
    print(f"[TabbySanitizer] Listening on 127.0.0.1:{LISTEN_PORT} -> {REMOTE_BASE}", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", LISTEN_PORT), SanitizerHandler).serve_forever()
