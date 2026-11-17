"""
Codex Universal Proxy Server Entrypoint.

Starts the local HTTP proxy on port 8000:
    python -m codex.server
"""
from __future__ import annotations

import os
import signal
import sys
import threading
from typing import Optional

from codex.proxy.handler import CodexProxyHandler, ThreadingHTTPServer, get_active_model_id


def run_proxy_server(port: int = 8000, host: str = "127.0.0.1") -> None:
    """Run the proxy server continuously until interrupted."""
    port_env = os.environ.get("CODEX_PROXY_PORT") or os.environ.get("LOCAL_API_PORT")
    if port_env:
        try:
            port = int(port_env)
        except ValueError:
            pass

    server_address = (host, port)
    server = ThreadingHTTPServer(server_address, CodexProxyHandler)
    active_model = get_active_model_id()

    print(f"[*] Codex Local Proxy Server listening on http://{host}:{port}")
    print(f"[*] Active Wire Model Target: {active_model}")
    print("[*] Press Ctrl+C to terminate.")

    def _shutdown_handler(signum, frame):
        print("\n[*] Shutting down Codex Proxy Server...")
        threading.Thread(target=server.shutdown).start()

    try:
        signal.signal(signal.SIGINT, _shutdown_handler)
        signal.signal(signal.SIGTERM, _shutdown_handler)
    except (ValueError, AttributeError):
        pass

    try:
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        server.server_close()
        print("[+] Codex Proxy Server stopped cleanly.")


if __name__ == "__main__":
    run_proxy_server()
