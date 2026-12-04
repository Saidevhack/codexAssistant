"""
CodexAssistant Unified In-Process Runner & Lifecycle Controller.

Lives cleanly inside the codex/ package so the project root has zero loose scripts.
Lifecycle:
1. Runs endpoint health check & auto-aligns active Qwen model profile.
2. Boots local proxy server on 127.0.0.1:8000 in a managed thread.
3. Injects isolated CODEX_HOME and OPENAI_BASE_URL into environment.
4. Launches official Codex CLI with explicit proxy profile overrides.
5. On exit (Ctrl+C, session finish), cleanly terminates the proxy and frees port 8000.
"""
from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List

# Ensure codexAssistant root is always in sys.path regardless of cwd
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from codex.config.storage import get_appdata_dir
from codex.probe import run_launch_probe
from codex.proxy.handler import CodexProxyHandler, ThreadingHTTPServer, get_active_model_id


def _is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Fast socket probe to avoid spawning PowerShell when the port is already free."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.15)
        return sock.connect_ex((host, port)) == 0


def free_port(port: int = 8000) -> None:
    """Terminate any stale processes occupying the proxy port so fresh proxy is guaranteed."""
    if not _is_port_in_use(port):
        return
    if sys.platform == "win32":
        try:
            ps_script = (
                f"$conns = Get-NetTCPConnection -LocalPort {port} -ErrorAction SilentlyContinue; "
                "if ($conns) { $conns | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { if ($_ -and $_ -ne $PID) { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue } } }"
            )
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4)
            time.sleep(0.3)
        except Exception:
            pass


def start_in_process_proxy(port: int = 8000, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    """Start local proxy in a daemon thread and return the server instance."""
    free_port(port)
    server = ThreadingHTTPServer((host, port), CodexProxyHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    return server


def find_codex_binary() -> str:
    """Resolve the codex executable path."""
    bin_path = os.environ.get("CODEX_BIN_PATH")
    if bin_path and os.path.exists(bin_path):
        return bin_path

    found = shutil.which("codex")
    if found:
        return found

    # Windows npm fallback
    npm_codex = Path(os.environ.get("APPDATA", "")) / "npm" / "codex.cmd"
    if npm_codex.exists():
        return str(npm_codex)

    return "codex"


def cleanup_stale_daemons() -> None:
    """Terminate orphan background app-server daemons that cause input lag & key repetition."""
    appdata = get_appdata_dir()
    daemon_dir = appdata / "app-server-daemon"
    had_daemon_files = False
    if daemon_dir.exists():
        for fname in ("daemon.lock", "daemon.pid", "daemon-updater.pid", "daemon-updater.pid.lock"):
            p = daemon_dir / fname
            if p.exists():
                had_daemon_files = True
                try:
                    p.unlink()
                except Exception:
                    pass
    if had_daemon_files and sys.platform == "win32":
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'app-server' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=4,
            )
        except Exception:
            pass


def run_assistant_session(caller_dir: str, extra_args: List[str]) -> int:
    """Run the complete CodexAssistant session with in-process proxy lifecycle."""
    verbose = any(a in ("-v", "--verbose") for a in extra_args)
    cli_extra_args = [a for a in extra_args if a not in ("-v", "--verbose")]

    def log(msg: str) -> None:
        if verbose:
            print(msg)

    # 0. Clean stale background daemons to avoid keyboard input stutter
    cleanup_stale_daemons()

    # Silence noisy background HTTP client logs from leaking into Codex TUI terminal
    import logging
    for logger_name in ("httpx", "httpcore", "urllib3", "codex.proxy.web_search"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    # 1. Run live health probe & auto-sync config (quiet by default to avoid CLI terminal pollution)
    run_launch_probe(quiet=not verbose)

    port = int(os.environ.get("CODEX_PROXY_PORT", os.environ.get("LOCAL_API_PORT", 8000)))
    active_model = get_active_model_id()

    # 2. Start the local proxy route
    log(f"[*] Opening local proxy route on port {port}...")
    try:
        server = start_in_process_proxy(port=port)
        log(f"[+] Proxy route is live: http://127.0.0.1:{port}/v1")
    except OSError as e:
        log(f"[!] Warning: Port {port} binding issue: {e}")
        server = None

    # 3. Configure environment variables for official Codex CLI
    appdata = str(get_appdata_dir())
    env = dict(os.environ)
    env["CODEX_HOME"] = appdata
    env["OPENAI_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
    env["OPENAI_API_BASE"] = f"http://127.0.0.1:{port}/v1"
    env["OPENAI_API_KEY"] = "assistant-local-key"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    project_root = str(Path(__file__).resolve().parent.parent)
    cur_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{project_root};{cur_pypath}" if cur_pypath else project_root

    # 4. Resolve working directory & arguments
    work_dir = caller_dir if (caller_dir and os.path.isdir(caller_dir)) else os.getcwd()
    env["CALLER_DIR"] = work_dir
    env["ASSISTANT_WORKSPACE"] = work_dir
    os.environ["CALLER_DIR"] = work_dir
    os.environ["ASSISTANT_WORKSPACE"] = work_dir
    try:
        (get_appdata_dir() / "active_workspace.txt").write_text(work_dir, encoding="utf-8")
    except Exception:
        pass
    codex_bin = find_codex_binary()

    # Explicitly lock configuration to our assistant-gpu-proxy and active model,
    # preventing any parent ~/.codex/config.toml from overriding the model provider.
    # Note: We do NOT pass model_reasoning_effort via -c so it dynamically tracks
    # %APPDATA%/Assistant/config.toml in real-time as the user toggles thinking.
    cmd_args = [
        codex_bin,
        "-C", work_dir,
        "--no-daemon",
        "-c", 'model="gpt-5.5"',
        "-c", 'model_provider="assistant-gpu-proxy"',
        "-c", f'model_providers.assistant-gpu-proxy.base_url="http://127.0.0.1:{port}/v1"',
        "-c", 'model_providers.assistant-gpu-proxy.wire_api="responses"',
        "--enable", "multi_agent_v2",
        "--enable", "subagent_thread_environments",
        "--enable", "runtime_agent_instances",
        "-c", "agents.enabled=true",
    ]

    has_model_flag = any(a in ("-m", "--model") for a in cli_extra_args)
    if not has_model_flag:
        cmd_args.extend(["-m", "gpt-5.5"])

    has_sandbox_flag = any(a in ("-s", "--sandbox") for a in cli_extra_args)
    if not has_sandbox_flag:
        cmd_args.extend(["--sandbox", "danger-full-access"])

    has_search_flag = any(a == "--search" for a in cli_extra_args)
    if not has_search_flag:
        cmd_args.append("--search")
    cmd_args.extend(["-c", "tools.web_search=true"])

    cmd_args.extend(cli_extra_args)

    log(f"Launching Codex CLI [{active_model} GPU via gpt-5.5 client profile] in: {work_dir}\n")

    exit_code = 0
    try:
        # Launch official Codex CLI targeted at caller's directory
        res = subprocess.run(cmd_args, cwd=work_dir, env=env)
        exit_code = res.returncode
    except KeyboardInterrupt:
        exit_code = 130
    except Exception as e:
        print(f"[ERROR] Failed to run Codex CLI: {e}")
        exit_code = 1
    finally:
        # 5. Clean shutdown: automatically close proxy route & background processes
        log("\n[*] Stopping background proxy server and freeing port...")
        if server is not None:
            try:
                server.shutdown()
                server.server_close()
            except Exception:
                pass
        free_port(port)
        cleanup_stale_daemons()
        log(f"[+] Proxy port ({port}) stopped and freed cleanly.")

    return exit_code


def main() -> None:
    args = sys.argv[1:]
    caller = ""
    extra: List[str] = []

    if args:
        # If first arg is an existing directory, treat it as caller working dir
        if os.path.isdir(args[0]):
            caller = args[0]
            extra = args[1:]
        else:
            caller = os.environ.get("CALLER_DIR", os.getcwd())
            extra = args
    else:
        caller = os.environ.get("CALLER_DIR", os.getcwd())

    sys.exit(run_assistant_session(caller, extra))


if __name__ == "__main__":
    main()
