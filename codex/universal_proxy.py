"""
Bridge between CodexAssistant (Kaggle tunnel + .env + CODEX_HOME) and the cloned
codex-universal-proxy Node.js service.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from kaggle.config.api_end_point_config.tunnel import get_tunnel_endpoint, get_worker_auth_key

DEFAULT_UNIVERSAL_PROXY_PORT = 11436
DEFAULT_ADAPTOR_PORT = 8787
DEFAULT_PRESET_NAME = "kaggle"


def get_universal_proxy_dir() -> Path:
    """Return the root directory of the cloned codex-universal-proxy repo."""
    return Path(__file__).resolve().parent.parent / "codex-universal-proxy"


def get_universal_proxy_bin() -> Path:
    """Return the path to the codex-universal-proxy CLI entrypoint."""
    return get_universal_proxy_dir() / "bin" / "codex-universal-proxy"


def find_node_binary() -> str:
    """Resolve the Node.js executable path."""
    found = shutil.which("node")
    if found:
        return found
    raise FileNotFoundError("Node.js ('node') was not found in PATH.")


def _normalize_v1_url(endpoint: str) -> str:
    cleaned = endpoint.strip().rstrip("/")
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def build_preset_add_command(
    endpoint: str,
    api_key: str,
    model_id: str,
    preset_name: str = DEFAULT_PRESET_NAME,
    node_bin: Optional[str] = None,
    proxy_bin: Optional[Path] = None,
) -> List[str]:
    """Build the `codex-universal-proxy preset add` command for the Kaggle endpoint."""
    node = node_bin or find_node_binary()
    cli = str(proxy_bin or get_universal_proxy_bin())
    resolved_model = (model_id or "").strip() or "gpt-5.5"
    models = f"{resolved_model},gpt-5.5" if resolved_model != "gpt-5.5" else "gpt-5.5"
    return [
        node,
        cli,
        "preset",
        "add",
        preset_name,
        "--adaptor",
        "chat-completion",
        "--url",
        _normalize_v1_url(endpoint),
        "--models",
        models,
        "--default-model",
        resolved_model,
        "--api-key",
        api_key,
    ]


def build_serve_command(
    preset_name: str = DEFAULT_PRESET_NAME,
    node_bin: Optional[str] = None,
    proxy_bin: Optional[Path] = None,
    model_override: Optional[str] = None,
) -> List[str]:
    """Build the `codex-universal-proxy serve` command."""
    node = node_bin or find_node_binary()
    cli = str(proxy_bin or get_universal_proxy_bin())
    cmd = [node, cli, "serve", "--preset", preset_name]
    if model_override and model_override.strip():
        cmd.extend(["--model-override", model_override.strip()])
    cmd.append("--replace")
    return cmd


def _wait_for_port(port: int, host: str = "127.0.0.1", timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.25)
            if sock.connect_ex((host, port)) == 0:
                return True
        time.sleep(0.15)
    return False


def start_universal_proxy(
    port: int = DEFAULT_UNIVERSAL_PROXY_PORT,
    model_id: str = "gpt-5.5",
    codex_home: Optional[str] = None,
    preset_name: str = DEFAULT_PRESET_NAME,
    verbose: bool = False,
    model_override: Optional[str] = None,
) -> subprocess.Popen:
    """Configure the Kaggle preset and start codex-universal-proxy in the background."""
    proxy_bin = get_universal_proxy_bin()
    if not proxy_bin.exists():
        raise FileNotFoundError(f"codex-universal-proxy CLI not found at {proxy_bin}")

    endpoint = get_tunnel_endpoint().strip()
    if not endpoint or "your-tunnel-subdomain" in endpoint:
        raise RuntimeError(
            "REMOTE_TUNNEL_URL is not configured in .env. Set it to your live Kaggle tunnel URL first."
        )

    api_key = get_worker_auth_key()
    node_bin = find_node_binary()

    env: Dict[str, str] = dict(os.environ)
    env["PROXY_PORT"] = str(port)
    env.setdefault("CHAT_COMPLETION_ADAPTOR_PORT", str(DEFAULT_ADAPTOR_PORT))
    env.setdefault(
        "CHAT_COMPLETION_MAX_TOKENS",
        os.environ.get("MAX_TOKENS") or os.environ.get("RESERVED_OUTPUT_TOKENS") or "8192",
    )
    env.setdefault("CHAT_COMPLETION_REQUEST_TIMEOUT_MS", "300000")
    env.setdefault("CHAT_COMPLETION_AUTO_CONTINUE_TURNS", "0")
    env.setdefault("PROXY_MAX_STREAM_LOOPS", "20")
    env.setdefault("CODEX_ASSISTANT_PYTHON", sys.executable)
    env.setdefault("CODEX_ASSISTANT_ROOT", str(Path(__file__).resolve().parent.parent))
    if codex_home:
        env["CODEX_HOME"] = codex_home

    stdio_target = None if verbose else subprocess.DEVNULL
    preset_cmd = build_preset_add_command(
        endpoint=endpoint,
        api_key=api_key,
        model_id=model_id,
        preset_name=preset_name,
        node_bin=node_bin,
        proxy_bin=proxy_bin,
    )
    subprocess.run(preset_cmd, env=env, check=True, stdout=stdio_target, stderr=stdio_target)

    serve_cmd = build_serve_command(
        preset_name=preset_name,
        node_bin=node_bin,
        proxy_bin=proxy_bin,
        model_override=model_override,
    )
    proc = subprocess.Popen(
        serve_cmd,
        cwd=str(get_universal_proxy_dir()),
        env=env,
        stdout=stdio_target,
        stderr=stdio_target,
    )

    if not _wait_for_port(port):
        stop_universal_proxy(proc)
        raise RuntimeError(f"codex-universal-proxy failed to listen on 127.0.0.1:{port}")

    return proc


def stop_universal_proxy(proc: Optional[subprocess.Popen]) -> None:
    """Cleanly terminate the codex-universal-proxy child process."""
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def launch_codex_desktop_app() -> bool:
    """Best-effort launch of the installed Codex Desktop App on Windows."""
    if sys.platform != "win32":
        return False

    explicit = os.environ.get("CODEX_DESKTOP_APP_PATH", "").strip()
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit))

    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    prog_files = Path(os.environ.get("PROGRAMFILES", ""))
    candidates.extend([
        local_app / "Programs" / "Codex" / "Codex.exe",
        local_app / "OpenAI" / "Codex" / "Codex.exe",
        prog_files / "Codex" / "Codex.exe",
        prog_files / "OpenAI" / "Codex" / "Codex.exe",
    ])

    for exe in candidates:
        if exe.is_file():
            try:
                subprocess.Popen([str(exe)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
            except Exception:
                pass

    # Microsoft Store / MSIX fallback via StartApps AppID (AppID is OpenAI.Codex_... even when Name is "ChatGPT")
    try:
        ps = (
            "$app = Get-StartApps | Where-Object { $_.AppID -like '*OpenAI.Codex*' -or $_.Name -match '^Codex$|^OpenAI Codex' } | Select-Object -First 1; "
            "if (-not $app) { $app = Get-StartApps | Where-Object { $_.Name -like '*Codex*' } | Select-Object -First 1 }; "
            "if ($app) { Start-Process 'explorer.exe' \"shell:AppsFolder\\$($app.AppID)\"; exit 0 } else { exit 1 }"
        )
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=8,
        )
        if res.returncode == 0:
            return True
    except Exception:
        pass

    # Official `codex app` CLI launcher fallback
    codex_bin = shutil.which("codex") or str(Path(os.environ.get("APPDATA", "")) / "npm" / "codex.cmd")
    if codex_bin and Path(codex_bin).exists():
        try:
            subprocess.Popen([codex_bin, "app"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception:
            pass

    return False


def _resolve_desktop_context_limits() -> tuple[int, int]:
    """Resolve (model_context_window, model_auto_compact_token_limit) from env or defaults."""
    compact_raw = os.environ.get("MODEL_AUTO_COMPACT_TOKENS", "").strip()
    for key in ("MODEL_CONTEXT_TOKENS", "N_CTX"):
        raw = os.environ.get(key, "").strip()
        if raw.isdigit() and int(raw) > 0:
            ctx = int(raw)
            compact = int(compact_raw) if (compact_raw.isdigit() and int(compact_raw) > 0) else int(ctx * 0.8)
            return ctx, compact
    return 150000, 120000


def sync_desktop_context_limits(
    codex_home: Path,
    context_window: Optional[int] = None,
    compact_limit: Optional[int] = None,
) -> None:
    """Enforce realistic context window & auto-compact limits in ~/.codex/config.toml and model catalog JSON."""
    import json

    default_ctx, default_compact = _resolve_desktop_context_limits()
    ctx = context_window or default_ctx
    compact = compact_limit or default_compact

    cfg_path = codex_home / "config.toml"
    active_model = os.environ.get("ASSISTANT_MODEL", "").lower()
    is_qwen4_active = "qwen4" in active_model
    is_qwen38_active = "qwen38" in active_model or "qwen3.8" in active_model
    if cfg_path.exists():
        text = cfg_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        out: List[str] = []
        saw_ctx = False
        saw_compact = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("model_context_window"):
                out.append(f"model_context_window = {ctx}")
                saw_ctx = True
            elif stripped.startswith("model_auto_compact_token_limit"):
                out.append(f"model_auto_compact_token_limit = {compact}")
                saw_compact = True
            elif is_qwen4_active and stripped.startswith("model_reasoning_effort") and '"medium"' in stripped:
                out.append('model_reasoning_effort = "high"')
            else:
                out.append(line)

        if not saw_ctx:
            out.insert(0, f"model_context_window = {ctx}")
        if not saw_compact:
            idx = next((i + 1 for i, l in enumerate(out) if l.strip().startswith("model_context_window")), 0)
            out.insert(idx, f"model_auto_compact_token_limit = {compact}")

        cfg_path.write_text("\n".join(out) + "\n", encoding="utf-8")

    for catalog_name in ("codex-universal-models-working.json", "codex-universal-models.json"):
        cat_path = codex_home / catalog_name
        if not cat_path.exists():
            continue
        try:
            data = json.loads(cat_path.read_text(encoding="utf-8"))
            models = data.get("models")
            if isinstance(models, list):
                changed = False
                default_levels = [
                    {"effort": "low", "description": "Fast responses with lighter reasoning"},
                    {"effort": "medium", "description": "Balances speed and reasoning depth for everyday tasks"},
                    {"effort": "high", "description": "Greater reasoning depth for complex problems"},
                ]
                qwen4_levels = [
                    {"effort": "low", "description": "Fast responses with lighter reasoning"},
                    {"effort": "high", "description": "Greater reasoning depth for complex problems"},
                    {"effort": "xhigh", "description": "Maximum reasoning depth for hard problems"},
                ]
                qwen38_levels = [
                    {"effort": "low", "description": "Fast responses with lighter reasoning"},
                    {"effort": "medium", "description": "Balances speed and reasoning depth for everyday tasks"},
                    {"effort": "high", "description": "Greater reasoning depth for complex problems"},
                ]
                for m in models:
                    if isinstance(m, dict):
                        if m.get("context_window") != ctx:
                            m["context_window"] = ctx
                            changed = True
                        if m.get("auto_compact_token_limit") != compact:
                            m["auto_compact_token_limit"] = compact
                            changed = True
                        slug = str(m.get("slug") or m.get("id") or "").lower()
                        if "qwen4" in slug or is_qwen4_active:
                            if m.get("supported_reasoning_levels") != qwen4_levels:
                                m["supported_reasoning_levels"] = qwen4_levels
                                changed = True
                            if m.get("default_reasoning_level") in (None, "", "medium"):
                                m["default_reasoning_level"] = "high"
                                changed = True
                        elif "qwen38" in slug or "qwen3.8" in slug or is_qwen38_active:
                            if m.get("supported_reasoning_levels") != qwen38_levels:
                                m["supported_reasoning_levels"] = qwen38_levels
                                changed = True
                            if m.get("default_reasoning_level") in (None, ""):
                                m["default_reasoning_level"] = "medium"
                                changed = True
                        else:
                            if not m.get("supported_reasoning_levels"):
                                m["supported_reasoning_levels"] = default_levels
                                changed = True
                            if not m.get("default_reasoning_level"):
                                m["default_reasoning_level"] = "medium"
                                changed = True
                        if m.get("supports_reasoning_summaries") is not True:
                            m["supports_reasoning_summaries"] = True
                            changed = True
                if changed:
                    cat_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass


def run_desktop_proxy_session(
    port: Optional[int] = None,
    preset_name: str = DEFAULT_PRESET_NAME,
    verbose: bool = True,
) -> int:
    """Run codex-universal-proxy against ~/.codex so the Codex Desktop App can connect."""
    from codex.proxy.handler import get_active_model_id

    resolved_port = port or int(os.environ.get("UNIVERSAL_PROXY_PORT", DEFAULT_UNIVERSAL_PROXY_PORT))
    desktop_codex_home = Path(os.environ.get("CODEX_DESKTOP_HOME") or (Path.home() / ".codex"))
    desktop_codex_home.mkdir(parents=True, exist_ok=True)
    active_model = get_active_model_id()

    print(f"[*] Configuring codex-universal-proxy for Codex Desktop App...")
    print(f"    CODEX_HOME : {desktop_codex_home}")
    print(f"    Model      : {active_model}")

    proc = start_universal_proxy(
        port=resolved_port,
        model_id=active_model,
        codex_home=str(desktop_codex_home),
        preset_name=preset_name,
        verbose=verbose,
        model_override=active_model,
    )
    sync_desktop_context_limits(desktop_codex_home)
    print(f"[+] codex-universal-proxy is live at http://127.0.0.1:{resolved_port}/v1")
    if launch_codex_desktop_app():
        print("[+] Launched Codex Desktop App. Keep this window open (Press Ctrl+C to stop the proxy).")
    else:
        print("[*] Open or restart the Codex Desktop App now. Press Ctrl+C to stop the proxy.")

    try:
        return proc.wait()
    except KeyboardInterrupt:
        print("\n[*] Stopping codex-universal-proxy...")
        return 0
    finally:
        stop_universal_proxy(proc)


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0].lower() if args else "desktop"
    if cmd in ("desktop", "--desktop", "app"):
        quiet = any(a in ("-q", "--quiet") for a in args[1:])
        return run_desktop_proxy_session(verbose=not quiet)
    print(f"Unknown command: {cmd}. Usage: python -m codex.universal_proxy desktop")
    return 2


if __name__ == "__main__":
    sys.exit(main())

