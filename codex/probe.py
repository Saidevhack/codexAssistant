"""
CodexAssistant Endpoint Health & Active Model Introspection Probe.

Executed at CLI launch:
1. Checks connectivity and round-trip latency to the remote Kaggle GPU worker.
2. Introspects live /v1/models payload (model id, context size, quantization).
3. Automatically syncs %APPDATA%/Assistant/config.toml with the live model & context size.
4. Displays a clean, informative launch banner.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from kaggle.config.api_end_point_config.tunnel import get_tunnel_endpoint, get_worker_auth_key
from kaggle.config.model_config.catalog import ModelCatalog
from codex.config.storage import get_config_path, get_appdata_dir


def probe_remote_endpoint(timeout: float = 4.0) -> Tuple[bool, Dict[str, Any]]:
    """
    Query the remote endpoint for status, latency, and model metadata.
    """
    endpoint = get_tunnel_endpoint().rstrip("/")
    if not endpoint or "your-tunnel-subdomain" in endpoint:
        return False, {"error": "NO_ENDPOINT_CONFIGURED", "url": endpoint}

    auth_key = get_worker_auth_key()
    headers = {
        "User-Agent": "CodexAssistant/1.0",
        "Authorization": f"Bearer {auth_key}",
    }

    url = f"{endpoint}/v1/models"
    start_time = time.perf_counter()

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            if resp.status == 200:
                body = resp.read().decode("utf-8", errors="ignore")
                data = json.loads(body)
                
                # Extract model details from /v1/models list
                model_id = "unknown"
                n_ctx = 64000
                ftype = ""
                
                models_list = data.get("data") or data.get("models") or []
                if models_list and isinstance(models_list, list):
                    first = models_list[0]
                    model_id = first.get("id") or first.get("name") or first.get("model") or "unknown"
                    meta = first.get("meta") or {}
                    n_ctx = meta.get("n_ctx") or meta.get("context_length") or 64000
                    ftype = meta.get("ftype") or ""

                return True, {
                    "url": endpoint,
                    "status": "ONLINE",
                    "latency_ms": latency_ms,
                    "model_id": model_id,
                    "context_size": n_ctx,
                    "quantization": ftype,
                }
            return False, {"error": f"HTTP_{resp.status}", "url": endpoint, "latency_ms": latency_ms}
    except urllib.error.HTTPError as e:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return False, {"error": f"HTTP_{e.code}", "url": endpoint, "latency_ms": latency_ms}
    except Exception as e:
        return False, {"error": str(e), "url": endpoint}


def sync_config_with_live_model(model_id: str, context_size: int, reasoning_effort: str = "high") -> bool:
    """
    Keep %APPDATA%/Assistant/config.toml aligned with live model, context, and reasoning effort.
    """
    config_path = get_config_path()
    if not config_path.exists():
        return False

    try:
        content = config_path.read_text(encoding="utf-8")
        updated_lines = []
        effort_updated = False
        ctx_updated = False
        compact_updated = False

        compact_limit = int(context_size * 0.88)

        for line in content.splitlines():
            if line.strip().startswith("model ="):
                updated_lines.append('model = "gpt-4o"')
            elif line.strip().startswith("model_reasoning_effort ="):
                updated_lines.append(f'model_reasoning_effort = "{reasoning_effort}"')
                effort_updated = True
            elif line.strip().startswith("model_context_window ="):
                updated_lines.append(f'model_context_window = {context_size}')
                ctx_updated = True
            elif line.strip().startswith("model_auto_compact_token_limit ="):
                updated_lines.append(f'model_auto_compact_token_limit = {compact_limit}')
                compact_updated = True
            elif line.strip().startswith("tool_output_token_limit ="):
                updated_lines.append("tool_output_token_limit = 4000")
            else:
                updated_lines.append(line)

        if not effort_updated:
            new_lines = []
            for line in updated_lines:
                new_lines.append(line)
                if line.strip().startswith("model_provider ="):
                    new_lines.append(f'model_reasoning_effort = "{reasoning_effort}"')
                    effort_updated = True
            if not effort_updated:
                new_lines.insert(0, f'model_reasoning_effort = "{reasoning_effort}"')
            updated_lines = new_lines

        config_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
        return True
    except Exception:
        return False


def run_launch_probe() -> None:
    """
    Print the startup diagnostic banner before launching Codex CLI.
    """
    appdata = get_appdata_dir()
    ok, info = probe_remote_endpoint(timeout=3.5)

    print("\n" + "=" * 62)
    print("           CodexAssistant Endpoint Health Check           ")
    print("=" * 62)

    if ok:
        model_id = info["model_id"]
        ctx = info["context_size"]
        lat = info["latency_ms"]
        url = info["url"]
        
        # Match against our model catalog profile
        profile = ModelCatalog.get_by_id(model_id)
        display_name = profile.display_name if profile else model_id
        has_vision = profile.has_vision if profile else ("vl" in model_id.lower() or "vision" in model_id.lower())
        slots = getattr(profile, "parallel_slots", 1) if profile else 1

        # In multi-slot setups, each slot receives an equal slice of total context.
        # Codex CLI operates in Slot 0, so its context window & auto-compact limit
        # must match its actual per-slot boundary to prevent slot overflow.
        slot_ctx = ctx // slots if slots > 1 else ctx

        from codex.proxy.thinking_state import get_thinking_enabled, get_reasoning_effort
        think_on = get_thinking_enabled()
        effort = get_reasoning_effort() if think_on else "none"
        think_status_str = f"ON ({effort.upper()} effort)" if think_on else "OFF (THINK STOP active)"

        # Auto-align the local Codex profile with per-slot context window
        sync_config_with_live_model(model_id, slot_ctx, reasoning_effort=effort)

        # Sync modular MCP servers (subagent, etc.) into config.toml (Disabled: focusing exclusively on Codex native tools)
        # try:
        #     from codex.mcp.registry import get_registry
        #     get_registry().sync_to_config_toml()
        # except Exception:
        #     pass

        print(f"  • Endpoint Status  : [ONLINE] ({lat} ms round-trip)")
        print(f"  • Remote Tunnel    : {url}")
        print(f"  • Active Model     : {display_name}")
        if slots > 1:
            print(f"  • Live Context     : {slot_ctx:,} tokens/slot (Total {ctx:,} across {slots} slots | Auto-compact at ~{int(slot_ctx*0.88):,})")
        else:
            print(f"  • Live Context     : {ctx:,} tokens (Auto-compact at ~{int(ctx*0.88):,})")
        print(f"  • Multimodal Vision: {'Yes (Enabled)' if has_vision else 'No'}")
        print(f"  • Thinking Control : {think_status_str} (Use: think on|off|stop|low|high)")
        print(f"  • Codex Profile    : Synced with active model in %APPDATA%\\Assistant")
    else:
        err = info.get("error", "UNKNOWN")
        url = info.get("url", "None")
        print(f"  • Endpoint Status  : [OFFLINE] ({err})")
        print(f"  • Configured Tunnel: {url}")
        print(f"  • Notice           : Remote Kaggle worker is not responding.")
        print(f"  • Solution         : Run 'codex-assistant hub' -> Option [6] to deploy.")
    print("=" * 62 + "\n")


if __name__ == "__main__":
    run_launch_probe()
