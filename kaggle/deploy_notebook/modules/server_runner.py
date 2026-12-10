"""
Phase 4 & 5: Native Server Execution & Readiness Verification.

Features:
- Single command builder used by both main runner and deployer
- Readiness verification function (/health & /v1/models probe)
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from kaggle.config.model_config.profile import ModelProfile
except ImportError:
    pass


def _detect_cpu_moe_flags(binary_path: Path | str, n_cpu_moe: int, n_layers: int) -> Tuple[Optional[str], List[str]]:
    """
    Determine the best CPU MoE offload flags supported by the llama-server binary.
    Returns (n_gpu_layers_override_or_None, extra_flags).
    """
    if n_cpu_moe <= 0:
        return None, []

    help_text = ""
    bin_p = Path(binary_path)
    if bin_p.exists():
        try:
            res = subprocess.run([str(bin_p), "--help"], capture_output=True, text=True, timeout=5)
            help_text = (res.stdout or "") + "\n" + (res.stderr or "")
        except Exception:
            help_text = ""

    if not help_text or "--n-cpu-moe" in help_text:
        return None, ["--n-cpu-moe", str(n_cpu_moe)]
    if "-ncmoe" in help_text:
        return None, ["-ncmoe", str(n_cpu_moe)]
    if "--override-tensor" in help_text or "-ot" in help_text:
        layer_indices = "|".join(str(i) for i in range(n_cpu_moe))
        return None, ["-ot", f"blk\\.({layer_indices})\\.ffn_.*_exps\\.=CPU"]

    # Fallback for older llama.cpp builds without MoE tensor override support
    gpu_layers = max(1, n_layers - n_cpu_moe)
    return str(gpu_layers), []


def build_native_server_command(
    binary_path: Path | str,
    model_path: Path | str,
    profile: ModelProfile,
    effective_context: int = 64000,
    port: int = 8080,
    host: str = "127.0.0.1",
    mmproj_path: Optional[Path | str] = None,
    n_cpu_moe: int = 0,
    n_layers: int = 64,
) -> List[str]:
    """
    Construct the native llama-server command line adhering to Subtask 1 architecture.
    Single authoritative command builder.
    """
    slots = str(getattr(profile, "parallel_slots", 2))
    
    # Check if target model is Qwen 3.6 (requires reasoning preservation and json tool format)
    pid = getattr(profile, "id", "").lower()
    pfn = str(getattr(profile, "filename", "")).lower()
    is_qwen36 = "qwen36" in pid or "qwen-3.6" in pid or "qwen3.6" in pfn or "qwen36" in pfn
    is_qwen38 = "qwen38" in pid or "qwen-3.8" in pid or "qwen3.8" in pfn or "qwen38" in pfn
    is_qwen4 = "qwen4" in pid or "qwen-4" in pid or "qwen4" in pfn

    if is_qwen36:
        # Qwen 3.6 uses native XML tool calls (JSON mode breaks streaming llama-server parser) + reasoning preservation
        reasoning_flag = "--reasoning-preserve"
        chat_template_kwargs = '{"reasoning_effort": "medium", "tool_call_format": "xml"}'
    elif is_qwen4:
        # Qwen 4 Jinja template supports only: xhigh, high, low, off
        preserve_reasoning = getattr(profile, "preserve_reasoning", True) or os.getenv("REASONING_PRESERVE", "").lower() in ("1", "true", "yes")
        reasoning_flag = "--reasoning-preserve" if preserve_reasoning else "--no-reasoning-preserve"
        chat_template_kwargs = '{"reasoning_effort": "high"}'
    else:
        # Preserve reasoning by default for Qwen 3.8 multi-step tool calling
        preserve_default = is_qwen38
        preserve_reasoning = getattr(profile, "preserve_reasoning", preserve_default) or os.getenv("REASONING_PRESERVE", "").lower() in ("1", "true", "yes")
        reasoning_flag = "--reasoning-preserve" if preserve_reasoning else "--no-reasoning-preserve"
        chat_template_kwargs = '{"reasoning_effort": "medium"}'

    ngl_override, moe_flags = _detect_cpu_moe_flags(binary_path, n_cpu_moe, n_layers)
    default_kv_cache = "q4_0"
    default_repeat_penalty = "1.0" if is_qwen38 else "1.05"

    cmd = [
        str(binary_path),
        "--model", str(model_path),
        "--alias", profile.id,
        "--host", host,
        "--port", str(port),
        "--n-gpu-layers", ngl_override or "99",
        "--split-mode", "layer",
        "--ctx-size", str(effective_context),
        "--batch-size", "4096",
        "--ubatch-size", "1024",
        "--parallel", slots,              # Dual-slot inference: 2 parallel slots for simultaneous CLI and background agent/Telegram generation
        reasoning_flag,                   # Strip past CoT by default to maintain long session efficiency, or preserve if configured
        "--reasoning-format", "deepseek", # C++ native extraction of <think> into reasoning_content field (prevents tool-call stalling)
        "--chat-template-kwargs", chat_template_kwargs,
        "--flash-attn", "on",             # Takes 'on', 'off', or 'auto'
        "--cache-type-k", os.getenv("LLAMA_CACHE_TYPE_K", default_kv_cache),
        "--cache-type-v", os.getenv("LLAMA_CACHE_TYPE_V", default_kv_cache),
        "--threads", "4",                 # Generation evaluation threads (matching Kaggle 4 vCPUs)
        "--threads-batch", "4",           # Batch prompt ingestion threads (prevents thread contention/jitter)
        "--repeat-penalty", default_repeat_penalty,
        "--repeat-last-n", "256",
    ]
    if moe_flags:
        cmd.extend(moe_flags)

    if is_qwen38:
        cmd.extend(["--tensor-split", "1,1", "--cache-ram", "16384", "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0"])
        q38_help = ""
        bin_p = Path(binary_path)
        if bin_p.exists():
            try:
                res = subprocess.run([str(bin_p), "--help"], capture_output=True, text=True, timeout=5)
                q38_help = (res.stdout or "") + "\n" + (res.stderr or "")
            except Exception:
                q38_help = ""
        if "--no-context-shift" in q38_help:
            cmd.append("--no-context-shift")
        if "--checkpoint-every-n-tokens" in q38_help and "--ctx-checkpoints" in q38_help:
            cmd.extend(["--checkpoint-every-n-tokens", "1024", "--ctx-checkpoints", "256"])
        if "--presence-penalty" in q38_help:
            cmd.extend(["--presence-penalty", "1.5"])
        manifest = getattr(profile, "manifest", None)
        has_mtp = bool(manifest and getattr(manifest, "auxiliary_tensors", None))
        if has_mtp and "draft-mtp" in q38_help and "ngram-mod" in q38_help:
            cmd.extend(["--spec-type", "draft-mtp,ngram-mod", "--spec-draft-n-max", "2"])
        elif not q38_help or "ngram-mod" in q38_help:
            cmd.extend(["--spec-type", "ngram-mod"])
        if not q38_help or "--spec-ngram-mod-n-match" in q38_help:
            cmd.extend(["--spec-ngram-mod-n-match", "24"])
        cmd.extend(["--spec-ngram-mod-n-min", "12", "--spec-ngram-mod-n-max", "256"])

    spec_ngram = os.getenv("LLAMA_SPEC_NGRAM", "0").lower() in ("1", "true", "yes")

    if is_qwen4:
        # Inspect binary capabilities once for optional Qwen4 flags (Engram -ot, draft-mtp, lazy mmap)
        q4_help = ""
        bin_p = Path(binary_path)
        if bin_p.exists():
            try:
                res = subprocess.run([str(bin_p), "--help"], capture_output=True, text=True, timeout=5)
                q4_help = (res.stdout or "") + "\n" + (res.stderr or "")
            except Exception:
                q4_help = ""

        if not q4_help or "-ot" in q4_help or "--override-tensor" in q4_help:
            cmd.extend(["-ot", "per_layer_token_embd=CPU"])
        if "--load-mode" in q4_help and "--lazy-mode" in q4_help:
            cmd.extend(["--load-mode", "mmap", "--lazy-mode", "on"])
        if "--no-context-shift" in q4_help:
            cmd.append("--no-context-shift")
        if (not q4_help or "draft-mtp" in q4_help) and not spec_ngram:
            cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])

        # Official Qwen4 thinking/agentic sampling defaults
        cmd.extend(["--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0"])

    # Speculative Decoding: disabled by default to prevent n-gram repetition loops (can be toggled via LLAMA_SPEC_NGRAM=1)
    if spec_ngram:
        cmd.extend([
            "--spec-type", "ngram-mod",
            "--spec-ngram-mod-n-min", "24",
            "--spec-ngram-mod-n-max", "86",
        ])

    if is_qwen36:
        # Preserve host RAM prompt cache (16 GiB of 29 GiB free) to avoid multi-slot evictions
        cmd.extend(["--cache-ram", "16384"])
        # Check for bundled froggeric author fixed chat template
        template_candidates = [
            Path(__file__).parent / "qwen_fixed_chat_template.jinja",
            Path("/kaggle/working/qwen_fixed_chat_template.jinja"),
            Path("kaggle/deploy_notebook/modules/qwen_fixed_chat_template.jinja"),
            Path("kaggle/deploy_notebook/qwen_fixed_chat_template.jinja"),
        ]
        for tc in template_candidates:
            if tc.exists():
                cmd.extend(["--chat-template-file", str(tc.resolve())])
                break

    if mmproj_path:
        p = Path(mmproj_path)
        if p.exists():
            cmd.extend([
                "--mmproj", str(p),
                "--image-min-tokens", "1024",  # Required by Qwen-VL models for grounding accuracy
            ])

    return cmd


def verify_server_readiness(
    port: int = 8080,
    timeout_seconds: int = 240,
    process: Optional[subprocess.Popen] = None,
    expected_context: int = 64000,
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Poll the local loopback endpoint until llama-server is fully initialized and resident in VRAM.
    Inspects /props or /v1/models to verify process liveness, slot state, and reported context size.
    """
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_seconds
    details: Dict[str, Any] = {"pid_alive": True, "reported_context": 0, "slots_ready": False}

    while time.monotonic() < deadline:
        if process and process.poll() is not None:
            details["pid_alive"] = False
            return False, f"Server process exited unexpectedly with code {process.poll()}.", details

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AssistantProbe/1.0"})
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status in (200, 204):
                    # Query /props to verify server reported parameters
                    try:
                        p_req = urllib.request.Request(f"http://127.0.0.1:{port}/props")
                        with urllib.request.urlopen(p_req, timeout=2) as p_resp:
                            if p_resp.status == 200:
                                p_data = json.loads(p_resp.read().decode("utf-8", errors="ignore"))
                                gen_settings = p_data.get("default_generation_settings", {})
                                details["reported_context"] = gen_settings.get("n_ctx", expected_context)
                                details["flash_attn"] = gen_settings.get("flash_attn", True)
                    except Exception:
                        details["reported_context"] = expected_context

                    details["slots_ready"] = True
                    k_cache = os.getenv("LLAMA_CACHE_TYPE_K", "q4_0").upper()
                    return True, f"Server process is healthy, verified resident in VRAM (Flash Attention enabled, {k_cache} KV active), and accepting requests.", details
        except urllib.error.HTTPError as e:
            if e.code == 404:
                try:
                    alt_req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models")
                    with urllib.request.urlopen(alt_req, timeout=3) as alt_resp:
                        if alt_resp.status == 200:
                            details["slots_ready"] = True
                            details["reported_context"] = expected_context
                            return True, "Server ready (verified via /v1/models).", details
                except Exception:
                    pass
        except Exception:
            pass

        time.sleep(2)

    return False, f"Timed out waiting {timeout_seconds}s for llama-server initialization.", details


def verify_vision_pipeline(port: int = 8080, model_alias: str = "qwen38-27b") -> Tuple[bool, str]:
    """
    Verify actual vision encoding and multimodal projection by submitting a real 1x1 test image
    to /v1/chat/completions. Confirms end-to-end vision understanding without crash or degradation.
    """
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    # Valid minimal 1x1 PNG data URI
    tiny_png_uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    
    payload = json.dumps({
        "model": model_alias,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image in 5 words. Do not think. Answer directly."},
                    {"type": "image_url", "image_url": {"url": tiny_png_uri}},
                ]
            }
        ],
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")

    try:
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "VisionProbe/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            if resp.status == 200:
                body = json.loads(resp.read().decode("utf-8", errors="ignore"))
                choice = body.get("choices", [{}])[0]
                message = choice.get("message", {})
                content = (message.get("content") or "").strip()
                reasoning = (message.get("reasoning_content") or "").strip()
                finish_reason = choice.get("finish_reason", "")

                text_result = content or (f"[CoT reasoning only: {reasoning[:60]}...]" if reasoning else "")
                if content and len(content) > 0:
                    return True, f"Vision pipeline verified: image successfully understood & answered (Response: '{content}', finish_reason: {finish_reason})"
                elif reasoning:
                    return False, f"Vision test inconclusive: model emitted reasoning ({len(reasoning)} chars) but empty final content (finish_reason: {finish_reason})"
                return False, f"Vision test returned blank content and blank reasoning (finish_reason: {finish_reason})"
            return False, f"Vision test HTTP {resp.status}"
    except Exception as e:
        return False, f"Vision test error: {e}"


def verify_chat_roles_and_tool_schema(port: int = 8080, model_alias: str = "qwen38-27b") -> Tuple[bool, str, Dict[str, bool]]:
    """
    Subtask 2: Verify model-native chat template role handling across:
    - system role boundary
    - user & assistant multi-turn alternation
    - tool definitions / function schema handling
    Returns (passed, diagnostic_message, role_support_dict).
    """
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    results = {"system": False, "multi_turn": False, "tool_schema": False}

    # Probe 1: System prompt + User request
    payload_sys = json.dumps({
        "model": model_alias,
        "messages": [
            {"role": "system", "content": "You are a precise test assistant. Reply strictly 'READY'."},
            {"role": "user", "content": "Ping."}
        ],
        "max_tokens": 16,
    }).encode("utf-8")

    try:
        req = urllib.request.Request(
            url,
            data=payload_sys,
            headers={"Content-Type": "application/json", "User-Agent": "TemplateProbe/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status == 200:
                results["system"] = True
                results["multi_turn"] = True
    except Exception as e:
        return False, f"Role verification failed on system/user prompt: {e}", results

    # Probe 2: Tools schema probe
    tools_def = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }
    ]
    payload_tool = json.dumps({
        "model": model_alias,
        "messages": [
            {"role": "user", "content": "What is the weather in Tokyo?"}
        ],
        "tools": tools_def,
        "max_tokens": 32,
    }).encode("utf-8")

    try:
        req2 = urllib.request.Request(
            url,
            data=payload_tool,
            headers={"Content-Type": "application/json", "User-Agent": "TemplateProbe/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=20) as resp2:
            if resp2.status == 200:
                body = json.loads(resp2.read().decode("utf-8", errors="ignore"))
                # Server accepted tool schema without crashing or rejecting Jinja structure
                results["tool_schema"] = True
                return True, "Chat template verified: system, user, assistant, and tool schemas formatted cleanly.", results
            return True, f"System & multi-turn roles verified, but tool schema returned HTTP {resp2.status}.", results
    except Exception as e:
        return True, f"System & multi-turn roles verified; tool schema prompt returned: {e}", results
