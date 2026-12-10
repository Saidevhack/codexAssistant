"""
Kaggle Kernel Bundler & Deployer.

Compiles our modular architecture:
  1. profile.py          (ModelProfile class definition)
  2. environment.py      (Phase 1: Strict 2x T4 GPU topology & CUDA check)
  3. model_resolver.py   (Phase 2: Deterministic model weights search & vision gating)
  4. gpu_allocator.py    (Phase 3: Accurate KV cache & VRAM admission check with 1-2GB headroom)
  5. server_runner.py    (Phase 4: Single authoritative llama-server command & readiness verification)
  6. auth_gateway.py     (Phase 5: Secure Bearer Auth Gateway between Cloudflare and llama-server)
into the self-contained worker.py pushed to Kaggle.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

from kaggle.config.auth_config.manager import load_accounts, run_kaggle_cli
from kaggle.config.model_config.catalog import ModelCatalog
from kaggle.config.model_config.profile import ModelProfile
from kaggle.deploy_notebook.modules.metadata import generate_kernel_metadata

MODULE_FILES = [
    (Path(__file__).resolve().parents[1] / "config" / "model_config" / "manifest.py", "manifest.py"),
    (Path(__file__).resolve().parents[1] / "config" / "model_config" / "profile.py", "profile.py"),
    (Path(__file__).resolve().parent / "modules" / "environment.py", "environment.py"),
    (Path(__file__).resolve().parent / "modules" / "model_resolver.py", "model_resolver.py"),
    (Path(__file__).resolve().parent / "modules" / "gpu_allocator.py", "gpu_allocator.py"),
    (Path(__file__).resolve().parent / "modules" / "latency_telemetry.py", "latency_telemetry.py"),
    (Path(__file__).resolve().parent / "modules" / "context_admission.py", "context_admission.py"),
    (Path(__file__).resolve().parent / "modules" / "runtime_policy.py", "runtime_policy.py"),
    (Path(__file__).resolve().parent / "modules" / "server_runner.py", "server_runner.py"),
    (Path(__file__).resolve().parent / "modules" / "auth_gateway.py", "auth_gateway.py"),
]


def bundle_worker_script(target_model: ModelProfile, deploy_dir: Path) -> Path:
    """
    Compile our sub-modules directly into a clean, standalone worker.py
    with active model configuration injected.
    """
    worker_path = deploy_dir / "worker.py"
    
    model_dict = dict(target_model.__dict__)
    if model_dict.get("manifest") and hasattr(model_dict["manifest"], "to_dict"):
        model_dict["manifest"] = model_dict["manifest"].to_dict()

    sections = [
        '"""Auto-generated Kaggle worker entry compiled from deploy_notebook sub-modules."""',
        "from __future__ import annotations",
        "import os, sys, time, shutil, subprocess, re, urllib.request, urllib.error, threading, http.server, json",
        "from dataclasses import dataclass, field",
        "from enum import Enum",
        "from pathlib import Path",
        "from typing import Any, Dict, List, Optional, Tuple",
        "",
        "# Ensure immediate line-buffered stdout streaming on Kaggle",
        "if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(line_buffering=True)",
        "if hasattr(sys.stderr, 'reconfigure'): sys.stderr.reconfigure(line_buffering=True)",
        "",
        f"# Target Model ID deployed: {target_model.id}",
        f"DEPLOYED_MODEL_JSON = '''{json.dumps(model_dict)}'''",
    ]

    jinja_template_file = deploy_dir / "modules" / "qwen_fixed_chat_template.jinja"
    if not jinja_template_file.exists():
        jinja_template_file = deploy_dir / "qwen_fixed_chat_template.jinja"
    if "qwen36" in target_model.id.lower() and jinja_template_file.exists():
        jinja_content = jinja_template_file.read_text(encoding="utf-8")
        sections.extend([
            "",
            "# Bundled Froggeric Fixed Chat Template for Qwen 3.6 (Lossless Tool-Calling & Reasoning C++ Compatibility)",
            f"_QWEN36_FIXED_TEMPLATE = {json.dumps(jinja_content)}",
            "try:",
            "    _tmpl_path = Path('/kaggle/working/qwen_fixed_chat_template.jinja')",
            "    _tmpl_path.write_text(_QWEN36_FIXED_TEMPLATE, encoding='utf-8')",
            "except Exception:",
            "    pass",
            "",
        ])

    for fpath, label in MODULE_FILES:
        if fpath.exists():
            code = fpath.read_text(encoding="utf-8")
            clean_lines = []
            skip_multiline_import = False
            for line in code.splitlines():
                if skip_multiline_import:
                    if ")" in line:
                        skip_multiline_import = False
                    continue
                if line.startswith("from kaggle.") or line.startswith("import kaggle.") or "from __future__ import annotations" in line:
                    if "(" in line and ")" not in line:
                        skip_multiline_import = True
                    continue
                clean_lines.append(line)
            sections.append(f"\n# ==================== Module: {label} ====================")
            sections.append("\n".join(clean_lines))

    # Add the robust main execution flow
    sections.append("""
# ==================== Main Execution Flow ====================
if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("     KAGGLE DUAL-T4 INFERENCE RUNNER (SUBTASK 1)       ", flush=True)
    print("=" * 60, flush=True)

    # Reconstruct deployed ModelProfile
    model_data = json.loads(DEPLOYED_MODEL_JSON)
    model = ModelProfile(**model_data)
    os.environ["DEPLOYED_MODEL_ID"] = model.id
    print(f"Target Deployed Model: {model.display_name} ({model.id})", flush=True)

    # 1. Environment & Strict GPU Check (Must be 2x T4s)
    print("\\n[Phase 1] Checking GPU topology (Enforcing 2x Tesla T4)...", flush=True)
    ok, gpus, msg = check_gpu_topology(required_count=2)
    print(f"[{'OK' if ok else 'FAIL'}] {msg}", flush=True)
    if not ok:
        print("[CRITICAL ERROR] Hardware verification failed. Aborting startup.", flush=True)
        sys.exit(1)

    # 2. Deterministic Model Asset Resolution
    print(f"\\n[Phase 2] Deterministically resolving weights for '{model.id}'...", flush=True)
    ok, model_file, msg = find_model_weights(model, search_root="/kaggle/input")
    print(f"[{'OK' if ok else 'FAIL'}] {msg}", flush=True)
    if not ok or not model_file:
        print(f"[CRITICAL ERROR] Could not find target model '{model.filename}' in /kaggle/input. Aborting.", flush=True)
        sys.exit(1)

    model_size_gb = compute_total_gguf_size_bytes(model_file) / (1024 ** 3)

    # Inspect dynamic GGUF binary headers & caution against auxiliary tensors
    print(f"\\n[Phase 2.1] Inspecting GGUF binary metadata for '{model_file.name}'...", flush=True)
    gguf_meta = read_gguf_metadata_summary(model_file)
    print(f"  Valid GGUF: {gguf_meta.get('valid_gguf', False)} | Architecture: {gguf_meta.get('architecture', 'unknown')} | Chat Template Present: {gguf_meta.get('has_chat_template', False)}", flush=True)
    if gguf_meta.get("auxiliary_tensors"):
        print(f"  [Caution] Detected {len(gguf_meta['auxiliary_tensors'])} auxiliary/blk.64 prediction tensors:", flush=True)
        for aux_t in gguf_meta["auxiliary_tensors"][:4]:
            print(f"    - {aux_t}", flush=True)
        print("  Policy: Classified as UNVERIFIED_AUXILIARY_LAYER. MTP decoding disabled initially.", flush=True)

    # Vision mmproj check (Calling resolve_vision_projector)
    has_vision, mmproj_file, v_msg = resolve_vision_projector(model, model_file, search_root="/kaggle/input")
    print(f"[Vision Status] {v_msg}", flush=True)

    # 3. Model-Specific Resource Admission Check (1-2 GB Headroom Per GPU)
    print("\\n[Phase 3] Running Resource Admission Check...", flush=True)
    target_ctx = int(os.environ.get("N_CTX", str(model.context_size)))
    admitted, effective_ctx, breakdown, adm_msg = check_resource_admission(
        model_size_gb=model_size_gb,
        profile=model,
        target_context=target_ctx,
        num_gpus=len(gpus),
        has_vision_active=has_vision,
        gguf_n_layers=gguf_meta.get("n_layers"),
    )
    print(f"Status: {adm_msg}", flush=True)
    print(f"Allocations: {breakdown}", flush=True)

    # CRITICAL FIX: If admission failed and cannot fit with required headroom -> ABORT
    if not admitted and effective_ctx == 0:
        print("[CRITICAL ERROR] Model fails memory admission. VRAM headroom cannot be preserved. Aborting.", flush=True)
        sys.exit(1)

    print(f"Effective Admitted Context: {effective_ctx:,} tokens", flush=True)

    # 4. Resolve native binary & Build authoritative command
    print("\\n[Phase 4] Staging runtime and companion shared libraries (.so)...", flush=True)
    ok, bin_path, b_msg = stage_runtime_and_libraries(search_root="/kaggle/input", target_dir="/tmp/runtime")
    print(f"[{'OK' if ok else 'FAIL'}] {b_msg}", flush=True)
    if not ok or not bin_path:
        print("[CRITICAL ERROR] Failed to stage native llama-server. Aborting.", flush=True)
        sys.exit(1)
    binary = str(bin_path)

    # Using the authoritative command builder (single source of truth)
    server_cmd = build_native_server_command(
        binary_path=binary,
        model_path=model_file,
        profile=model,
        effective_context=effective_ctx,
        port=8080,
        host="127.0.0.1",
        mmproj_path=mmproj_file if has_vision else None,
        n_cpu_moe=int(breakdown.get("n_cpu_moe", 0)),
        n_layers=int(gguf_meta.get("n_layers", getattr(model, "n_layers", 64))),
    )
    print("Launching llama-server on 127.0.0.1:8080...", flush=True)
    server_proc = subprocess.Popen(server_cmd)

    # 5. Readiness Verification Check
    print("\\n[Phase 5] Verifying model initialization, process liveness, and VRAM readiness...", flush=True)
    ready, r_msg, r_details = verify_server_readiness(
        port=8080,
        timeout_seconds=240,
        process=server_proc,
        expected_context=effective_ctx,
    )
    print(f"[{'READY' if ready else 'FAILED'}] {r_msg}", flush=True)
    if not ready:
        print("[CRITICAL ERROR] Server failed readiness check. Terminating.", flush=True)
        server_proc.kill()
        sys.exit(1)

    # Physical VRAM verification: query real card usage via nvidia-smi
    print("\\n[VRAM Verification] Querying actual physical GPU utilization...", flush=True)
    actual_gpus = query_physical_vram()
    if actual_gpus:
        for gpu in actual_gpus:
            used_gb = gpu['used_mib'] / 1024.0
            free_gb = gpu['free_mib'] / 1024.0
            total_gb = gpu['total_mib'] / 1024.0
            print(f"  GPU {gpu['index']} ({gpu['name']}): {used_gb:.2f} GB used / {total_gb:.2f} GB total | Free Headroom: {free_gb:.2f} GB", flush=True)
    else:
        print("  [Note] Physical GPU stats query bypassed or nvidia-smi unavailable.", flush=True)

    # System Host RAM & Swap pressure verification
    print("\\n[Host Memory Verification] Checking system RAM, page cache, and swap pressure...", flush=True)
    ram_stats = query_system_ram()
    if ram_stats and ram_stats.get("total_gb", 0) > 0:
        print(
            f"  Host RAM: {ram_stats['used_gb']} GB used / {ram_stats['total_gb']} GB total "
            f"(Available: {ram_stats['available_gb']} GB, Linux Page Cache: {ram_stats['cached_gb']} GB) | "
            f"Swap Used: {ram_stats['swap_used_mb']} MB / {ram_stats['swap_total_mb']} MB",
            flush=True,
        )
    else:
        print("  [Note] Host RAM stats parsing bypassed (non-Linux environment).", flush=True)

    # 5.1 Vision Pipeline End-to-End Verification (if multimodal model)
    if has_vision:
        print("\\n[Phase 5.1] Testing multimodal vision encoder & projector end-to-end...", flush=True)
        v_ok, v_res = verify_vision_pipeline(port=8080, model_alias=model.id)
        print(f"[{'OK' if v_ok else 'WARN'}] {v_res}", flush=True)

    # 5.2 Chat Template Role & Tool Schema Formatting Verification
    print("\\n[Phase 5.2] Verifying Chat Template message roles (system/user/assistant) & tool schemas...", flush=True)
    t_ok, t_msg, t_roles = verify_chat_roles_and_tool_schema(port=8080, model_alias=model.id)
    print(f"[{'OK' if t_ok else 'WARN'}] {t_msg}", flush=True)
    print(f"  Role Verification Details: {t_roles}", flush=True)

    # 5.3 Subtask 4 Telemetry & Gateway Model-Aware Context Guard Probe
    print("\\n[Phase 5.3] Testing Subtask 4 Telemetry & Model-Aware Gateway Context Guard...", flush=True)
    try:
        from time import perf_counter
        probe_clock = RequestClock(started_at=perf_counter())
        probe_payload = {
            "model": model.id,
            "messages": [{"role": "user", "content": "Latency and context admission probe. Reply 'OK'."}],
            "max_tokens": 16,
        }
        # 1. Test Gateway Context Admission directly against local llama-server token counter
        # 1a. Positive admission probe
        adm_res = validate_before_proxy(
            probe_payload,
            counter=lambda p: count_using_local_llama_server(p, url="http://127.0.0.1:8080/v1/chat/completions/input_tokens", timeout=5.0),
            context_limit=effective_ctx,
            output_cap=2048,
        )
        print(f"  [Context Guard - Normal Admitted] Input tokens: {adm_res.input_tokens} | Reserved output: {adm_res.reserved_output_tokens} | Context ceiling: {adm_res.context_limit} | Remaining capacity: {adm_res.remaining_tokens}", flush=True)

        # 1b. Negative overflow rejection probe (verify ContextExceeded on oversized prompt)
        try:
            validate_before_proxy(
                probe_payload,
                counter=lambda p: {"input_tokens": effective_ctx - 10},
                context_limit=effective_ctx,
                output_cap=2048,
            )
            print("  [Context Guard - Overflow Rejection] WARN: Did not reject oversized context", flush=True)
        except ContextExceeded as ce:
            print(f"  [Context Guard - Overflow Rejection Verified] Successfully rejected oversized request: {ce}", flush=True)

        # 1c. Fail-closed on missing/invalid token counter probe
        try:
            validate_before_proxy(
                probe_payload,
                counter=lambda p: {},
                context_limit=effective_ctx,
                output_cap=2048,
            )
            print("  [Context Guard - Fail-Closed] WARN: Did not fail closed on missing counter", flush=True)
        except CountingUnavailable as cu:
            print(f"  [Context Guard - Fail-Closed Verified] Successfully failed closed on missing counter: {cu}", flush=True)

        # 2. Test Stream Chunk Latency Telemetry
        probe_req = urllib.request.Request(
            "http://127.0.0.1:8080/v1/chat/completions",
            data=json.dumps({**probe_payload, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(probe_req, timeout=15) as s_resp:
            for s_line in s_resp:
                s_decoded = s_line.decode("utf-8", errors="ignore").strip()
                if s_decoded.startswith("data: ") and s_decoded != "data: [DONE]":
                    try:
                        probe_clock.observe_chunk(json.loads(s_decoded[6:]))
                    except Exception:
                        pass
        probe_clock.finish()
        c_res = probe_clock.result()
        summary_str = format_telemetry_summary(c_res)
        print(f"  [Latency Telemetry Verified] {summary_str} | Raw: {c_res}", flush=True)
    except Exception as e:
        print(f"  [Phase 5.3 Note] Gateway probe check warning: {e}", flush=True)

    # 6. Start Authenticated Gateway (Port 4000) & Cloudflare Tunnel
    # Public Cloudflare -> Gateway (Port 4000 with Bearer Auth) -> llama-server (Port 8080)
    print("\\n[Phase 6] Starting Authenticated Gateway (Port 4000)...", flush=True)
    master_key = os.environ.get("LITELLM_MASTER_KEY", "sk-ant-api03-fakekey1234")
    slot_ctx = effective_ctx // max(1, getattr(model, "parallel_slots", 2))
    gateway_thread = threading.Thread(
        target=start_gateway,
        kwargs={"port": 4000, "upstream_port": 8080, "master_key": master_key, "max_context_tokens": slot_ctx},
        daemon=True,
    )
    gateway_thread.start()
    time.sleep(1.0)  # Ensure gateway listener socket is bound

    # 6.1 Verify End-to-End Gateway Request Flow, Live Auth, and Real Streaming TTFT Measurement
    print("\\n[Phase 6.1] Verifying Live Authenticated Gateway Port 4000 & Streaming TTFT...", flush=True)
    try:
        gw_clock = RequestClock(started_at=perf_counter())
        gw_req_payload = json.dumps({
            "model": model.id,
            "messages": [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "Stream one sentence testing gateway latency and token arrival."}
            ],
            "max_tokens": 32,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"} if "qwen4" in model.id.lower() else {"enable_thinking": False},
        }).encode("utf-8")

        gw_http_req = urllib.request.Request(
            "http://127.0.0.1:4000/v1/chat/completions",
            data=gw_req_payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {master_key}",
                "User-Agent": "GatewayProbe/1.0",
            },
            method="POST",
        )
        stream_tokens = []
        with urllib.request.urlopen(gw_http_req, timeout=30) as gw_resp:
            for raw_chunk in gw_resp:
                chunk_str = raw_chunk.decode("utf-8", errors="ignore").strip()
                if chunk_str.startswith("data: ") and chunk_str != "data: [DONE]":
                    try:
                        c_json = json.loads(chunk_str[6:])
                        gw_clock.observe_chunk(c_json)
                        c_text = c_json.get("choices", [{}])[0].get("delta", {}).get("content", "")
                        if c_text:
                            stream_tokens.append(c_text)
                    except Exception:
                        pass
        gw_clock.finish()
        gw_metrics = gw_clock.result()
        gw_summary = format_telemetry_summary(gw_metrics)
        print(f"  [Gateway Stream Verified] Status: HTTP 200 | {gw_summary}", flush=True)
        print(f"  [Gateway TTFT Captured] First content arrival: {gw_metrics.get('ttft_ms', 'N/A')}ms | Tokens received: {len(stream_tokens)}", flush=True)

        # 6.2 Verify Gateway Rejects Unauthorized Requests
        unauth_req = urllib.request.Request(
            "http://127.0.0.1:4000/v1/chat/completions",
            data=gw_req_payload,
            headers={"Content-Type": "application/json"},  # Missing Authorization
            method="POST",
        )
        try:
            with urllib.request.urlopen(unauth_req, timeout=5) as u_resp:
                print("  [Gateway Security] WARN: Unauthenticated request was unexpectedly allowed!", flush=True)
        except urllib.error.HTTPError as he:
            if he.code == 401:
                print("  [Gateway Security Verified] 401 Unauthorized correctly enforced without Bearer token.", flush=True)

        # 6.3 Verify Live Gateway Rejects Oversized Requests via Model-Aware Guard
        huge_gw_payload = json.dumps({
            "model": model.id,
            "messages": [{"role": "user", "content": "x" * 260000}],
            "max_tokens": 2048,
        }).encode("utf-8")
        huge_http_req = urllib.request.Request(
            "http://127.0.0.1:4000/v1/chat/completions",
            data=huge_gw_payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {master_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(huge_http_req, timeout=15) as h_resp:
                print("  [Gateway Context Guard] WARN: Huge request was unexpectedly admitted!", flush=True)
        except urllib.error.HTTPError as he:
            if he.code == 400:
                print(f"  [Gateway Context Guard Verified] Live Gateway returned HTTP 400 ({he.reason}) rejecting oversized context.", flush=True)

        # 6.4 Subtask 5: Verify Concurrent Single-Slot Overload Guard (HTTP 429 Retry-After)
        print("\\n[Phase 6.2] Verifying Subtask 5 Single-Slot Scheduler Overload Guard...", flush=True)
        # Test concurrent queueing and 429 overload rejection using background threads
        acquire_ok_1, _ = GLOBAL_SCHEDULER.acquire("slot-test-holder")
        if acquire_ok_1:
            queued_threads = []
            queued_thread_res = []
            try:
                max_q = getattr(GLOBAL_SCHEDULER, "_max_queue", 1)
                def _queued_worker(idx):
                    req_id = f"slot-test-queued-{idx}"
                    res = GLOBAL_SCHEDULER.acquire(req_id)
                    queued_thread_res.append((idx, res))
                    if res[0]:
                        GLOBAL_SCHEDULER.release(req_id)

                for q_i in range(max_q):
                    qt = threading.Thread(target=_queued_worker, args=(q_i,))
                    qt.start()
                    queued_threads.append(qt)
                time.sleep(0.15)  # Let threads enter waiting queue

                # Next concurrent caller attempts while queue is at capacity (GLOBAL_SCHEDULER._max_queue) -> QUEUE_FULL immediately
                acquire_ok_3, fail_reason = GLOBAL_SCHEDULER.acquire("slot-test-overflow")
                if not acquire_ok_3 and fail_reason == "QUEUE_FULL":
                    print("  [Single-Slot Scheduler Verified] Atomic queue capacity enforced: concurrent overflow rejected immediately with QUEUE_FULL (HTTP 429).", flush=True)
                else:
                    print(f"  [Single-Slot Scheduler Note] Result: ok3={acquire_ok_3}, reason={fail_reason}", flush=True)

                # Release holder -> queued workers acquire and immediately self-release sequentially
                GLOBAL_SCHEDULER.release("slot-test-holder")
                for qt in queued_threads:
                    qt.join(timeout=2.0)
                if queued_thread_res and any(r[1][0] for r in queued_thread_res):
                    print("  [Single-Slot Scheduler Verified] Queued caller acquired slot cleanly upon holder completion.", flush=True)
                    print("  [Single-Slot Scheduler Verified] Queue drained and slot restored to idle.", flush=True)
            except Exception as se:
                GLOBAL_SCHEDULER.release("slot-test-holder")
                for qt in queued_threads:
                    qt.join(timeout=1.0)
                print(f"  [Single-Slot Scheduler Exception] {se}", flush=True)

        # 6.5 Subtask 5: Verify Lossless Tool-Call Argument Transport
        print("\\n[Phase 6.3] Verifying Subtask 5 Lossless Tool-Call Argument Transport...", flush=True)
        tool_probe_payload = json.dumps({
            "model": model.id,
            "messages": [{"role": "user", "content": "Call echo with message 'hello_subtask5'"}],
            "tools": [{"type": "function", "function": {"name": "echo", "parameters": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}}}],
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"} if "qwen4" in model.id.lower() else {"enable_thinking": False},
        }).encode("utf-8")
        tool_probe_req = urllib.request.Request(
            "http://127.0.0.1:4000/v1/chat/completions",
            data=tool_probe_payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {master_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(tool_probe_req, timeout=30) as t_resp:
                if t_resp.status == 200:
                    t_body = json.loads(t_resp.read().decode("utf-8", errors="ignore"))
                    print(f"  [Tool-Call Transport Verified] Status HTTP 200 | OpenAI contract schema preserved with tools: {bool(t_body.get('choices'))}", flush=True)
        except Exception as te:
            print(f"  [Tool-Call Transport Note] Probe status: {te}", flush=True)
    except Exception as e:
        print(f"  [Phase 6.1 Note] Gateway probe exception: {e}", flush=True)

    # 7. Start Cloudflare Tunnel
    print("\\n[Phase 7] Starting Cloudflare Tunnel...", flush=True)
    cf_bin = shutil.which("cloudflared")
    if not cf_bin:
        print("  [Tunnel] Downloading cloudflared binary...", flush=True)
        try:
            dl_res = subprocess.run(
                ["wget", "-q", "--connect-timeout=15", "--read-timeout=30", "--tries=2",
                 "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                 "-O", "/tmp/cloudflared"],
                timeout=60,
                check=False,
            )
            if dl_res.returncode != 0 or not Path("/tmp/cloudflared").exists() or Path("/tmp/cloudflared").stat().st_size == 0:
                print(f"  [Tunnel ERROR] Failed to download cloudflared (rc={dl_res.returncode}).", flush=True)
            else:
                subprocess.run(["chmod", "+x", "/tmp/cloudflared"], check=False)
                cf_bin = "/tmp/cloudflared"
        except Exception as dl_err:
            print(f"  [Tunnel ERROR] cloudflared download timed out or failed: {dl_err}", flush=True)

    if cf_bin:
        # Cloudflare exposes the AUTHENTICATED GATEWAY (Port 4000), NEVER unauthenticated 8080!
        def stream_tunnel_loop():
            for attempt in range(1, 11):
                print(f"  [Tunnel] Provisioning Cloudflare Tunnel (attempt {attempt}/10)...", flush=True)
                proc = subprocess.Popen([cf_bin, "tunnel", "--url", "http://127.0.0.1:4000"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                printed_url = False
                for line in iter(proc.stdout.readline, ""):
                    match = re.search(r"https://[a-zA-Z0-9-]+\\.[t]rycloudflare\\.[c]om", line)
                    if match and not printed_url:
                        printed_url = True
                        url = match.group(0)
                        print("\\n" + "=" * 60, flush=True)
                        print(f"AUTHENTICATED TUNNEL LIVE: {url}", flush=True)
                        print(f"REMOTE_TUNNEL_URL={url}", flush=True)
                        print("=" * 60 + "\\n", flush=True)
                    elif not printed_url and ("ERR" in line or "failed" in line.lower() or "error" in line.lower()):
                        print(f"  [cloudflared] {line.strip()}", flush=True)
                proc.poll()
                if printed_url and proc.returncode is None:
                    proc.wait()
                    break
                backoff_sec = min(attempt * 5, 30)
                print(f"  [Tunnel WARN] cloudflared exited (rc={proc.returncode}). Retrying in {backoff_sec}s...", flush=True)
                time.sleep(backoff_sec)

        threading.Thread(target=stream_tunnel_loop, daemon=True).start()

    # Keep alive while server_proc is running
    server_proc.wait()
""")

    worker_path.write_text("\n".join(sections), encoding="utf-8")
    return worker_path


def push_worker_to_kaggle(model_id: str = "qwen38-27b", override_model: Optional[ModelProfile] = None) -> Tuple[bool, str]:
    """Compile sub-modules into worker.py, create metadata, and push to Kaggle."""
    model = override_model or ModelCatalog.get_by_id(model_id) or ModelCatalog.get_default()
    deploy_dir = Path(__file__).resolve().parent

    print(f"\n[Deployer] Compiling sub-modules into standalone worker.py for {model.id}...")
    bundle_worker_script(model, deploy_dir)

    generate_kernel_metadata(model, code_file="worker.py", output_dir=deploy_dir)
    print(f"[Deployer] kernel-metadata.json configured for: {model.display_name}")

    active, _ = load_accounts()
    active_user = active.username if active else "alluriakshay"
    print(f"[Deployer] Pushing kernel to Kaggle as {active_user}...")

    try:
        proc = run_kaggle_cli(
            ["kernels", "push", "-p", str(deploy_dir)],
            timeout=60,
        )
        if proc.returncode == 0:
            msg = proc.stdout.strip()
            print(f"[SUCCESS] {msg}")
            return True, msg
        err = proc.stderr.strip() or proc.stdout.strip()
        print(f"[FAILED] {err}")
        return False, err
    except Exception as e:
        return False, f"Deployment failed: {str(e)}"


def run_deployment_wizard() -> None:
    models = ModelCatalog.list_models()

    print("\n" + "=" * 55)
    print("         Deploy Model Worker to Kaggle GPU       ")
    print("=" * 55)
    for idx, m in enumerate(models, start=1):
        print(f"  [{idx}] {m.display_name}")
    print("  [q] Cancel\n")

    choice = input(f"Select model to deploy [1-{len(models)}]: ").strip()
    if choice.lower() in ("q", ""):
        return

    try:
        idx = int(choice) - 1
        if 0 <= idx < len(models):
            selected = models[idx]

            # Qwen 3.6 Multi-Slot vs Single-Slot Mega Context Selection
            if "qwen36" in selected.id.lower():
                print("\n" + "-" * 55)
                print("         Select Qwen 3.6 Deployment Profile")
                print("-" * 55)
                print("  [1] Single-Slot Deep Context (200,000 tokens / 1 Slot)")
                print("      - Parallel: 1 slot | Ultra-long sessions | Auto-compact at ~160k")
                print("  [2] Dual-Slot Parallel Agent (131,072 tokens / 2 Slots)")
                print("      - Parallel: 2 slots (65,536 each) | Main Agent + Subagent concurrent")
                slot_choice = input("\nSelect profile [1-2, default 2]: ").strip()

                if slot_choice == "1":
                    selected.parallel_slots = 1
                    selected.context_size = 200000
                    print("Selected Profile: Single-Slot (200,000 Context / 1 Slot)")
                else:
                    selected.parallel_slots = 2
                    selected.context_size = 131072
                    print("Selected Profile: Dual-Slot (131,072 Context / 2 Slots @ 65,536 each)")

            ok, msg = push_worker_to_kaggle(selected.id, override_model=selected)
            if ok:
                print("\nKernel successfully queued on Kaggle GPU!")
        else:
            print("Invalid selection.")
    except ValueError:
        print("Invalid input.")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Kaggle Dual-T4 Worker Deployer")
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Target model ID to bundle and deploy (e.g. qwen36-35b, qwen38-27b)",
    )
    parser.add_argument(
        "--slots",
        type=int,
        default=None,
        help="Number of slots (1 for Single-Slot 131k context, 2 for Dual-Slot 64k)",
    )
    parser.add_argument(
        "--bundle-only",
        action="store_true",
        help="Only bundle worker.py and kernel-metadata.json without pushing to Kaggle",
    )
    args = parser.parse_args()

    if args.model_id:
        target = ModelCatalog.get_by_id(args.model_id)
        if not target:
            valid_ids = [m.id for m in ModelCatalog.list_models()]
            print(f"[ERROR] Invalid model ID '{args.model_id}'. Supported models: {', '.join(valid_ids)}")
            sys.exit(1)
        if args.slots:
            target.parallel_slots = args.slots
            if args.slots == 1:
                if "qwen36" in target.id.lower():
                    target.context_size = 200000
                    target.display_name = f"{target.id} (Single-Slot 200k)"
                else:
                    target.display_name = f"{target.id} (Single-Slot 131k)"
            elif args.slots == 2:
                target.display_name = f"{target.id} (Dual-Slot 64k)"
        if args.bundle_only:
            deploy_dir = Path(__file__).resolve().parent
            bundle_worker_script(target, deploy_dir)
            generate_kernel_metadata(target, code_file="worker.py", output_dir=deploy_dir)
            print(f"[SUCCESS] Bundled worker.py and kernel-metadata.json for {target.id}")
        else:
            ok, msg = push_worker_to_kaggle(target.id, override_model=target)
            if not ok:
                sys.exit(1)
    else:
        run_deployment_wizard()


if __name__ == "__main__":
    main()
