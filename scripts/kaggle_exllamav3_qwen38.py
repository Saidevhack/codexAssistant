"""
Standalone Kaggle Dual-T4 Runner for Qwen 3.8 27B (ExLlamaV3 EXL3 4.0bpw + DFlash2).
Paste/run this in a Kaggle Notebook with Accelerator = GPU T4 x2 and Internet = On.
Exposes an OpenAI-compatible Bearer-authenticated endpoint over Cloudflare Tunnel.
"""
from __future__ import annotations

import base64
import contextlib
import http.client
import http.server
import json
import os
import queue
import select
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

TARGET_REPO = os.getenv("EXL3_TARGET_REPO", "r0b0tlab/Qwen3.8-27B-EXL3-4.00bpw")
DRAFT_REPO = os.getenv("EXL3_DRAFT_REPO", "parth-thakre/Qwen3.8-27B-DFlash2-EXL3-3.0bpw")
MAX_SEQ_LEN = ((int(os.getenv("N_CTX", "150000")) + 255) // 256) * 256
CACHE_SIZE = ((int(os.getenv("EXL3_CACHE_SIZE", str(MAX_SEQ_LEN))) + 255) // 256) * 256
_DEFAULT_CACHE_MODE = "Q4" if MAX_SEQ_LEN > 65536 else "Q8"
CACHE_MODE = os.getenv("EXL3_CACHE_MODE", _DEFAULT_CACHE_MODE)  # FP16, Q8, Q6, or Q4
DRAFT_CACHE_MODE = os.getenv("EXL3_DRAFT_CACHE_MODE", "Q8")
# DFlash2 draft tuning: community Qwen3.8-27B coding recipe = fixed n=7, dynamic off.
# Re-enable dynamic drafting with EXL3_DYNAMIC_DRAFT=1 (draft_confidence then matters).
DRAFT_NUM_TOKENS = int(os.getenv("EXL3_DRAFT_NUM_TOKENS", "7"))
DYNAMIC_DRAFT = os.getenv("EXL3_DYNAMIC_DRAFT", "0").strip().lower() in ("1", "true", "yes")
DRAFT_CONFIDENCE = float(os.getenv("EXL3_DRAFT_CONFIDENCE", "0.7"))
TENSOR_PARALLEL = os.getenv("EXL3_TENSOR_PARALLEL", "1").strip().lower() in ("1", "true", "yes")
TP_BACKEND = os.getenv("EXL3_TP_BACKEND", "nccl").strip().lower()
TARGET_TEMPERATURE = float(os.getenv("EXL3_TEMPERATURE", "0.7"))
TARGET_TOP_P = float(os.getenv("EXL3_TOP_P", "0.95"))
TARGET_TOP_K = int(os.getenv("EXL3_TOP_K", "20"))
DEFAULT_REASONING_EFFORT = os.getenv("EXL3_REASONING_EFFORT", "medium").strip().lower() or "medium"
FORCE_SAMPLING = os.getenv("EXL3_FORCE_SAMPLING", "0").strip().lower() in ("1", "true", "yes")
CHUNK_SIZE = int(os.getenv("EXL3_CHUNK_SIZE", "4096"))
MASTER_KEY = os.getenv("LITELLM_MASTER_KEY") or secrets.token_urlsafe(32)

BASE_DIR = Path("/tmp/exl3_qwen38")
MODELS_DIR = BASE_DIR / "models"
TABBY_DIR = BASE_DIR / "tabbyAPI"
EXL3_SRC_DIR = BASE_DIR / "exllamav3-src"
WHEELS_DIR = Path(os.getenv("EXL3_WHEELS_DIR", "/kaggle/working/wheels"))
WHEEL_DATASET = os.getenv("EXL3_WHEEL_DATASET", "rohitvijayadapa2006/exllamav3-172-sm75-cp313").strip()


def run(cmd: str, cwd: Path | None = None) -> None:
    print(f"+ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=str(cwd) if cwd else None)


def _write_tabby_config(
    target_name: str,
    draft_name: str,
    tensor_parallel: bool,
    tp_backend: str = TP_BACKEND,
    cache_mode: str = CACHE_MODE,
) -> None:
    """Write TabbyAPI config.yml; TP=2 uses tp_backend + n=7, layer-split uses [8.5, 10.5]."""
    if tensor_parallel:
        split_block = (
            f"  tensor_parallel_backend: {tp_backend}\n"
            "  gpu_split_auto: true\n"
            "  autosplit_reserve: [2000, 2000]"
        )
    else:
        # Cap GPU 0 at 8.5 GB so Turing (sm_75) does not saturate GPU 0 (~13.6/15 GiB) and spill/thrash at 131k ctx.
        split_block = (
            "  gpu_split_auto: false\n"
            "  gpu_split: [8.5, 10.5]"
        )
    config_yml = f"""network:
  host: 127.0.0.1
  port: 8080
  disable_auth: true
  allowed_origins: []

logging:
  log_prompt: false
  log_generation_params: false

sampling:
  override_preset: safe_defaults
  temperature:
    override: {TARGET_TEMPERATURE}
    force: false
  top_p:
    override: {TARGET_TOP_P}
    force: false
  top_k:
    override: {TARGET_TOP_K}
    force: false

model:
  model_dir: {MODELS_DIR}
  model_name: {target_name}
  max_seq_len: {MAX_SEQ_LEN}
  cache_size: {CACHE_SIZE}
  cache_mode: {cache_mode}
  chunk_size: {CHUNK_SIZE}
  tensor_parallel: {"true" if tensor_parallel else "false"}
{split_block}

draft_model:
  draft_mode: model
  draft_model_dir: {MODELS_DIR}
  draft_model_name: {draft_name}
  draft_cache_mode: {DRAFT_CACHE_MODE}
  draft_num_tokens: {DRAFT_NUM_TOKENS}
  dynamic_draft: {"true" if DYNAMIC_DRAFT else "false"}
  draft_confidence: {DRAFT_CONFIDENCE}

developer:
  uvloop: true
"""
    (TABBY_DIR / "config.yml").write_text(config_yml, encoding="utf-8")
    print(f"[OK] TabbyAPI config.yml written (tensor_parallel={tensor_parallel}, tp_backend={tp_backend if tensor_parallel else 'n/a'}, max_seq_len={MAX_SEQ_LEN}, cache_size={CACHE_SIZE}, kv={cache_mode}, draft_num_tokens={DRAFT_NUM_TOKENS}, dynamic_draft={DYNAMIC_DRAFT}, draft_confidence={DRAFT_CONFIDENCE}).", flush=True)


def _cleanup_exl3_ipc() -> None:
    """Remove orphaned ExLlamaV3/multiprocessing POSIX shared memory buffers after SIGKILL."""
    subprocess.run(
        "rm -f /dev/shm/_b* /dev/shm/_s* /dev/shm/_g* /dev/shm/_r* /dev/shm/_ll* /dev/shm/_d* /dev/shm/psm_* 2>/dev/null || true",
        shell=True,
    )


def _find_cached_exl3_wheels() -> list[Path]:
    """Locate prebuilt exllamav3 >=1.7.2 wheels in /kaggle/input (attached datasets) or /kaggle/working/wheels."""
    candidates: list[Path] = []
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        try:
            for whl in kaggle_input.rglob("exllamav3*.whl"):
                if "exllamav3-1.6." not in whl.name:
                    candidates.append(whl)
        except OSError:
            pass
    if WHEELS_DIR.exists():
        candidates.extend(WHEELS_DIR.glob("exllamav3-1.7.*.whl"))
        candidates.extend(WHEELS_DIR.glob("exllamav3-1.8.*.whl"))
        candidates.extend(WHEELS_DIR.glob("exllamav3-2.*.whl"))
    return sorted(set(candidates), key=lambda p: p.name, reverse=True)


def _download_wheel_from_dataset(dataset_id: str) -> list[Path]:
    """Fetch prebuilt wheel(s) from the Kaggle Dataset before falling back to source compilation."""
    if not dataset_id or "/" not in dataset_id:
        return []
    print(f"[Phase 1.5] No local/attached wheel found; downloading from Kaggle dataset '{dataset_id}'...", flush=True)
    WHEELS_DIR.mkdir(parents=True, exist_ok=True)
    found: list[Path] = []

    # 1. Try kagglehub (preinstalled on Kaggle; works cleanly for public datasets or configured creds)
    try:
        import kagglehub  # type: ignore

        ds_path = Path(kagglehub.dataset_download(dataset_id))
        for whl in sorted(ds_path.rglob("exllamav3*.whl"), reverse=True):
            if "exllamav3-1.6." not in whl.name:
                dest = WHEELS_DIR / whl.name
                if whl.resolve() != dest.resolve():
                    shutil.copy2(whl, dest)
                found.append(dest)
        if found:
            return found
    except Exception as exc:
        print(f"[WARN] kagglehub dataset fetch skipped ({exc}); trying direct Kaggle API download...", flush=True)

    # 2. Fallback: direct Kaggle dataset zip download (works without auth for public datasets, or with Secrets)
    zip_path = BASE_DIR / "exl3_wheel_ds.zip"
    url = f"https://www.kaggle.com/api/v1/datasets/download/{dataset_id}"
    headers: dict[str, str] = {"User-Agent": "codexAssistant-kaggle-runner/1.0"}
    k_user = _get_secret("KAGGLE_USERNAME")
    k_key = _get_secret("KAGGLE_KEY")
    if k_user and k_key:
        token = base64.b64encode(f"{k_user}:{k_key}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {token}"
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            zip_path.write_bytes(resp.read())
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                name = Path(member).name
                if name.startswith("exllamav3") and name.endswith(".whl") and "exllamav3-1.6." not in name:
                    dest = WHEELS_DIR / name
                    with zf.open(member) as src_f, open(dest, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    found.append(dest)
    except Exception as exc:
        print(f"[WARN] Direct Kaggle dataset download failed ({exc}); will fall back to source build.", flush=True)
    finally:
        with contextlib.suppress(OSError):
            zip_path.unlink()
    return sorted(set(found), key=lambda p: p.name, reverse=True)


def _verify_exl3_installed(quiet: bool = False) -> bool:
    """Return True if installed exllamav3 is >=1.7.2, includes AOT exllamav3_ext, and has all TP deps."""
    code = (
        "import importlib.util; "
        "assert importlib.util.find_spec('exllamav3_ext') is not None, 'exllamav3_ext not found'; "
        "import marisa_trie, llguidance, exllamav3, exllamav3_ext; "
        "from exllamav3.version import __version__ as exl3_ver; "
        "ver = tuple(int(x) for x in exl3_ver.split('.')[:3]); "
        "assert ver >= (1, 7, 2), exl3_ver; "
        "from exllamav3.model.model_tp import Model_TPMixin; "
        "assert hasattr(Model_TPMixin, 'tp_dispatch_lm_head_topk')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if res.returncode != 0 and not quiet:
        err = (res.stderr or res.stdout or "").strip()
        if err:
            print(f"[WARN] exllamav3 verify check failed: {err}", flush=True)
    return res.returncode == 0


def _install_exllamav3_aot() -> None:
    """Install ExLlamaV3 >=1.7.2 (with DFlash2 tp_dispatch_lm_head_topk), using cached/dataset wheel and rebuilding only as fallback."""
    run('pip install -q marisa_trie "llguidance>=1.7.0" rich pydantic ninja "safetensors>=0.3.2" "tokenizers>=0.21.1"')
    for old_whl in WHEELS_DIR.glob("exllamav3-1.6.*.whl") if WHEELS_DIR.exists() else []:
        try:
            old_whl.unlink()
        except OSError:
            pass

    if _verify_exl3_installed(quiet=True):
        print("[OK] ExLlamaV3 >=1.7.2 AOT wheel already installed and verified.", flush=True)
        return

    for cached_whl in _find_cached_exl3_wheels():
        print(f"[Phase 1.5] Found cached wheel {cached_whl}; installing...", flush=True)
        run(f'pip install -q --force-reinstall --no-deps "{cached_whl}"')
        if _verify_exl3_installed():
            print("[OK] Installed verified ExLlamaV3 >=1.7.2 AOT wheel from cache (~5s install).", flush=True)
            return
        print("[WARN] Cached wheel failed >=1.7.2 / exllamav3_ext verification; trying next...", flush=True)

    for ds_whl in _download_wheel_from_dataset(WHEEL_DATASET):
        print(f"[Phase 1.5] Installing wheel downloaded from dataset: {ds_whl}...", flush=True)
        run(f'pip install -q --force-reinstall --no-deps "{ds_whl}"')
        if _verify_exl3_installed():
            print(f"[OK] Installed verified ExLlamaV3 >=1.7.2 wheel from Kaggle dataset '{WHEEL_DATASET}'.", flush=True)
            return
        print("[WARN] Downloaded dataset wheel failed >=1.7.2 / exllamav3_ext verification; falling back to source build...", flush=True)

    print("[Phase 1.5] Fallback: Building ExLlamaV3 >=1.7.2 (master) AOT wheel for T4 (sm_75) from source...", flush=True)
    run("pip install -q wheel ninja setuptools")
    if EXL3_SRC_DIR.exists():
        shutil.rmtree(EXL3_SRC_DIR, ignore_errors=True)
    run(f"git clone --depth 1 https://github.com/turboderp-org/exllamav3.git {EXL3_SRC_DIR}")

    WHEELS_DIR.mkdir(parents=True, exist_ok=True)
    build_env = os.environ.copy()
    build_env.pop("EXLLAMA_NOCOMPILE", None)
    build_env["TORCH_CUDA_ARCH_LIST"] = "7.5"
    build_env["MAX_JOBS"] = str(max(1, min(os.cpu_count() or 4, 8)))
    build_env["PYTHONUNBUFFERED"] = "1"

    cmd = f'pip wheel --no-build-isolation --no-deps . -w "{WHEELS_DIR}"'
    print(f"+ {cmd} (TORCH_CUDA_ARCH_LIST=7.5, MAX_JOBS={build_env['MAX_JOBS']})", flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=str(EXL3_SRC_DIR),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=build_env,
    )
    threading.Thread(target=_stream_logs, args=(proc,), daemon=True).start()
    last_beat = t0
    while proc.poll() is None:
        now = time.monotonic()
        if now - last_beat >= 10:
            print(f"[Phase 1.5] Compiling ExLlamaV3 >=1.7.2 sm_75 wheel... ({int(now - t0)}s elapsed)", flush=True)
            last_beat = now
        time.sleep(1)
    if proc.returncode != 0:
        raise RuntimeError(f"ExLlamaV3 wheel build failed with code {proc.returncode}")

    built_wheels = sorted(WHEELS_DIR.glob("exllamav3*.whl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not built_wheels:
        raise RuntimeError(f"No wheel found in {WHEELS_DIR} after build")
    run(f'pip install -q --force-reinstall --no-deps "{built_wheels[0]}"')
    if not _verify_exl3_installed():
        raise RuntimeError("Installed ExLlamaV3 wheel failed >=1.7.2 / exllamav3_ext verification")
    print(f"[OK] Built & installed {built_wheels[0]} (attach as a Kaggle Dataset later for ~5s boots).", flush=True)


def setup_tabby_and_models() -> tuple[str, str]:
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("[Phase 1] Installing TabbyAPI + ExLlamaV3 >=1.7.2 (DFlash2 TP)...", flush=True)
    run('pip install -q "huggingface_hub>=0.25,<2.0" pyyaml fastapi uvicorn uvloop')

    if not TABBY_DIR.exists():
        run(f"git clone --depth 1 https://github.com/theroyallab/tabbyAPI.git {TABBY_DIR}")
    if (TABBY_DIR / "requirements.txt").exists():
        run("pip install -q -r requirements.txt", cwd=TABBY_DIR)
    elif (TABBY_DIR / "pyproject.toml").exists():
        run("pip install -q .", cwd=TABBY_DIR)

    # Ensure AOT sm_75 ExLlamaV3 >=1.7.2 wheel is installed & cached in /kaggle/working/wheels/
    _install_exllamav3_aot()

    print(f"[Phase 2] Downloading EXL3 target ({TARGET_REPO}) & DFlash2 draft ({DRAFT_REPO}) to /tmp...", flush=True)
    os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    from huggingface_hub import snapshot_download

    target_dir = MODELS_DIR / TARGET_REPO.split("/")[-1]
    draft_dir = MODELS_DIR / DRAFT_REPO.split("/")[-1]
    snapshot_download(repo_id=TARGET_REPO, local_dir=str(target_dir))
    snapshot_download(repo_id=DRAFT_REPO, local_dir=str(draft_dir))

    _write_tabby_config(target_dir.name, draft_dir.name, TENSOR_PARALLEL)
    return target_dir.name, draft_dir.name


_INFER_SEMAPHORE = threading.Semaphore(1)


def _client_disconnected(sock: socket.socket) -> bool:
    """Return True if the HTTP client already closed its socket while queued."""
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        if readable:
            peek = sock.recv(1, socket.MSG_PEEK)
            if not peek:
                return True
    except OSError:
        return True
    return False


class BearerGatewayHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    upstream_port = 8080

    def log_message(self, format, *args):
        return

    def _check_auth(self) -> bool:
        if self.headers.get("Authorization", "") == f"Bearer {MASTER_KEY}":
            return True
        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"error":{"message":"Unauthorized"}}')
        return False

    def _sanitize_for_tabby(self, body: bytes) -> bytes:
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            return body
        if not isinstance(payload, dict):
            return body

        changed = False
        target_name = TARGET_REPO.split("/")[-1]
        if payload.get("model") != target_name:
            payload["model"] = target_name
            changed = True

        # Keep Qwen 3.8 native sampling defaults intact (0.7 / 0.95 / 20) unless EXL3_FORCE_SAMPLING=1
        if FORCE_SAMPLING:
            if payload.get("temperature") != TARGET_TEMPERATURE:
                payload["temperature"] = TARGET_TEMPERATURE
                changed = True
            if payload.get("top_p") != TARGET_TOP_P:
                payload["top_p"] = TARGET_TOP_P
                changed = True
            if payload.get("top_k") != TARGET_TOP_K:
                payload["top_k"] = TARGET_TOP_K
                changed = True
        else:
            if "temperature" not in payload or payload["temperature"] is None:
                payload["temperature"] = TARGET_TEMPERATURE
                changed = True
            if "top_p" not in payload or payload["top_p"] is None:
                payload["top_p"] = TARGET_TOP_P
                changed = True
            if "top_k" not in payload or payload["top_k"] is None:
                payload["top_k"] = TARGET_TOP_K
                changed = True

        # Qwen 3.8 TabbyAPI template supports: xhigh, medium, low (defaults to xhigh if omitted -> cap to medium)
        re_map = {"high": "xhigh", "off": "low", "none": "low", "minimal": "low"}
        re_val = payload.get("reasoning_effort")
        if not isinstance(re_val, str) or not re_val.strip():
            payload["reasoning_effort"] = DEFAULT_REASONING_EFFORT
            changed = True
        elif re_val.lower() in re_map:
            payload["reasoning_effort"] = re_map[re_val.lower()]
            changed = True

        # TabbyAPI forwards chat_template_kwargs (not top-level reasoning_effort) to Qwen 3.8's Jinja template
        ctk = payload.get("chat_template_kwargs")
        if not isinstance(ctk, dict):
            ctk = {}
        if ctk.get("reasoning_effort") != payload["reasoning_effort"]:
            ctk["reasoning_effort"] = payload["reasoning_effort"]
            payload["chat_template_kwargs"] = ctk
            changed = True

        # Sort tools deterministically by name so Token-0 system prompt prefix stays cache-stable across turns
        tools = payload.get("tools")
        if isinstance(tools, list) and len(tools) > 1:
            sorted_tools = sorted(
                tools,
                key=lambda t: (
                    t.get("function", {}).get("name", "")
                    if isinstance(t, dict) and isinstance(t.get("function"), dict)
                    else (t.get("name", "") if isinstance(t, dict) else "")
                ),
            )
            if sorted_tools != tools:
                payload["tools"] = sorted_tools
                changed = True

        # Only merge contiguous leading system/developer messages; keep any later ones in place as "user"
        # so mid-thread developer injections never mutate messages[0] and bust the KV cache from Token 0.
        msgs = payload.get("messages")
        if isinstance(msgs, list) and msgs:
            lead_sys = []
            idx = 0
            while idx < len(msgs) and isinstance(msgs[idx], dict) and msgs[idx].get("role") in ("system", "developer"):
                c = msgs[idx].get("content", "")
                if isinstance(c, list):
                    c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
                if c:
                    lead_sys.append(str(c))
                idx += 1

            tail_changed = False
            new_tail = []
            for m in msgs[idx:]:
                if isinstance(m, dict) and m.get("role") in ("system", "developer"):
                    c = m.get("content", "")
                    if isinstance(c, list):
                        c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
                    new_m = dict(m)
                    new_m["role"] = "user"
                    new_m["content"] = str(c) if c is not None else ""
                    new_tail.append(new_m)
                    tail_changed = True
                else:
                    new_tail.append(m)

            first_already_plain_sys = (
                idx == 1
                and isinstance(msgs[0], dict)
                and msgs[0].get("role") == "system"
                and isinstance(msgs[0].get("content"), str)
            )
            if (idx > 0 and not first_already_plain_sys) or tail_changed:
                new_msgs = ([{"role": "system", "content": "\n\n".join(lead_sys)}] if lead_sys else []) + new_tail
                if new_msgs != msgs:
                    payload["messages"] = new_msgs
                    changed = True

        return json.dumps(payload).encode("utf-8") if changed else body

    def _acquire_infer_gate(self) -> bool:
        """Wait for the inference semaphore, aborting quickly if the client disconnects."""
        while not _INFER_SEMAPHORE.acquire(timeout=0.25):
            if _client_disconnected(self.connection):
                return False
        return True

    def _forward(self, method: str) -> None:
        if not self._check_auth():
            return
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length > 0 else None
        req_path = self.path.split("?")[0].rstrip("/")
        if body and method == "POST" and req_path.endswith("/chat/completions"):
            body = self._sanitize_for_tabby(body)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "authorization", "content-length")}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        is_infer = method == "POST" and req_path.endswith(("/chat/completions", "/completions"))
        req_wants_stream = False
        if is_infer and body:
            try:
                req_wants_stream = bool(json.loads(body.decode("utf-8")).get("stream"))
            except Exception:
                req_wants_stream = False
        acquired = False
        early_sse_sent = False
        conn: http.client.HTTPConnection | None = None
        try:
            # Serialize inference requests so concurrent subagent calls don't evict the prefix KV cache
            # or degrade single-stream decode from ~50 T/s down to ~5 T/s on 2x T4.
            if is_infer:
                if not self._acquire_infer_gate():
                    print(f"[Gateway] Skipped canceled queued request: {method} {self.path}", flush=True)
                    return
                acquired = True
                if _client_disconnected(self.connection):
                    print(f"[Gateway] Skipped canceled queued request: {method} {self.path}", flush=True)
                    return

            conn = http.client.HTTPConnection("127.0.0.1", self.upstream_port, timeout=600)
            conn.request(method, self.path, body=body, headers=headers)

            # Wait for upstream response headers while polling client liveness every 0.25s.
            # When stream=True, send SSE headers + periodic keepalives immediately to beat Cloudflare's 100s origin timeout.
            if is_infer and conn.sock is not None:
                last_keepalive = time.monotonic()
                if req_wants_stream:
                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        ka = b": keepalive\n\n"
                        self.wfile.write(f"{len(ka):X}\r\n".encode("ascii") + ka + b"\r\n")
                        self.wfile.flush()
                        early_sse_sent = True
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        print(f"[Gateway] Client disconnected before prefill: {method} {self.path}", flush=True)
                        return
                prefill_deadline = time.monotonic() + 600.0
                while time.monotonic() < prefill_deadline:
                    if _client_disconnected(self.connection):
                        print(f"[Gateway] Client disconnected during prefill: {method} {self.path}", flush=True)
                        return
                    if early_sse_sent and time.monotonic() - last_keepalive >= 15.0:
                        try:
                            ka = b": keepalive\n\n"
                            self.wfile.write(f"{len(ka):X}\r\n".encode("ascii") + ka + b"\r\n")
                            self.wfile.flush()
                            last_keepalive = time.monotonic()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            print(f"[Gateway] Client disconnected during prefill: {method} {self.path}", flush=True)
                            return
                    readable, _, _ = select.select([conn.sock], [], [], 0.25)
                    if readable:
                        break

            resp = conn.getresponse()

            if is_infer and _client_disconnected(self.connection):
                print(f"[Gateway] Client disconnected during prefill: {method} {self.path}", flush=True)
                return

            if early_sse_sent and resp.status >= 400:
                err_text = resp.read().decode("utf-8", errors="replace")
                err_evt = f"data: {json.dumps({'error': {'message': err_text, 'code': resp.status}})}\n\ndata: [DONE]\n\n".encode("utf-8")
                with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                    self.wfile.write(f"{len(err_evt):X}\r\n".encode("ascii") + err_evt + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                return

            is_sse = early_sse_sent or ("text/event-stream" in resp.getheader("Content-Type", ""))
            if not early_sse_sent:
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "content-length", "connection", "keep-alive", "proxy-connection", "server", "date"):
                        self.send_header(k, v)
                self.send_header("Connection", "close")
                if is_sse:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.flush()
            if is_sse:
                q: queue.Queue[bytes | None] = queue.Queue(maxsize=256)
                pump_stop = threading.Event()

                def _pump() -> None:
                    try:
                        while not pump_stop.is_set():
                            chunk_line = resp.readline()
                            if not chunk_line:
                                break
                            while not pump_stop.is_set():
                                try:
                                    q.put(chunk_line, timeout=0.5)
                                    break
                                except queue.Full:
                                    continue
                    except Exception:
                        pass
                    finally:
                        with contextlib.suppress(queue.Full):
                            q.put(None, timeout=0.5)

                threading.Thread(target=_pump, daemon=True).start()
                last_write = time.monotonic()
                try:
                    while True:
                        try:
                            line = q.get(timeout=1.0)
                        except queue.Empty:
                            if _client_disconnected(self.connection):
                                break
                            if time.monotonic() - last_write < 10.0:
                                continue
                            line = b": keepalive\n\n"
                        if line is None:
                            try:
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                pass
                            break
                        try:
                            self.wfile.write(f"{len(line):X}\r\n".encode("ascii") + line + b"\r\n")
                            self.wfile.flush()
                            last_write = time.monotonic()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            break
                finally:
                    pump_stop.set()
            else:
                data = resp.read()
                if method == "GET" and req_path == "/v1/models":
                    try:
                        models_obj = json.loads(data.decode("utf-8"))
                        target_name = TARGET_REPO.split("/")[-1]
                        if isinstance(models_obj.get("data"), list):
                            filtered = [m for m in models_obj["data"] if m.get("id") == target_name]
                            if filtered:
                                models_obj["data"] = filtered
                                data = json.dumps(models_obj).encode("utf-8")
                    except Exception:
                        pass
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
        except Exception as e:
            if _client_disconnected(self.connection):
                print(f"[Gateway] Client disconnected: {method} {self.path}", flush=True)
                return
            print(f"[Gateway ERR] {method} {self.path}: {e}", flush=True)
            err = json.dumps({"error": {"message": str(e)}}).encode("utf-8")
            try:
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err)
            except Exception:
                pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            if acquired:
                _INFER_SEMAPHORE.release()

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")


_ACTIVE_GW: http.server.ThreadingHTTPServer | None = None
_TUNNEL_STOP_EVENT: threading.Event | None = None
TUNNEL_GEN_FILE = BASE_DIR / "tunnel_gen.txt"
TABBY_PID_FILE = BASE_DIR / "tabby.pid"


def _kernel_state() -> dict:
    """Persist active tunnel/gateway handles on sys across Kaggle cell re-runs."""
    state = getattr(sys, "_EXL3_KERNEL_STATE", None)
    if not isinstance(state, dict):
        state = {"stop_events": [], "gateways": [], "gen": 0}
        setattr(sys, "_EXL3_KERNEL_STATE", state)
    return state


def _stop_previous_runs() -> int:
    """Shut down any lingering gateways, tunnel threads, and TabbyAPI processes from prior cell runs."""
    global _ACTIVE_GW, _TUNNEL_STOP_EVENT
    state = _kernel_state()
    state["gen"] = int(state.get("gen", 0)) + 1
    my_gen = state["gen"]
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        TUNNEL_GEN_FILE.write_text(str(my_gen), encoding="utf-8")
    except OSError:
        pass

    for ev in list(state.get("stop_events", [])):
        try:
            ev.set()
        except Exception:
            pass
    state["stop_events"].clear()

    if _TUNNEL_STOP_EVENT is not None:
        _TUNNEL_STOP_EVENT.set()
    _TUNNEL_STOP_EVENT = threading.Event()
    state["stop_events"].append(_TUNNEL_STOP_EVENT)

    for gw in list(state.get("gateways", [])):
        try:
            gw.shutdown()
            gw.server_close()
        except Exception:
            pass
    state["gateways"].clear()

    if _ACTIVE_GW is not None:
        try:
            _ACTIVE_GW.shutdown()
            _ACTIVE_GW.server_close()
        except Exception:
            pass
        _ACTIVE_GW = None

    # Retroactively stop any pre-fix tunnel/gateway threads still alive in the same Jupyter kernel.
    for th in list(threading.enumerate()):
        target = getattr(th, "_target", None)
        t_name = getattr(target, "__name__", "")
        if t_name in ("start_cloudflared", "_run_ngrok_tunnel"):
            for arg in list(getattr(th, "_args", ()) or ()) + list((getattr(th, "_kwargs", {}) or {}).values()):
                if isinstance(arg, threading.Event) and arg is not _TUNNEL_STOP_EVENT:
                    try:
                        arg.set()
                    except Exception:
                        pass
        owner = getattr(target, "__self__", None)
        if t_name == "serve_forever" and isinstance(owner, http.server.HTTPServer):
            try:
                owner.shutdown()
                owner.server_close()
            except Exception:
                pass

    if TABBY_PID_FILE.exists():
        try:
            old_pgid = int(TABBY_PID_FILE.read_text(encoding="utf-8").strip())
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(old_pgid, signal.SIGKILL)
        except Exception:
            pass
        try:
            TABBY_PID_FILE.unlink()
        except OSError:
            pass

    subprocess.run(
        "pkill -9 -f 'tabbyAPI/main.py' || true; "
        "pkill -9 -f cloudflared || true; pkill -9 -f 'localhost.run' || true",
        shell=True,
    )
    _cleanup_exl3_ipc()
    return my_gen


def _tunnel_should_stop(stop_event: threading.Event | None, expected_gen: int | None) -> bool:
    if stop_event is not None and stop_event.is_set():
        return True
    if expected_gen is not None:
        try:
            if TUNNEL_GEN_FILE.exists():
                cur = int(TUNNEL_GEN_FILE.read_text(encoding="utf-8").strip())
                if cur != expected_gen:
                    return True
        except Exception:
            pass
    return False


class _ReusableHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


def _get_secret(name: str) -> str:
    """Read secret from environment first, then Kaggle Add-ons -> Secrets if available."""
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        val = (UserSecretsClient().get_secret(name) or "").strip()
        if val:
            return val
    except Exception:
        pass
    return ""


def _run_ngrok_tunnel(
    gw_port: int,
    token: str,
    stop_event: threading.Event | None = None,
    expected_gen: int | None = None,
) -> None:
    print("[Phase 4] Starting persistent ngrok tunnel...", flush=True)
    run("pip install -q pyngrok")
    from pyngrok import ngrok  # type: ignore

    ngrok.set_auth_token(token)
    tunnel = ngrok.connect(gw_port, "http")
    url = tunnel.public_url.replace("http://", "https://", 1)
    print("\n" + "=" * 60, flush=True)
    print(f"AUTHENTICATED TUNNEL LIVE: {url}", flush=True)
    print(f"REMOTE_TUNNEL_URL={url}", flush=True)
    print("=" * 60 + "\n", flush=True)
    while not _tunnel_should_stop(stop_event, expected_gen):
        if stop_event is not None:
            stop_event.wait(10)
        else:
            time.sleep(10)
    try:
        ngrok.disconnect(tunnel.public_url)
    except Exception:
        pass


def _wait_for_local_gateway(gw_port: int, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", gw_port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.25)


def start_cloudflared(
    gw_port: int = 4000,
    stop_event: threading.Event | None = None,
    expected_gen: int | None = None,
) -> None:
    try:
        _wait_for_local_gateway(gw_port)
        if _tunnel_should_stop(stop_event, expected_gen):
            return
        cf_token = _get_secret("CLOUDFLARE_TUNNEL_TOKEN")
        ngrok_token = _get_secret("NGROK_AUTHTOKEN")
        if ngrok_token and not cf_token:
            _run_ngrok_tunnel(gw_port, ngrok_token, stop_event=stop_event, expected_gen=expected_gen)
            return

        cf = Path("/tmp/cloudflared")
        if not cf.exists():
            run("curl -fsSL --retry 3 --max-time 90 -o /tmp/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64")
            cf.chmod(0o755)

        if cf_token:
            cf_url = _get_secret("CLOUDFLARE_TUNNEL_URL")
            print(f"[Phase 4] Starting persistent named Cloudflare Tunnel -> :{gw_port}...", flush=True)
            if cf_url:
                print("\n" + "=" * 60, flush=True)
                print(f"AUTHENTICATED TUNNEL LIVE: {cf_url}", flush=True)
                print(f"REMOTE_TUNNEL_URL={cf_url}", flush=True)
                print("=" * 60 + "\n", flush=True)
            else:
                print("[INFO] Named Cloudflare Tunnel active; use the public hostname configured in Cloudflare Zero Trust -> Networks -> Tunnels.", flush=True)
            proc = subprocess.Popen(
                [str(cf), "tunnel", "--no-autoupdate", "run", "--token", cf_token],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            if proc.stdout:
                for line in proc.stdout:
                    if _tunnel_should_stop(stop_event, expected_gen):
                        proc.kill()
                        return
                    print(f"[cloudflared] {line}", end="", flush=True)
            rc = proc.wait()
            print(f"[cloudflared] named tunnel exited with code {rc}", flush=True)
            return

        print("[INFO] No CLOUDFLARE_TUNNEL_TOKEN or NGROK_AUTHTOKEN found; using trycloudflare quick tunnel (no localhost.run fallback).", flush=True)
        attempt = 0
        while not _tunnel_should_stop(stop_event, expected_gen):
            attempt += 1
            print(f"[Phase 4] Starting cloudflared tunnel (attempt {attempt}) -> :{gw_port}...", flush=True)
            proc = subprocess.Popen(
                [str(cf), "tunnel", "--url", f"http://127.0.0.1:{gw_port}"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            def _kill_on_stop(p: subprocess.Popen = proc) -> None:
                while p.poll() is None:
                    if _tunnel_should_stop(stop_event, expected_gen):
                        try:
                            p.kill()
                        except Exception:
                            pass
                        return
                    if stop_event is not None:
                        stop_event.wait(1.0)
                    else:
                        time.sleep(1.0)

            threading.Thread(target=_kill_on_stop, daemon=True).start()
            if proc.stdout:
                for line in proc.stdout:
                    if _tunnel_should_stop(stop_event, expected_gen):
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        return
                    print(f"[cloudflared] {line}", end="", flush=True)
                    if "trycloudflare.com" in line:
                        for tok in line.split():
                            if "trycloudflare.com" in tok and tok.startswith("https://"):
                                attempt = 0
                                print("\n" + "=" * 60, flush=True)
                                print(f"AUTHENTICATED TUNNEL LIVE: {tok}", flush=True)
                                print(f"REMOTE_TUNNEL_URL={tok}", flush=True)
                                print("=" * 60 + "\n", flush=True)
                                break
            rc = proc.wait()
            print(f"[cloudflared] exited with code {rc}", flush=True)
            if _tunnel_should_stop(stop_event, expected_gen):
                return
            delay = min(15 * attempt, 120)
            if attempt >= 6:
                print(f"[WARN] trycloudflare rate-limited/unavailable after {attempt} tries; consider setting CLOUDFLARE_TUNNEL_TOKEN or NGROK_AUTHTOKEN in Kaggle Secrets.", flush=True)
            print(f"[Phase 4] Retrying cloudflared in {delay}s...", flush=True)
            deadline = time.monotonic() + delay
            while time.monotonic() < deadline:
                if _tunnel_should_stop(stop_event, expected_gen):
                    return
                if stop_event is not None:
                    stop_event.wait(1.0)
                else:
                    time.sleep(1.0)
    except Exception as exc:
        print(f"[tunnel ERROR] {exc}", flush=True)


def _stream_logs(proc: subprocess.Popen) -> None:
    if not proc.stdout:
        return
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\r\n")
        if line:
            print(f"[TabbyAPI] {line}", flush=True)


def _gpu_vram_summary() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        parts = []
        for line in out.strip().splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) == 3:
                parts.append(f"GPU{cols[0]}:{cols[1]}/{cols[2]}MiB")
        return ", ".join(parts) if parts else "GPU:unknown"
    except Exception:
        return "GPU:unavailable"


def _launch_and_probe_tabby(env: dict[str, str], tensor_parallel: bool) -> tuple[subprocess.Popen, int]:
    """Start TabbyAPI, wait until /v1/models responds, and verify 32-token inference."""
    print(f"[Phase 3] Starting TabbyAPI (ExLlamaV3 + DFlash2, tensor_parallel={tensor_parallel})...", flush=True)
    server_proc = subprocess.Popen(
        [sys.executable, "-u", str(TABBY_DIR / "main.py")],
        cwd=str(TABBY_DIR),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
        env=env,
    )
    try:
        TABBY_PID_FILE.write_text(str(os.getpgid(server_proc.pid)), encoding="utf-8")
    except OSError:
        pass
    threading.Thread(target=_stream_logs, args=(server_proc,), daemon=True).start()

    try:
        detected_port = None
        start_ts = time.monotonic()
        last_beat = start_ts
        deadline = start_ts + 900
        while time.monotonic() < deadline:
            if server_proc.poll() is not None:
                raise RuntimeError(f"TabbyAPI exited with code {server_proc.poll()}")
            for port in (8080, 5000):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                        if r.status == 200:
                            detected_port = port
                            break
                except Exception:
                    pass
            if detected_port:
                print(f"[READY] TabbyAPI is serving Qwen3.8-27B EXL3 + DFlash2 on port {detected_port}! ({_gpu_vram_summary()})", flush=True)
                break
            now = time.monotonic()
            if now - last_beat >= 10:
                elapsed = int(now - start_ts)
                print(f"[Phase 3] Waiting for TabbyAPI... ({elapsed}s) | {_gpu_vram_summary()}", flush=True)
                last_beat = now
            time.sleep(2)
        else:
            raise TimeoutError("Timed out waiting 900s for TabbyAPI")

        cold_timeout = 180
        print(f"[Phase 3.5] Running 32-token warmup + warm streaming speed test (tensor_parallel={tensor_parallel}, tp_backend={TP_BACKEND if tensor_parallel else 'layer-split'})...", flush=True)
        for label, req_timeout, prompt_txt, use_stream in (
            ("Cold warmup", cold_timeout, "Reply with OK and count 1 to 10.", False),
            ("Warm speed", 60, "Write a short Python function fibonacci(n) and return 10.", True),
        ):
            payload = {
                "model": TARGET_REPO.split("/")[-1],
                "messages": [{"role": "user", "content": prompt_txt}],
                "max_tokens": 32,
                "temperature": TARGET_TEMPERATURE,
            }
            if use_stream:
                payload["stream"] = True
                payload["stream_options"] = {"include_usage": True}
            probe_req = urllib.request.Request(
                f"http://127.0.0.1:{detected_port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.monotonic()
            first_tok_ts = None
            comp_toks = 0
            chunks = 0
            with urllib.request.urlopen(probe_req, timeout=req_timeout) as resp:
                if not use_stream:
                    probe_data = json.loads(resp.read().decode("utf-8"))
                    usage = probe_data.get("usage") or {}
                    comp_toks = usage.get("completion_tokens", 0)
                else:
                    for raw_line in resp:
                        s = raw_line.decode("utf-8", errors="ignore").strip()
                        if not s.startswith("data:"):
                            continue
                        data_part = s[5:].strip()
                        if data_part == "[DONE]":
                            break
                        try:
                            obj = json.loads(data_part)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj.get("usage"), dict) and obj["usage"].get("completion_tokens"):
                            comp_toks = int(obj["usage"]["completion_tokens"])
                        choices = obj.get("choices") or []
                        if choices and (choices[0].get("delta") or {}):
                            chunks += 1
                            if first_tok_ts is None:
                                first_tok_ts = time.monotonic()
            end_ts = time.monotonic()
            dt = max(end_ts - t0, 1e-3)
            if not comp_toks:
                comp_toks = chunks
            if use_stream and first_tok_ts is not None and comp_toks > 1:
                ttft = max(first_tok_ts - t0, 1e-3)
                overall_tps = comp_toks / dt
                gen_dt = max(end_ts - first_tok_ts, 1e-3)
                gen_tps = (comp_toks - 1) / gen_dt
                print(f"[Phase 3.5] {label} PASSED in {dt:.2f}s (TTFT={ttft:.2f}s) | completion_tokens={comp_toks} | overall~{overall_tps:.1f} tok/s (post-TTFT~{gen_tps:.1f} tok/s)", flush=True)
            else:
                tps = (comp_toks / dt) if comp_toks else 0.0
                print(f"[Phase 3.5] {label} PASSED in {dt:.2f}s | completion_tokens={comp_toks} | ~{tps:.1f} tok/s", flush=True)
        return server_proc, detected_port
    except Exception:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(os.getpgid(server_proc.pid), signal.SIGKILL)
        subprocess.run("pkill -9 -f 'tabbyAPI/main.py' || true", shell=True)
        _cleanup_exl3_ipc()
        raise


def main() -> None:
    my_gen = _stop_previous_runs()
    time.sleep(2)
    target_name, draft_name = setup_tabby_and_models()

    print("[Phase 2.5] Verifying ExLlamaV3 >=1.7.2 + sm_75 CUDA extension...", flush=True)
    run("find /root/.cache/torch_extensions ~/.cache/torch_extensions -name lock -delete 2>/dev/null || true")
    jit_env = os.environ.copy()
    jit_env["TORCH_CUDA_ARCH_LIST"] = "7.5"
    jit_env["MAX_JOBS"] = str(max(1, min(os.cpu_count() or 4, 8)))
    jit_env["PYTHONUNBUFFERED"] = "1"
    jit_start = time.monotonic()
    jit_proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-c",
            (
                "import exllamav3, exllamav3_ext; "
                "from exllamav3.version import __version__ as exl3_ver; "
                "from exllamav3.model.model_tp import Model_TPMixin; "
                "assert hasattr(Model_TPMixin, 'tp_dispatch_lm_head_topk'); "
                "print(f'[OK] exllamav3 {exl3_ver} CUDA extension ready', flush=True)"
            ),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=jit_env,
    )
    threading.Thread(target=_stream_logs, args=(jit_proc,), daemon=True).start()
    last_jit_beat = jit_start
    while jit_proc.poll() is None:
        now = time.monotonic()
        if now - last_jit_beat >= 10:
            elapsed = int(now - jit_start)
            print(f"[Phase 2.5] Compiling ExLlamaV3 CUDA kernels... ({elapsed}s elapsed)", flush=True)
            last_jit_beat = now
        time.sleep(1)
    if jit_proc.returncode != 0:
        raise RuntimeError(f"exllamav3 pre-compile failed with code {jit_proc.returncode}")

    run("df -h /dev/shm || true")
    run("nvidia-smi --query-gpu=index,name,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader || true")
    env = jit_env.copy()
    env["OMP_NUM_THREADS"] = os.getenv("OMP_NUM_THREADS", "1")
    env["MKL_NUM_THREADS"] = os.getenv("MKL_NUM_THREADS", "1")
    env["EXL3_HC_FOLD"] = os.getenv("EXL3_HC_FOLD", "1")
    env["EXL3_GRAPHS"] = os.getenv("EXL3_GRAPHS", "1")
    env["EXL3_BC_GDN"] = os.getenv("EXL3_BC_GDN", "1")
    env["EXL3_INT8_PREFILL"] = os.getenv("EXL3_INT8_PREFILL", "1")
    env["EXL3_TP_SPIN_RECV"] = os.getenv("EXL3_TP_SPIN_RECV", "4")
    env["NCCL_P2P_DISABLE"] = "1"
    env["NCCL_IB_DISABLE"] = "1"
    env["NCCL_SHM_DISABLE"] = "0"
    env["NCCL_MIN_NCHANNELS"] = os.getenv("NCCL_MIN_NCHANNELS", "2")
    env["NCCL_ALGO"] = os.getenv("NCCL_ALGO", "Ring")
    env["NCCL_PROTO"] = os.getenv("NCCL_PROTO", "LL")
    env["TORCH_NCCL_AVOID_RECORD_STREAMS"] = os.getenv("TORCH_NCCL_AVOID_RECORD_STREAMS", "1")

    server_proc = None
    try:
        try:
            server_proc, detected_port = _launch_and_probe_tabby(env, TENSOR_PARALLEL)
        except Exception as tp_exc:
            if not TENSOR_PARALLEL:
                raise
            print(f"[WARN] TP=2 ({TP_BACKEND}, kv={CACHE_MODE}) failed ({tp_exc}); retrying TP=2 with kv=Q4...", flush=True)
            try:
                _write_tabby_config(target_name, draft_name, True, cache_mode="Q4")
                time.sleep(2)
                server_proc, detected_port = _launch_and_probe_tabby(env, True)
            except Exception as tp_exc2:
                print(f"[WARN] TP=2 ({TP_BACKEND}, kv=Q4) failed ({tp_exc2}); falling back to balanced layer-split (tensor_parallel=False, gpu_split=[8.5, 10.5], kv=Q4)...", flush=True)
                _write_tabby_config(target_name, draft_name, False, cache_mode="Q4")
                time.sleep(2)
                server_proc, detected_port = _launch_and_probe_tabby(env, False)

        global _ACTIVE_GW
        if _ACTIVE_GW is not None:
            try:
                _ACTIVE_GW.shutdown()
                _ACTIVE_GW.server_close()
            except Exception:
                pass
            _ACTIVE_GW = None

        BearerGatewayHandler.upstream_port = detected_port
        gw = None
        gw_port = 4000
        for candidate_port in range(4000, 4011):
            try:
                gw = _ReusableHTTPServer(("0.0.0.0", candidate_port), BearerGatewayHandler)
                gw_port = candidate_port
                break
            except OSError:
                continue
        if gw is None:
            raise RuntimeError("Could not bind Auth Gateway on ports 4000-4010")
        _ACTIVE_GW = gw
        _kernel_state()["gateways"].append(gw)
        threading.Thread(target=gw.serve_forever, daemon=True).start()
        print(f"[Phase 4] Auth Gateway listening on :{gw_port} -> :{detected_port}", flush=True)
        print(f"API KEY: {MASTER_KEY}", flush=True)

        threading.Thread(target=start_cloudflared, args=(gw_port, _TUNNEL_STOP_EVENT, my_gen), daemon=True).start()
        while server_proc.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[STOP] Interrupt received, shutting down TabbyAPI & tunnel...", flush=True)
    finally:
        if _TUNNEL_STOP_EVENT is not None:
            _TUNNEL_STOP_EVENT.set()
        if _ACTIVE_GW is not None:
            try:
                _ACTIVE_GW.shutdown()
                _ACTIVE_GW.server_close()
            except Exception:
                pass
            _ACTIVE_GW = None
        if server_proc is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(os.getpgid(server_proc.pid), signal.SIGKILL)
        subprocess.run("pkill -9 -f 'tabbyAPI/main.py' || true; pkill -9 -f cloudflared || true", shell=True)


if __name__ == "__main__":
    main()
