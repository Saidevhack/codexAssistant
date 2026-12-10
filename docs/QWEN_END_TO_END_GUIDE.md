# Qwen End-to-End Kaggle Dual-T4 & Codex Desktop Guide

This guide covers how to deploy and run **Qwen 3.6**, **Qwen 3.8** (`llama.cpp` or `ExLlamaV3 + DFlash2`), and **Qwen 4** on Kaggle Dual Tesla T4 GPUs and connect them to **Codex Desktop**.

---

## 1. Model Profiles & Trade-offs

| Model ID | Engine | Context (1-Slot / 2-Slot) | Observed Speed (2× T4) | Vision | Notes |
|---|---|---|---|---|---|
| `qwen36-35b` | `llama.cpp` | `200k` (1-slot) / `2 × 64k` (2-slot) | ~26.5 tok/s decode | Yes | Most stable tool calling + reasoning in Codex Desktop; 100% in VRAM (`21.5 GB`). |
| `qwen38-27b-1slot` | `llama.cpp` | `200k` (1-slot) | ~11–16.5 tok/s decode | Yes | Dense 27B (`16.5 GB`); `qwen38-27b-2slot` gives `2 × 86k`. |
| `Qwen3.8-27B-EXL3-4.00bpw` | `ExLlamaV3 + DFlash2` | `32k` (`Q4` KV) | ~35–55+ tok/s (higher on code) | No | Uses `scripts/kaggle_exllamav3_qwen38.py` (TabbyAPI + DFlash2). |
| `qwen4-35b` | `llama.cpp` (`>= b12969`) | `128k` (1-slot) | ~32.5–41.5 tok/s decode (`draft-mtp`) | No | `33.75 GB` (`UD-Q4_K_XL`): offloads `~11.5 GB` Engram table to Host RAM via `-ot per_layer_token_embd=CPU`. |

---

## 2. Running `llama.cpp` Models (`qwen36-35b`, `qwen38-27b-1slot`, `qwen4-35b`)

### Method A: Push via CLI Deployer
From the repository root:

```powershell
# Qwen 3.6 (recommended default)
.\.venv\Scripts\python.exe -m kaggle.deploy_notebook.deployer --model-id qwen36-35b --slots 1

# Qwen 3.8 (1-slot 200k or 2-slot 86k)
.\.venv\Scripts\python.exe -m kaggle.deploy_notebook.deployer --model-id qwen38-27b-1slot

# Qwen 4 (1-slot 128k)
.\.venv\Scripts\python.exe -m kaggle.deploy_notebook.deployer --model-id qwen4-35b
```

### Method B: Run Inside an Interactive Kaggle Notebook (Avoids Background Queue)
1. Bundle `kaggle/deploy_notebook/worker.py` locally for your target model:
   ```powershell
   .\.venv\Scripts\python.exe -m kaggle.deploy_notebook.deployer --model-id qwen36-35b --bundle-only
   ```
2. Open a Kaggle Notebook with **Settings → Accelerator = GPU T4 x2** and **Settings → Internet = On**.
3. In the right sidebar (**+ Add Input**), attach the required inputs for your model:
   - **Common wheels (all models):** `rohitvijayadapa/ornith-runtime-wheels`
   - **Runtime binary:**
     - For `qwen36` / `qwen38`: `rohitvijayadapa/ornith-runtime-cuda12-sm75`
     - For `qwen4`: `rohitvijayadapa2006/qwen4-runtime-cuda12-sm75`
   - **Model & Vision Projector:**
     - `qwen36-35b`: Dataset `saitejavenkatavinay/qwen36-35b-a3b-q4km` + `saitejavenkatavinay/qwen36-35b-mmproj`
     - `qwen38-27b-1slot`: Model `saitejavenkatavinay/ornith-qwen38-27b` + Dataset `saitejavenkatavinay/qwen36-35b-mmproj`
     - `qwen4-35b`: Model `saitejavenkatavinay/qwen4-35b-a3b-gguf` (`ud-q4-k-xl`)
4. Paste the contents of `kaggle/deploy_notebook/worker.py` into a notebook cell and run it.
5. Wait for Phase 7 to print:
   ```text
   REMOTE_TUNNEL_URL=https://<random>.trycloudflare.com
   ```

---

## 3. Running Qwen 3.8 27B with ExLlamaV3 + DFlash2

1. Open a Kaggle Notebook with **Accelerator = GPU T4 x2** and **Internet = On**.
2. Paste and run `scripts/kaggle_exllamav3_qwen38.py` in a single cell.
   - First run JIT-compiles `exllamav3_ext` CUDA kernels (~10–15 min, cached in `/root/.cache/torch_extensions`).
   - Downloads `r0b0tlab/Qwen3.8-27B-EXL3-4.00bpw` and `r0b0tlab/Qwen3.8-27B-DFlash2-EXL3-4.00bpw` to `/tmp/exl3_qwen38/models`.
   - Starts TabbyAPI on `:8080`, Bearer Auth + sanitizer gateway on `:4000`, and Cloudflare Tunnel.
3. Copy the printed `REMOTE_TUNNEL_URL=https://<random>.trycloudflare.com`.

---

## 4. Connecting Locally to Codex Desktop

1. Update `.env` in the repo root:
   ```env
   REMOTE_TUNNEL_URL=https://<your-tunnel>.trycloudflare.com
   ASSISTANT_MODEL=qwen36-35b
   N_CTX=200000
   MODEL_CONTEXT_TOKENS=200000
   ```
   *(For `qwen4-35b`, use `N_CTX=131072` / `MODEL_CONTEXT_TOKENS=131072`. For `ExLlamaV3`, use `N_CTX=32768` / `MODEL_CONTEXT_TOKENS=32768` and `ASSISTANT_MODEL=Qwen3.8-27B-EXL3-4.00bpw`.)*

2. Start the local desktop proxy:
   ```powershell
   .\.venv\Scripts\python.exe -m codex.universal_proxy desktop
   ```

3. If Codex Desktop doesn't open automatically on Windows, launch it via PowerShell:
   ```powershell
   Start-Process explorer.exe "shell:AppsFolder\OpenAI.Codex_2p2nqsd0c76g0!App"
   ```
4. Open a **new thread** in Codex Desktop whenever you switch models or restart the proxy.

---

## 5. Quick Troubleshooting

- **Restarting a notebook cell without losing your GPU VM:** Use **Run → Restart Session** (keeps your active GPU VM and clears ports `4000`/`8080`). Never click **Stop Session** (`⏻`) unless you want to terminate the VM.
- **Port `4000` or `/tmp/cloudflared: Text file busy`:** Caused by a previous cell run still holding the port/binary—run **Run → Restart Session** and re-run the cell.
- **Qwen4 `reasoning_effort` errors:** `kaggle/deploy_notebook/modules/auth_gateway.py` and `codex/proxy/handler.py` automatically map `medium` → `high` and `none` → `off` for `qwen4-35b`.
- **TabbyAPI `System message must be at the beginning` / `effort high`:** `scripts/kaggle_exllamav3_qwen38.py` (and `scripts/tabby_local_sanitizer.py`) automatically merges all `system`/`developer` messages to index `0`, maps `high` → `xhigh`, and forces `model` to `Qwen3.8-27B-EXL3-4.00bpw`.
