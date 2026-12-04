# Codex CLI Native `apply_patch` & TUI Integration Architecture

This document explains the root cause and complete architectural resolution for the `unsupported custom tool call: apply_patch` error when bridging the official OpenAI Codex CLI (`codex.exe` v0.170.0) with custom open-source models (e.g. Qwen 3.6 35B on Kaggle Dual-T4 GPUs) via `codexAssistant`.

---

## 1. The Problem

### Symptoms
When the upstream model attempted to edit or create files via `apply_patch`:
1. Codex CLI returned the error:
   ```text
   unsupported custom tool call: apply_patch
   ```
2. The model received this error in context and mistakenly assumed it had malformed the arguments:
   ```text
   > 💭 Thinking:
   > The previous attempt failed because I didn't format the arguments correctly for the apply_patch tool...
   ```
3. The model abandoned `apply_patch` and fell back to executing PowerShell scripts (`Set-Content`, `Out-File`, `(Get-Content) -replace ...`) via `exec_command`.
4. Codex CLI never rendered its native red/green TUI diff hunks in the terminal.

---

## 2. Root Cause Analysis (Codex CLI Binary Internals)

Tracing through the OpenAI Codex CLI Rust binary (`codex-rs` v0.170.0):

### 2.1 The Tool Registration Gate
In `codex-rs/core/src/tools/spec_plan.rs`:
```rust
if model_info.apply_patch_tool_type.is_some() {
    registry.register(ApplyPatchHandler::new(...));
}
```
Codex CLI **only** registers `ApplyPatchHandler` if the active model's metadata explicitly has `apply_patch_tool_type` set (to `"freeform"`).

### 2.2 Compiled-in Model Catalog
In `codex-rs/models-manager/src/model_info.rs`:
- Codex CLI embeds a hardcoded `models.json` into the binary via `include_str!`.
- This catalog contains only official OpenAI models (`gpt-5.5`, `gpt-6.1-sol`, `gpt-6.2-sol`, `gpt-5.6-sol`, `gpt-6-astra`, `gpt-6-sol`, etc.).
- When an unknown model slug (such as `qwen36-35b` or custom slugs) is passed to Codex CLI via `-m` or config:
  ```rust
  model_info_from_slug("qwen36-35b") -> apply_patch_tool_type: None
  ```
- Because `apply_patch_tool_type` is `None`, Codex CLI **silently skips registering `ApplyPatchHandler`**.

### 2.3 The Fatal Error
In `codex-rs/core/src/tools/registry.rs`:
When the proxy sends a wire-protocol `custom_tool_call` with `name: "apply_patch"`, Codex CLI queries its tool registry:
```rust
if let Some(tool) = self.registered_tool(&tool_name) {
    // executes handler and renders TUI diff
} else {
    // ApplyPatchHandler is NOT registered!
    return format!("unsupported custom tool call: {}", tool_name);
}
```
This is why merely streaming valid `custom_tool_call` SSE frames was not enough: the client runtime had disabled the tool entirely based on the model slug.

---

## 3. The Architecture Solution: Dual-Layer Model Alignment

To resolve this without modifying the upstream Kaggle model or hacking the compiled Codex CLI binary, we established a **dual-layer model architecture**:

```
+-------------------------------------------------------------+
|                Official Codex CLI (codex.exe)               |
|  Client Model: "gpt-5.5" (Catalog Slug / Feature Flag)      |
|  - Matches internal models.json                             |
|  - Registers ApplyPatchHandler                              |
|  - Renders native red/green TUI diffs                       |
|  - Modifies files directly on disk                          |
+------------------------------+------------------------------+
                               |
                   Local HTTP (127.0.0.1:8000)
                   Client Wire: "gpt-5.5"
                               v
+-------------------------------------------------------------+
|               CodexAssistant Python Proxy                   |
|  codex/proxy/handler.py & codex/proxy/stream.py             |
|                                                             |
|  1. Incoming Request Translation:                           |
|     - Codex sends req_json["model"] = "gpt-5.5"             |
|     - sanitize_upstream_request() remaps to active GPU:     |
|       req_json["model"] = "qwen36-35b"                      |
|                                                             |
|  2. Outgoing Response Translation:                          |
|     - Qwen emits call_tool("apply_patch", <patch>)          |
|     - Proxy emits SSE custom_tool_call frames               |
|                                                             |
|  3. Turn History Re-wrapping:                               |
|     - Native custom_tool_call in history -> call_tool       |
|     - 100% KV-cache hit rate on remote llama-server         |
+------------------------------+------------------------------+
                               |
                  Cloudflare Tunnel (TLS Keep-Alive)
                  Upstream Wire: "qwen36-35b"
                               v
+-------------------------------------------------------------+
|             Remote Kaggle Dual-T4 GPU Worker                |
|  llama-server (Qwen 3.6 35B / Dual-slot 64k)                |
+-------------------------------------------------------------+
```

### 3.1 Layer Breakdown

1. **Client Layer (`codex.exe` <-> Proxy)**:
   - Codex CLI runs with `-c model="gpt-5.5"` and `-m gpt-5.5`.
   - `gpt-5.5` is a built-in catalog entry in Codex CLI with `apply_patch_tool_type: "freeform"`.
   - `ApplyPatchHandler` is registered and active in the Codex CLI client.

2. **Upstream Layer (Proxy <-> Kaggle GPU)**:
   - In `codex/proxy/handler.py`:
     ```python
     def get_active_model_id() -> str:
         # Reads upstream_model from config.toml, or KAGGLE_ACTIVE_MODEL env var
         # Always returns the real GPU model: "qwen36-35b"
     ```
   - In `sanitize_upstream_request()`:
     ```python
     # Remap client model to actual upstream Kaggle GPU model
     req_json["model"] = active_model  # e.g. "qwen36-35b"
     ```
   - The remote worker receives the exact model ID it expects.

3. **Storage Configuration (`%APPDATA%\Assistant\config.toml`)**:
   ```toml
   suppress_unstable_features_warning = true
   model = "gpt-5.5"
   upstream_model = "qwen36-35b"
   model_provider = "assistant-gpu-proxy"
   model_reasoning_effort = "high"
   ```

4. **User-Facing Presentation**:
   - `codex/probe.py` and `codex/runner.py` display the real model in terminal banners:
     ```text
     • Active Model : Qwen-3.6-35B (Vision / Multimodal - 2 Slots x 64k)
     Launching Codex CLI [qwen36-35b GPU via gpt-5.5 client profile] in: ...
     ```

---

## 4. SSE Wire Protocol Specification

When Qwen invokes `call_tool(tool_name="apply_patch", arguments=...)`:
The proxy unwraps the arguments and transforms the stream into native SSE events:

### Event 1: Tool Call Registered
```http
event: response.output_item.added
data: {"type":"response.output_item.added","output_index":0,"item":{"id":"ctc_xxx","type":"custom_tool_call","status":"in_progress","call_id":"call_xxx","name":"apply_patch","input":""}}
```

### Event 2: Streaming Patch Input Deltas
Lines of the patch stream as deltas for real-time TUI diff rendering:
```http
event: response.custom_tool_call_input.delta
data: {"type":"response.custom_tool_call_input.delta","item_id":"ctc_xxx","call_id":"call_xxx","output_index":0,"delta":"*** Begin Patch\n*** Add File: patch_test.txt\n+Apple\n+Banana\n+Orange\n*** End Patch\n"}
```

### Event 3: Delta Completed
```http
event: response.custom_tool_call_input.done
data: {"type":"response.custom_tool_call_input.done","item_id":"ctc_xxx","output_index":0,"input":"*** Begin Patch\n*** Add File: patch_test.txt\n+Apple\n+Banana\n+Orange\n*** End Patch\n"}
```

### Event 4: Item Done
```http
event: response.output_item.done
data: {"type":"response.output_item.done","output_index":0,"item":{"id":"ctc_xxx","type":"custom_tool_call","status":"completed","call_id":"call_xxx","name":"apply_patch","input":"*** Begin Patch\n*** Add File: patch_test.txt\n+Apple\n+Banana\n+Orange\n*** End Patch\n"}}
```

Codex CLI consumes these events, generates approval prompts (or auto-approves in `danger-full-access` mode), applies the patch to disk, and prints:
```text
• Added patch_test.txt (+3 -0)
+Apple
+Banana
+Orange
```

---

## 5. Key File Locations

| File | Role |
|---|---|
| [`codex/probe.py`](file:///c:/Users/teja9/OneDrive/Desktop/codexAssistant/codex/probe.py) | Probes remote Kaggle GPU, writes `model = "gpt-5.5"` and `upstream_model = "qwen36-35b"` to config. |
| [`codex/runner.py`](file:///c:/Users/teja9/OneDrive/Desktop/codexAssistant/codex/runner.py) | Launches `codex.exe` with `-c model="gpt-5.5"` and `-m gpt-5.5`. |
| [`codex/proxy/handler.py`](file:///c:/Users/teja9/OneDrive/Desktop/codexAssistant/codex/proxy/handler.py) | Translates `req_json["model"]` to upstream model, hosts `/v1/models`. |
| [`codex/proxy/stream.py`](file:///c:/Users/teja9/OneDrive/Desktop/codexAssistant/codex/proxy/stream.py) | Transforms Qwen `call_tool` into SSE `custom_tool_call` deltas. |
| [`codex/config/codex_profile.toml`](file:///c:/Users/teja9/OneDrive/Desktop/codexAssistant/codex/config/codex_profile.toml) | Base client profile template. |
| [`tests/test_model_discovery.py`](file:///c:/Users/teja9/OneDrive/Desktop/codexAssistant/tests/test_model_discovery.py) | Regression tests for model translation and discovery. |

---

## 6. Verification

Run the full automated test suite anytime to verify regression safety:
```powershell
python -m pytest tests/test_model_discovery.py tests/test_apply_patch_custom_tool.py tests/test_generalized_custom_tools.py tests/test_apply_patch_history_translation.py tests/test_apply_patch_native_stream.py
```
Expected output: **32 passed in ~0.5s**.
