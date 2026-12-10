import struct
from pathlib import Path

from kaggle.config.model_config.catalog import ModelCatalog, get_qwen4_35b, get_qwen36_35b_1slot
from kaggle.deploy_notebook.modules.gpu_allocator import check_resource_admission, VRAM_PER_GPU_MIB
from kaggle.deploy_notebook.modules.model_resolver import read_gguf_metadata_summary
from kaggle.deploy_notebook.modules.server_runner import build_native_server_command


def test_qwen4_35b_ud_q4_k_xl_admitted_via_cpu_moe_offload():
    profile = get_qwen4_35b(slots=1)
    assert profile.context_size == 131072
    admitted, effective_ctx, breakdown, msg = check_resource_admission(
        model_size_gb=33.75,
        profile=profile,
        target_context=131072,
        num_gpus=2,
        has_vision_active=False,
        gguf_n_layers=40,
    )
    assert admitted is True, msg
    assert effective_ctx == 131072
    assert breakdown["engram_cpu_offload"] is True
    assert breakdown["n_cpu_moe"] == 0
    assert breakdown["cpu_offload_mib"] == 11776.0
    assert breakdown["est_gpu0_mib"] <= VRAM_PER_GPU_MIB - 1200.0
    assert breakdown["est_gpu1_mib"] <= VRAM_PER_GPU_MIB - 1200.0
    assert "Engram CPU Offload" in msg


def test_qwen36_35b_fits_without_cpu_moe_offload():
    profile = get_qwen36_35b_1slot()
    admitted, effective_ctx, breakdown, msg = check_resource_admission(
        model_size_gb=21.5,
        profile=profile,
        target_context=profile.context_size,
        num_gpus=2,
        has_vision_active=True,
    )
    assert admitted is True, msg
    assert breakdown["n_cpu_moe"] == 0
    assert breakdown["cpu_offload_mib"] == 0.0


def test_build_native_server_command_includes_n_cpu_moe_when_set():
    profile = get_qwen4_35b(slots=1)
    cmd_offload = build_native_server_command(
        binary_path="/nonexistent/llama-server",
        model_path="/kaggle/input/model.gguf",
        profile=profile,
        effective_context=65536,
        n_cpu_moe=12,
        n_layers=40,
    )
    assert "--n-cpu-moe" in cmd_offload
    idx = cmd_offload.index("--n-cpu-moe")
    assert cmd_offload[idx + 1] == "12"

    cmd_full_gpu = build_native_server_command(
        binary_path="/nonexistent/llama-server",
        model_path="/kaggle/input/model.gguf",
        profile=profile,
        effective_context=65536,
        n_cpu_moe=0,
    )
    assert "--n-cpu-moe" not in cmd_full_gpu
    assert "--reasoning-preserve" in cmd_full_gpu
    assert "-ot" in cmd_full_gpu and "per_layer_token_embd=CPU" in cmd_full_gpu
    assert "--spec-type" in cmd_full_gpu and "draft-mtp" in cmd_full_gpu
    kw_idx = cmd_full_gpu.index("--chat-template-kwargs")
    assert '"reasoning_effort": "high"' in cmd_full_gpu[kw_idx + 1]


def test_read_gguf_metadata_summary_extracts_block_count(tmp_path: Path):
    gguf_file = tmp_path / "test-qwen4.gguf"
    payload = bytearray(b"GGUF\x03\x00\x00\x00")
    payload.extend(b"qwen4moe.block_count\x04\x00\x00\x00")
    payload.extend(struct.pack("<I", 40))
    payload.extend(b"tokenizer.chat_template")
    payload.extend(b"\x00" * (1024 * 1024 + 64))
    gguf_file.write_bytes(bytes(payload))

    meta = read_gguf_metadata_summary(gguf_file)
    assert meta["valid_gguf"] is True
    assert meta["architecture"] == "qwen4moe"
    assert meta["n_layers"] == 40
    assert meta["has_chat_template"] is True


def test_catalog_qwen4_lookup():
    profile = ModelCatalog.get_by_id("qwen4-35b")
    assert profile is not None
    assert profile.id == "qwen4-35b"
    assert profile.is_moe is True
    datasets, _ = ModelCatalog.get_kernel_sources(profile)
    assert "rohitvijayadapa2006/qwen4-runtime-cuda12-sm75" in datasets
    assert "rohitvijayadapa/ornith-runtime-cuda12-sm75" not in datasets

    qwen36 = get_qwen36_35b_1slot()
    q36_datasets, _ = ModelCatalog.get_kernel_sources(qwen36)
    assert "rohitvijayadapa/ornith-runtime-cuda12-sm75" in q36_datasets


def test_proxy_sanitize_maps_qwen4_reasoning_effort():
    import json
    from codex.proxy.handler import sanitize_upstream_request

    req_med = {"model": "qwen4-35b", "input": [{"type": "message", "role": "user", "content": "hi"}]}
    out_med = json.loads(
        sanitize_upstream_request(req_med, "/v1/responses", thinking_on=True, effort="medium", active_model="qwen4-35b").decode()
    )
    assert out_med["reasoning_effort"] == "high"

    req_off = {"model": "qwen4-35b", "input": [{"type": "message", "role": "user", "content": "hi"}]}
    out_off = json.loads(
        sanitize_upstream_request(req_off, "/v1/responses", thinking_on=False, effort="none", active_model="qwen4-35b").decode()
    )
    assert out_off["reasoning_effort"] == "off"


def test_auth_gateway_normalizes_qwen4_reasoning_effort():
    import json
    from kaggle.deploy_notebook.modules.auth_gateway import AuthenticatedGatewayHandler

    raw = json.dumps({
        "model": "qwen4-35b",
        "reasoning_effort": "medium",
        "chat_template_kwargs": {"reasoning_effort": "medium"},
        "messages": [{"role": "user", "content": "hi"}],
    }).encode("utf-8")
    out = json.loads(AuthenticatedGatewayHandler._normalize_qwen4_reasoning(raw).decode("utf-8"))
    assert out["reasoning_effort"] == "high"
    assert out["chat_template_kwargs"]["reasoning_effort"] == "high"

    raw_q38 = json.dumps({
        "model": "qwen38-27b-1slot",
        "reasoning_effort": "high",
        "messages": [
            {"role": "system", "content": "root sys"},
            {"role": "user", "content": "hi"},
            {"role": "developer", "content": "turn dev"},
        ],
    }).encode("utf-8")
    out_q38 = json.loads(AuthenticatedGatewayHandler._normalize_qwen4_reasoning(raw_q38).decode("utf-8"))
    assert out_q38["reasoning_effort"] == "xhigh"
    assert out_q38["messages"][0] == {"role": "system", "content": "root sys"}
    assert out_q38["messages"][2] == {"role": "user", "content": "turn dev"}
