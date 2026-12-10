"""
Phase 3: Model-Specific Resource Admission & VRAM Headroom Check.

Calculates accurate KV cache using the specific model's n_layers, n_kv_heads, and head_dim.
Enforces strict 1-2 GB headroom per GPU. Fails startup if resource admission fails.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

try:
    from kaggle.config.model_config.profile import ModelProfile
except ImportError:
    pass

VRAM_PER_GPU_MIB = 16160.0       # ~15.78 GiB physical VRAM on Tesla T4
MAX_ALLOC_TARGET_MIB = 14336.0   # ~14.00 GiB (reserves ~1.8 GiB safety headroom per card)
SAFETY_HEADROOM_MIB = 1824.0     # ~1.8 GiB headroom


def calculate_conservative_deltanet_state_mib(
    n_deltanet_layers: int = 48,
    n_heads: int = 16,
    d_head: int = 128,
    bytes_per_elem: float = 2.0,  # FP16 state
) -> float:
    """
    Standard formula for Gated DeltaNet recurrent state matrix:
    State size per head = d_head * d_head (accumulated outer products)
    Memory per layer = n_heads * (d_head^2) * bytes_per_elem
    Total memory = n_deltanet_layers * Memory per layer
    For 48 layers * 16 heads * (128^2) * 2 bytes = 25,165,824 bytes = ~24.0 MiB per layer -> ~1,152 MiB (~1.125 GiB).
    """
    state_bytes_per_layer = n_heads * (d_head ** 2) * bytes_per_elem
    total_bytes = n_deltanet_layers * state_bytes_per_layer
    return total_bytes / (1024 * 1024)


def estimate_hybrid_memory_footprint(
    context_tokens: int,
    n_full_attn_layers: int = 16,
    n_deltanet_layers: int = 48,
    n_kv_heads: int = 4,
    head_dim: int = 256,
    cache_type: str = "q8_0",
    deltanet_recurrent_mib: Optional[float] = None,
) -> Tuple[float, float, float, str]:
    """
    Subtask 3: Architecture-aware hybrid memory estimator.
    Distinguishes:
    1. Token-indexed attention KV cache: Strictly for the full-attention layers (16 layers).
       Using Q8_0 (1.0625 bytes/elem): 2 * 16 * 4 * 256 * 65536 * 1.0625 = ~2,176 MiB (~2.125 GiB).
    2. DeltaNet recurrent state: Never silently assumed as zero.
       If empirically provided, uses that verified figure.
       Otherwise, applies documented conservative mathematical formula:
       48 layers * 16 heads * (128^2) * 2 bytes = ~1,152.0 MiB (~1.13 GiB).
    
    Returns:
        (total_kv_and_state_mib, token_kv_cache_mib, deltanet_state_mib, status_note)
    """
    if cache_type == "q4_0":
        bytes_per_elem = 0.5625
    elif cache_type == "q8_0":
        bytes_per_elem = 1.0625
    else:
        bytes_per_elem = 2.0
    # Full-attention token-indexed KV cache
    token_kv_bytes = 2 * n_full_attn_layers * n_kv_heads * head_dim * context_tokens * bytes_per_elem
    token_kv_cache_mib = token_kv_bytes / (1024 * 1024)

    # Recurrent state memory (must never be silently assumed as 0.0)
    if deltanet_recurrent_mib is not None:
        state_mib = deltanet_recurrent_mib
        status_note = "VERIFIED_EMPIRICAL_STATE"
    else:
        # Documented conservative mathematical allowance (never zero)
        state_mib = calculate_conservative_deltanet_state_mib(
            n_deltanet_layers=n_deltanet_layers,
            n_heads=16,
            d_head=128,
            bytes_per_elem=2.0,
        )
        status_note = "CONSERVATIVE_CALCULATED_ALLOWANCE"

    total_mib = token_kv_cache_mib + state_mib
    return total_mib, token_kv_cache_mib, state_mib, status_note


def estimate_kv_cache_mib(
    context_tokens: int,
    n_layers: int = 64,
    n_kv_heads: int = 4,
    head_dim: int = 256,
    cache_type: str = "q8_0",
) -> float:
    """
    Backward-compatible estimator utilizing hybrid 16/48 architecture for Qwen3.8-27B.
    """
    if n_layers == 64:
        total, _, _, _ = estimate_hybrid_memory_footprint(
            context_tokens=context_tokens,
            n_full_attn_layers=16,
            n_deltanet_layers=48,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            cache_type=cache_type,
        )
        return total

    if cache_type == "q4_0":
        bytes_per_elem = 0.5625
    elif cache_type == "q8_0":
        bytes_per_elem = 1.0625
    else:
        bytes_per_elem = 2.0
    total_bytes = 2 * n_layers * n_kv_heads * head_dim * context_tokens * bytes_per_elem
    return total_bytes / (1024 * 1024)


def check_resource_admission(
    model_size_gb: float,
    profile: ModelProfile,
    target_context: int = 64000,
    num_gpus: int = 2,
    has_vision_active: bool = False,
    parallel_slots: Optional[int] = None,
    gguf_n_layers: Optional[int] = None,
) -> Tuple[bool, int, Dict[str, float], str]:
    """
    Verify whether the model weights and target context window can be safely admitted into VRAM.
    Enforces per-GPU limits independently (assuming layer split across GPUs) to guarantee safety headroom.
    Incorporates per-slot context alignment (target_context // parallel_slots) for multi-slot inference.

    Returns:
        (admitted, effective_context, breakdown, message)
    """
    model_size_mib = model_size_gb * 1024.0
    n_layers = getattr(profile, "n_layers", 64)
    slots = parallel_slots or getattr(profile, "parallel_slots", 2)
    slot_context = target_context // slots if slots > 0 else target_context

    # Layer splitting distribution across GPUs
    layers_per_gpu = [math.ceil(n_layers / num_gpus) if i == 0 else math.floor(n_layers / num_gpus) for i in range(num_gpus)]

    # Model-specific hybrid KV cache estimation
    kv_cache_mib, token_kv_mib, state_mib, state_status = estimate_hybrid_memory_footprint(
        context_tokens=target_context,
        n_full_attn_layers=16 if n_layers == 64 else n_layers,
        n_deltanet_layers=48 if n_layers == 64 else 0,
        n_kv_heads=getattr(profile, "n_kv_heads", 4),
        head_dim=getattr(profile, "head_dim", 256),
        cache_type=os.getenv("LLAMA_CACHE_TYPE_K", "q4_0"),
        deltanet_recurrent_mib=profile.extra_metadata.get("deltanet_recurrent_mib", None),
    )
    vision_buffer_mib = 1024.0 if has_vision_active else 0.0
    scratch_compute_mib = 1024.0

    total_required_mib = model_size_mib + kv_cache_mib + vision_buffer_mib + scratch_compute_mib

    # Per-GPU allocation estimation (GPU 0 handles vision projector buffer & primary overhead)
    weight_fraction_gpu0 = layers_per_gpu[0] / n_layers
    weight_fraction_gpu1 = layers_per_gpu[1] / n_layers if num_gpus > 1 else 0.0

    est_gpu0_mib = (model_size_mib * weight_fraction_gpu0) + (kv_cache_mib * 0.5) + vision_buffer_mib + (scratch_compute_mib * 0.5)
    est_gpu1_mib = (model_size_mib * weight_fraction_gpu1) + (kv_cache_mib * 0.5) + (scratch_compute_mib * 0.5) if num_gpus > 1 else 0.0

    per_gpu_safe_limit = MAX_ALLOC_TARGET_MIB

    breakdown = {
        "model_weights_mib": round(model_size_mib, 1),
        "gpu_weights_mib": round(model_size_mib, 1),
        "cpu_offload_mib": 0.0,
        "n_cpu_moe": 0,
        "total_kv_state_mib": round(kv_cache_mib, 1),
        "token_kv_cache_mib": round(token_kv_mib, 1),
        "deltanet_state_mib": round(state_mib, 1),
        "deltanet_status": state_status,
        "vision_buffer_mib": round(vision_buffer_mib, 1),
        "scratch_compute_mib": round(scratch_compute_mib, 1),
        "total_required_mib": round(total_required_mib, 1),
        "est_gpu0_mib": round(est_gpu0_mib, 1),
        "est_gpu1_mib": round(est_gpu1_mib, 1),
        "per_gpu_limit_mib": round(per_gpu_safe_limit, 1),
        "headroom_per_gpu_mib": round(SAFETY_HEADROOM_MIB, 1),
        "parallel_slots": slots,
        "slot_context_tokens": slot_context,
    }

    # Strict per-card admission check: for single-slot 115k context, use realistic 1.2 GB headroom
    effective_safe_limit = per_gpu_safe_limit if slots > 1 else (VRAM_PER_GPU_MIB - 1200.0)
    gpu0_fits = est_gpu0_mib <= effective_safe_limit
    gpu1_fits = (est_gpu1_mib <= effective_safe_limit) if num_gpus > 1 else True

    if gpu0_fits and gpu1_fits:
        headroom_actual = VRAM_PER_GPU_MIB - max(est_gpu0_mib, est_gpu1_mib)
        msg = (
            f"Admitted at full {target_context:,} context ({slots} slots @ {slot_context:,} tokens/slot). "
            f"Estimated per-card peak: GPU 0: {est_gpu0_mib / 1024:.2f} GB, GPU 1: {est_gpu1_mib / 1024:.2f} GB "
            f"(Safe limit: {effective_safe_limit / 1024:.2f} GB with {headroom_actual / 1024:.2f} GB headroom)."
        )
        return True, target_context, breakdown, msg

    # Hybrid CPU-MoE / Engram Offload Admission for MoE models exceeding 2x T4 VRAM (e.g. Qwen4-35B-A3B UD-Q4_K_XL)
    pid_lower = getattr(profile, "id", "").lower()
    is_qwen4 = "qwen4" in pid_lower or "qwen-4" in pid_lower
    is_moe_model = bool(getattr(profile, "is_moe", False) or "a3b" in pid_lower or "moe" in pid_lower)
    if is_moe_model:
        effective_n_layers = gguf_n_layers if (gguf_n_layers and gguf_n_layers > 0) else n_layers
        non_weight_gpu0_mib = (kv_cache_mib * 0.5) + vision_buffer_mib + (scratch_compute_mib * 0.5)
        non_weight_gpu1_mib = ((kv_cache_mib * 0.5) + (scratch_compute_mib * 0.5)) if num_gpus > 1 else 0.0

        # Qwen4-35B-A3B stores a ~11.5 GiB per_layer_token_embd (Engram) table that can reside in Host RAM
        # via `-ot per_layer_token_embd=CPU`, keeping 100% of active MoE + attention + MTP layers on GPU.
        engram_offload_mib = 11776.0 if (is_qwen4 and model_size_mib > 26000.0) else 0.0
        if engram_offload_mib > 0:
            gpu_weights_after_engram = max(0.0, model_size_mib - engram_offload_mib)
            est_gpu0_engram = (gpu_weights_after_engram * weight_fraction_gpu0) + non_weight_gpu0_mib
            est_gpu1_engram = ((gpu_weights_after_engram * weight_fraction_gpu1) + non_weight_gpu1_mib) if num_gpus > 1 else 0.0
            if est_gpu0_engram <= effective_safe_limit and (num_gpus <= 1 or est_gpu1_engram <= effective_safe_limit):
                breakdown["gpu_weights_mib"] = round(gpu_weights_after_engram, 1)
                breakdown["cpu_offload_mib"] = round(engram_offload_mib, 1)
                breakdown["n_cpu_moe"] = 0
                breakdown["engram_cpu_offload"] = True
                breakdown["est_gpu0_mib"] = round(est_gpu0_engram, 1)
                breakdown["est_gpu1_mib"] = round(est_gpu1_engram, 1)
                headroom_actual = VRAM_PER_GPU_MIB - max(est_gpu0_engram, est_gpu1_engram)
                msg = (
                    f"Admitted via Qwen4 Engram CPU Offload at {target_context:,} context ({slots} slots @ {slot_context:,} tokens/slot). "
                    f"Offloading per_layer_token_embd (~{engram_offload_mib / 1024:.2f} GB) to Host RAM; 100% of MoE/Attention/MTP layers on GPU. "
                    f"Estimated per-card VRAM: GPU 0: {est_gpu0_engram / 1024:.2f} GB, GPU 1: {est_gpu1_engram / 1024:.2f} GB "
                    f"(Safe limit: {effective_safe_limit / 1024:.2f} GB with {headroom_actual / 1024:.2f} GB headroom)."
                )
                return True, target_context, breakdown, msg

        # Reserve an extra 512 MiB per GPU cushion for MoE routing & CUDA runtime buffers
        moe_target_limit = effective_safe_limit - 512.0
        max_weight_gpu0 = max(0.0, moe_target_limit - non_weight_gpu0_mib)
        max_weight_gpu1 = max(0.0, moe_target_limit - non_weight_gpu1_mib) if num_gpus > 1 else 0.0
        max_gpu_weights_mib = max_weight_gpu0 + max_weight_gpu1

        required_offload_mib = model_size_mib - max_gpu_weights_mib
        # Routed MoE experts account for ~88% of total weights in 35B-A3B; cap offload to 22 GiB Host RAM
        moe_experts_total_mib = model_size_mib * 0.88
        if 0 < required_offload_mib <= moe_experts_total_mib and required_offload_mib <= 22528.0:
            offload_fraction = min(1.0, required_offload_mib / moe_experts_total_mib)
            n_cpu_moe = max(1, min(effective_n_layers, math.ceil(effective_n_layers * offload_fraction)))
            actual_offload_mib = moe_experts_total_mib * (n_cpu_moe / effective_n_layers)
            gpu_weights_mib = max(0.0, model_size_mib - actual_offload_mib)

            est_gpu0_mib = (gpu_weights_mib * weight_fraction_gpu0) + non_weight_gpu0_mib
            est_gpu1_mib = ((gpu_weights_mib * weight_fraction_gpu1) + non_weight_gpu1_mib) if num_gpus > 1 else 0.0

            if est_gpu0_mib <= effective_safe_limit and (num_gpus <= 1 or est_gpu1_mib <= effective_safe_limit):
                breakdown["gpu_weights_mib"] = round(gpu_weights_mib, 1)
                breakdown["cpu_offload_mib"] = round(actual_offload_mib, 1)
                breakdown["n_cpu_moe"] = n_cpu_moe
                breakdown["est_gpu0_mib"] = round(est_gpu0_mib, 1)
                breakdown["est_gpu1_mib"] = round(est_gpu1_mib, 1)
                headroom_actual = VRAM_PER_GPU_MIB - max(est_gpu0_mib, est_gpu1_mib)
                msg = (
                    f"Admitted via Hybrid CPU-MoE Offload at {target_context:,} context ({slots} slots @ {slot_context:,} tokens/slot). "
                    f"Offloading {n_cpu_moe}/{effective_n_layers} layers' MoE experts to CPU RAM (~{actual_offload_mib / 1024:.2f} GB). "
                    f"Estimated per-card VRAM: GPU 0: {est_gpu0_mib / 1024:.2f} GB, GPU 1: {est_gpu1_mib / 1024:.2f} GB "
                    f"(Safe limit: {effective_safe_limit / 1024:.2f} GB with {headroom_actual / 1024:.2f} GB headroom)."
                )
                return True, target_context, breakdown, msg

    # Calculate safe fallback context if requested
    max_kv_allowed = 2 * (effective_safe_limit - max(est_gpu0_mib - (kv_cache_mib * 0.5), est_gpu1_mib - (kv_cache_mib * 0.5)))
    if max_kv_allowed > 512.0:
        bytes_per_token = kv_cache_mib / target_context
        safe_ctx = int(max_kv_allowed / bytes_per_token)
        safe_ctx = max(8192, (safe_ctx // 4096) * 4096)
        safe_slot_ctx = safe_ctx // slots if slots > 0 else safe_ctx
        msg = (
            f"Target context {target_context:,} ({slots} slots @ {slot_context:,} tokens/slot) exceeds safe per-GPU VRAM limit "
            f"({SAFETY_HEADROOM_MIB:.0f} MB headroom per card). "
            f"Safe supported context ceiling: {safe_ctx:,} tokens ({slots} slots @ {safe_slot_ctx:,} tokens/slot)."
        )
        return False, safe_ctx, breakdown, msg

    return False, 0, breakdown, f"Model size ({model_size_gb:.2f} GB) too large to maintain required per-GPU VRAM safety headroom."
