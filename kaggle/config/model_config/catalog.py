"""
Curated Qwen Model Catalog (Multimodal & Dual/Single Slot Configurations).

Model 1: Qwen-3.6-35B (Multimodal with mmproj vision projector - Dual-slot 86k)
  - Fixed dataset source: saitejavenkatavinay/qwen36-35b-a3b-q4km
  - Fixed mmproj source: saitejavenkatavinay/qwen36-35b-mmproj

Model 2: Qwen-3.8-27B Single-Slot (Big Context Window: 128k / 1 Slot)
  - Fixed model source: saitejavenkatavinay/ornith-qwen38-27b/gguf/q4-k-m-vision/1
  - Fixed dataset source: saitejavenkatavinay/ornith-qwen38-27b
  - Fixed mmproj source: saitejavenkatavinay/qwen36-35b-mmproj

Model 3: Qwen-3.8-27B Dual-Slot (86k Context per Slot / 2 Slots = 172k Total)
  - Fixed model source: saitejavenkatavinay/ornith-qwen38-27b/gguf/q4-k-m-vision/1
  - Fixed dataset source: saitejavenkatavinay/ornith-qwen38-27b
  - Fixed mmproj source: saitejavenkatavinay/qwen36-35b-mmproj
"""
from __future__ import annotations

from typing import List, Optional
from kaggle.config.auth_config.manager import load_accounts
from kaggle.config.model_config.common import COMMON_RUNTIME_DATASETS
from kaggle.config.model_config.profile import ModelProfile
from kaggle.config.model_config.manifest import ModelCompatibilityManifest, ModelCapabilities, CapabilityState


def get_active_username() -> str:
    """Retrieve active Kaggle username from .env without hardcoding."""
    active, _ = load_accounts()
    return active.username if active else ""


def get_qwen36_35b(slots: int = 1) -> ModelProfile:
    """Qwen-3.6-35B: Multimodal with vision projector (Single Slot 131k or Dual Slot 64k)."""
    user = get_active_username()
    user_fallback = [f"{user}/qwen36-35b-a3b-q4km"] if user else []

    is_single = (slots == 1)
    disp = "Qwen-3.6-35B (Vision / Multimodal - 1 Slot x 200k)" if is_single else "Qwen-3.6-35B (Vision / Multimodal - 2 Slots x 64k)"

    return ModelProfile(
        id="qwen36-35b",
        display_name=disp,
        filename="qwen36-35b-a3b-q4km.gguf",
        has_vision=True,
        context_size=200000 if is_single else 131072,
        parallel_slots=slots,
        weight_size_gb=21.5,
        quantization="Q4_K_M",
        gpu_target="NVIDIA Tesla T4 x2",
        split_mode="LAYER",
        preserve_reasoning=True,
        is_moe=True,
        dataset_source="saitejavenkatavinay/qwen36-35b-a3b-q4km",
        fallback_sources=user_fallback + [
            "saitejavenkatavinay/qwen36-35b-a3b-q4km",
        ],
        filename_patterns=[
            "Qwen3.6-35B-A3B-Q4_K_M.gguf",
            "qwen36-35b-a3b-q4km.gguf",
            "*qwen*36*35b*q4_k_m*.gguf",
            "*Qwen3.6*35B*Q4_K_M*.gguf",
        ],
        mmproj_source="saitejavenkatavinay/qwen36-35b-mmproj",
        mmproj_filename="mmproj-qwen36-35b-f16.gguf",
        manifest=ModelCompatibilityManifest(
            model_id="qwen36-35b",
            gguf_source_repo="saitejavenkatavinay/qwen36-35b-a3b-q4km",
            gguf_filename="Qwen3.6-35B-A3B-Q4_K_M.gguf",
            context_length=131072,
            projector_filename="mmproj-qwen36-35b-f16.gguf",
            projector_source_repo="saitejavenkatavinay/qwen36-35b-mmproj",
            capabilities=ModelCapabilities(
                text=CapabilityState.VERIFIED_BASIC,
                vision_simple=CapabilityState.VERIFIED_BASIC,
                vision_complex=CapabilityState.UNVERIFIED,
                tool_calling=CapabilityState.VERIFIED_BASIC,
            ),
        ),
    )


def get_qwen36_35b_1slot() -> ModelProfile:
    """Qwen-3.6-35B Single-Slot (Big Context Window: 131k / 1 Slot)."""
    return get_qwen36_35b(slots=1)


def get_qwen36_35b_2slot() -> ModelProfile:
    """Qwen-3.6-35B Dual-Slot (64k Context per Slot / 2 Slots = 128k Total)."""
    return get_qwen36_35b(slots=2)


def get_qwen38_27b_1slot() -> ModelProfile:
    """Qwen-3.8-27B: Single-slot big context window (200,000 tokens / 1 Slot)."""
    user = get_active_username()
    user_fallback = [f"{user}/ornith-qwen38-27b"] if user else []

    return ModelProfile(
        id="qwen38-27b-1slot",
        display_name="Qwen-3.8-27B (Big Context - 150k / 1 Slot)",
        filename="Qwen3.8-27B-Q4_K_M.gguf",
        has_vision=True,
        context_size=150000,
        parallel_slots=1,
        weight_size_gb=16.5,
        quantization="Q4_K_M",
        gpu_target="NVIDIA Tesla T4 x2",
        split_mode="LAYER",
        preserve_reasoning=True,
        model_source="saitejavenkatavinay/ornith-qwen38-27b/gguf/q4-k-m-vision/1",
        dataset_source="saitejavenkatavinay/ornith-qwen38-27b",
        fallback_sources=user_fallback + [
            "saitejavenkatavinay/ornith-qwen38-27b",
        ],
        filename_patterns=[
            "Qwen3.8-27B-Q4_K_M.gguf",
            "*qwen*3*8*27b*q4_k_m*.gguf",
            "*ornith*qwen*38*.gguf",
        ],
        mmproj_source="saitejavenkatavinay/qwen36-35b-mmproj",
        mmproj_filename="mmproj-qwen38-27b-f16.gguf",
        manifest=ModelCompatibilityManifest(
            model_id="qwen38-27b-1slot",
            gguf_source_repo="saitejavenkatavinay/ornith-qwen38-27b",
            gguf_filename="Qwen3.8-27B-Q4_K_M.gguf",
            context_length=150000,
            projector_filename="mmproj-Qwen3.8-27B-f16.gguf",
            projector_source_repo="saitejavenkatavinay/qwen36-35b-mmproj",
            capabilities=ModelCapabilities(
                text=CapabilityState.VERIFIED_BASIC,
                vision_simple=CapabilityState.UNVERIFIED,
                vision_complex=CapabilityState.UNVERIFIED,
                tool_calling=CapabilityState.UNVERIFIED,
            ),
        ),
    )


def get_qwen38_27b_2slot() -> ModelProfile:
    """Qwen-3.8-27B: Dual-slot parallel agent (2 Slots x 86,000 tokens = 172k Total)."""
    user = get_active_username()
    user_fallback = [f"{user}/ornith-qwen38-27b"] if user else []

    return ModelProfile(
        id="qwen38-27b-2slot",
        display_name="Qwen-3.8-27B (Dual-Slot - 2 Slots x 86k)",
        filename="Qwen3.8-27B-Q4_K_M.gguf",
        has_vision=True,
        context_size=172000,
        parallel_slots=2,
        weight_size_gb=16.5,
        quantization="Q4_K_M",
        gpu_target="NVIDIA Tesla T4 x2",
        split_mode="LAYER",
        model_source="saitejavenkatavinay/ornith-qwen38-27b/gguf/q4-k-m-vision/1",
        dataset_source="saitejavenkatavinay/ornith-qwen38-27b",
        fallback_sources=user_fallback + [
            "saitejavenkatavinay/ornith-qwen38-27b",
        ],
        filename_patterns=[
            "Qwen3.8-27B-Q4_K_M.gguf",
            "*qwen*3*8*27b*q4_k_m*.gguf",
            "*ornith*qwen*38*.gguf",
        ],
        mmproj_source="saitejavenkatavinay/qwen36-35b-mmproj",
        mmproj_filename="mmproj-qwen38-27b-f16.gguf",
        manifest=ModelCompatibilityManifest(
            model_id="qwen38-27b-2slot",
            gguf_source_repo="saitejavenkatavinay/ornith-qwen38-27b",
            gguf_filename="Qwen3.8-27B-Q4_K_M.gguf",
            context_length=86000,
            projector_filename="mmproj-Qwen3.8-27B-f16.gguf",
            projector_source_repo="saitejavenkatavinay/qwen36-35b-mmproj",
            capabilities=ModelCapabilities(
                text=CapabilityState.VERIFIED_BASIC,
                vision_simple=CapabilityState.UNVERIFIED,
                vision_complex=CapabilityState.UNVERIFIED,
                tool_calling=CapabilityState.UNVERIFIED,
            ),
        ),
    )


def get_qwen38_27b(slots: int = 2) -> ModelProfile:
    """Convenience alias: returns 1-slot or 2-slot Qwen 3.8 based on parameter."""
    if slots == 1:
        return get_qwen38_27b_1slot()
    return get_qwen38_27b_2slot()


def get_qwen4_35b(slots: int = 1) -> ModelProfile:
    """Qwen-4-35B-A3B: Kaggle Model (Single Slot 64k)."""
    user = get_active_username()
    user_fallback = [f"{user}/qwen4-35b-a3b-gguf"] if user else []

    return ModelProfile(
        id="qwen4-35b",
        display_name="Qwen-4-35B-A3B (1 Slot x 128k)",
        filename="qwen4-35b-a3b-q4km.gguf",
        has_vision=False,
        context_size=131072,
        parallel_slots=1,
        weight_size_gb=33.75,
        quantization="UD-Q4_K_XL",
        gpu_target="NVIDIA Tesla T4 x2",
        split_mode="LAYER",
        preserve_reasoning=True,
        is_moe=True,
        model_source="saitejavenkatavinay/qwen4-35b-a3b-gguf/gguf/default/1",
        dataset_source="",
        fallback_sources=user_fallback + [
            "saitejavenkatavinay/qwen4-35b-a3b-gguf",
        ],
        filename_patterns=[
            "*Qwen4*35B*UD-Q4_K_XL*.gguf",
            "*qwen*4*35b*q4_k_m*.gguf",
            "*qwen*4*35b*.gguf",
            "*qwen4*.gguf",
            "*.gguf",
        ],
        extra_metadata={
            "runtime_dataset": "rohitvijayadapa2006/qwen4-runtime-cuda12-sm75",
        },
        manifest=ModelCompatibilityManifest(
            model_id="qwen4-35b",
            gguf_source_repo="saitejavenkatavinay/qwen4-35b-a3b-gguf",
            gguf_filename="qwen4-35b-a3b-q4km.gguf",
            context_length=131072,
            capabilities=ModelCapabilities(
                text=CapabilityState.VERIFIED_BASIC,
                vision_simple=CapabilityState.UNSUPPORTED,
                vision_complex=CapabilityState.UNSUPPORTED,
                tool_calling=CapabilityState.VERIFIED_BASIC,
            ),
        ),
    )


def get_qwen4_35b_1slot() -> ModelProfile:
    """Qwen-4-35B-A3B Single-Slot (64k / 1 Slot)."""
    return get_qwen4_35b(slots=1)


class ModelCatalog:
    """Registry maintaining active Qwen models."""

    @classmethod
    def list_models(cls) -> List[ModelProfile]:
        return [
            get_qwen36_35b_1slot(),
            get_qwen36_35b_2slot(),
            get_qwen38_27b_1slot(),
            get_qwen38_27b_2slot(),
            get_qwen4_35b_1slot(),
        ]

    @classmethod
    def get_default(cls) -> ModelProfile:
        return get_qwen36_35b_1slot()

    @classmethod
    def get_by_id(cls, model_id: str) -> Optional[ModelProfile]:
        norm = model_id.strip().lower().replace("_", "-").replace(".", "")
        # Specific match for Qwen 4 35B (1-slot 64k)
        if norm in ("qwen4-35b-1slot", "qwen4-1slot", "qwen-4-1slot", "qwen4-35b", "qwen4"):
            return get_qwen4_35b_1slot()
        # Specific match for Qwen 3.6 1-slot vs 2-slot
        if norm in ("qwen36-35b-1slot", "qwen36-1slot", "qwen-36-1slot", "36-1slot", "qwen36-35b", "qwen36"):
            return get_qwen36_35b_1slot()
        if norm in ("qwen36-35b-2slot", "qwen36-2slot", "qwen-36-2slot", "36-2slot"):
            return get_qwen36_35b_2slot()
        # Specific match for Qwen 3.8 1-slot requests
        if norm in ("qwen38-27b-1slot", "qwen38-1slot", "qwen-38-1slot", "1slot", "single-slot", "big-context"):
            return get_qwen38_27b_1slot()
        # Specific match for Qwen 3.8 2-slot requests
        if norm in ("qwen38-27b-2slot", "qwen38-2slot", "qwen-38-2slot", "2slot", "dual-slot", "86k"):
            return get_qwen38_27b_2slot()
        # Generic match across registered models
        for m in cls.list_models():
            m_norm = m.id.lower().replace("_", "-").replace(".", "")
            if norm == m_norm or norm in m_norm:
                return m
        # Fallback for plain "qwen38" or "qwen38-27b"
        if "qwen38" in norm:
            return get_qwen38_27b_2slot()
        return None

    @classmethod
    def get_kernel_sources(cls, model: ModelProfile) -> tuple[list[str], list[str]]:
        """
        Generate exact (dataset_sources, model_sources) list for kernel-metadata.json.
        Merges common runtime wheels with model-specific fixed paths.
        """
        datasets = list(COMMON_RUNTIME_DATASETS)
        custom_runtime = model.extra_metadata.get("runtime_dataset") if getattr(model, "extra_metadata", None) else None
        if custom_runtime:
            datasets = [custom_runtime if d.endswith("ornith-runtime-cuda12-sm75") else d for d in datasets]
        models = []

        if model.dataset_source and model.dataset_source not in datasets:
            datasets.append(model.dataset_source)
        if model.mmproj_source and model.mmproj_source not in datasets:
            datasets.append(model.mmproj_source)
        if model.model_source:
            models.append(model.model_source)

        return datasets, models
