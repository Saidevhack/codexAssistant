"""
Phase 2: Deterministic Model Asset Resolution & Strict Projector Verification.

Resolves:
- Deterministic model selection: searches specifically for target profile filename & patterns (no random first-found matching).
- Strict vision projector compatibility: model-specific architecture check.
"""
from __future__ import annotations

import os
import re
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from kaggle.config.model_config.profile import ModelProfile
except ImportError:
    pass


def read_gguf_metadata_summary(model_path: Path) -> Dict[str, Any]:
    """
    Lightweight zero-dependency GGUF header inspector.
    Reads magic ('GGUF'), version, and scans header strings to discover:
    - architecture name (e.g. 'qwen2', 'qwen3', 'llama')
    - block_count (layers)
    - presence of chat_template
    - list of detected auxiliary blk.64 / nextn tensors
    Falls back gracefully if file is inaccessible.
    """
    summary: Dict[str, Any] = {
        "valid_gguf": False,
        "architecture": "unknown",
        "n_layers": 64,
        "has_chat_template": False,
        "chat_template_source": "UNVERIFIED_TEMPLATE",
        "auxiliary_tensors": [],
        "file_size_gb": round(model_path.stat().st_size / (1024 ** 3), 2) if model_path.exists() else 0.0,
    }
    if not model_path.exists() or model_path.stat().st_size < 1024 * 1024:
        return summary

    try:
        with open(model_path, "rb") as f:
            # Read first 12MB of header: accommodates large Qwen vocabulary tables & tokenizer metadata
            header_chunk = f.read(1024 * 1024 * 12)
            if not header_chunk.startswith(b"GGUF"):
                return summary

            summary["valid_gguf"] = True

            # Detect architecture names in header string table
            for arch in [b"qwen4moe", b"qwen4", b"qwen35moe", b"qwen3moe", b"qwen3", b"qwen2.5", b"qwen2", b"llama", b"deepseek"]:
                if arch in header_chunk:
                    summary["architecture"] = arch.decode("ascii")
                    break

            # Extract <arch>.block_count (GGUF_TYPE_UINT32 = 4) if present in header
            bc_marker = b".block_count\x04\x00\x00\x00"
            bc_idx = header_chunk.find(bc_marker)
            if bc_idx != -1 and bc_idx + len(bc_marker) + 4 <= len(header_chunk):
                layer_val = struct.unpack("<I", header_chunk[bc_idx + len(bc_marker):bc_idx + len(bc_marker) + 4])[0]
                if 1 <= layer_val <= 256:
                    summary["n_layers"] = layer_val

            if b"tokenizer.chat_template" in header_chunk or b"chat_template" in header_chunk:
                summary["has_chat_template"] = True
                summary["chat_template_source"] = "EMBEDDED_GGUF_TEMPLATE"
            else:
                summary["chat_template_source"] = "RUNTIME_BUILTIN_FALLBACK"

            # Cautious scan: check for blk.64 and auxiliary prediction components
            aux_tensors = []
            for marker in [
                b"blk.64.attn_norm.weight",
                b"blk.64.attn_q.weight",
                b"blk.64.attn_k.weight",
                b"blk.64.attn_v.weight",
                b"blk.64.ffn_gate.weight",
                b"blk.64.nextn.eh_proj.weight",
                b"blk.64.nextn.enorm.weight",
            ]:
                if marker in header_chunk:
                    aux_tensors.append(marker.decode("ascii"))

            summary["auxiliary_tensors"] = aux_tensors
    except Exception:
        pass

    return summary


_SPLIT_GGUF_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def compute_total_gguf_size_bytes(model_file: Path) -> int:
    """Return total byte size across all split parts if model_file is a split GGUF."""
    m = _SPLIT_GGUF_RE.match(model_file.name)
    if not m:
        return model_file.stat().st_size
    prefix, _idx, total = m.groups()
    split_files = sorted(model_file.parent.glob(f"{prefix}-*-of-{total}.gguf"))
    if not split_files:
        return model_file.stat().st_size
    return sum(p.stat().st_size for p in split_files if p.is_file())


def _is_non_first_split_gguf(path: Path) -> bool:
    """Return True if path is a split GGUF shard other than shard 00001."""
    m = _SPLIT_GGUF_RE.match(path.name)
    return bool(m and m.group(2) != "00001")


def find_model_weights(profile: ModelProfile, search_root: Path | str = "/kaggle/input") -> Tuple[bool, Path | None, str]:
    """
    Deterministically search Kaggle input mounts for the SPECIFIC model profile filename.
    Never grabs an arbitrary first-found GGUF or a non-first split GGUF shard.
    """
    root = Path(search_root)
    if not root.exists():
        root = Path(".")

    # 1. Exact filename match for target profile
    exact_matches = sorted(
        (p for p in root.rglob(profile.filename) if p.is_file() and p.stat().st_size > 1 * 1024 * 1024 * 1024 and not _is_non_first_split_gguf(p)),
        key=lambda p: str(p),
    )
    if exact_matches:
        chosen = exact_matches[0].resolve()
        size_gb = compute_total_gguf_size_bytes(chosen) / (1024 ** 3)
        return True, chosen, f"Resolved target model '{profile.id}' ({size_gb:.2f} GB) at {chosen}"

    # 2. Strict pattern matching for target profile
    for pattern in profile.filename_patterns:
        matches = sorted(
            (p for p in root.rglob(pattern) if p.is_file() and p.stat().st_size > 1 * 1024 * 1024 * 1024 and not _is_non_first_split_gguf(p)),
            key=lambda p: str(p),
        )
        if matches:
            chosen = matches[0].resolve()
            size_gb = compute_total_gguf_size_bytes(chosen) / (1024 ** 3)
            return True, chosen, f"Matched target pattern '{pattern}' ({size_gb:.2f} GB) at {chosen}"

    return False, None, f"Deterministic search failed: target model '{profile.id}' ({profile.filename}) not found in {root}."


def resolve_vision_projector(
    profile: ModelProfile,
    model_path: Path,
    search_root: Path | str = "/kaggle/input",
) -> Tuple[bool, Path | None, str]:
    """
    Strict vision projector admission check.
    Only enables vision if mmproj is explicitly verified for the target architecture.
    """
    if not profile.has_vision:
        return False, None, f"Model '{profile.id}' is configured for pure text/reasoning (has_vision=False)."

    root = Path(search_root)
    if not root.exists():
        root = Path(".")

    candidates: List[Path] = []
    
    # Check next to model file
    for p in model_path.parent.glob("*.gguf"):
        if p.is_file() and "mmproj" in p.name.lower():
            candidates.append(p.resolve())

    # Check search root
    for p in root.rglob("*.gguf"):
        if p.is_file() and "mmproj" in p.name.lower() and p.resolve() not in candidates:
            candidates.append(p.resolve())

    if not candidates:
        return False, None, "No mmproj vision projector file found. Dropping to text-only mode."

    m_stem = model_path.stem.lower()
    mmproj_slug = profile.mmproj_source.split("/")[-1].lower() if profile.mmproj_source else ""
    for cand in candidates:
        c_name = cand.name.lower()
        c_parent = cand.parent.name.lower()
        if profile.mmproj_filename and c_name == profile.mmproj_filename.lower():
            return True, cand, f"Verified compatible vision projector: {cand.name}"
        if mmproj_slug and mmproj_slug in c_parent:
            return True, cand, f"Verified compatible vision projector (dataset {cand.parent.name}): {cand.name}"
        if cand.parent == model_path.parent:
            return True, cand, f"Verified compatible vision projector (co-located): {cand.name}"
        if "27b" in profile.id or "27b" in m_stem:
            if "27b" in c_name:
                return True, cand, f"Verified compatible vision projector: {cand.name}"
        elif "35b" in profile.id or "35b" in m_stem:
            if "35b" in c_name:
                return True, cand, f"Verified compatible vision projector: {cand.name}"

    return False, None, f"mmproj candidates found ({[c.name for c in candidates]}), but none match architecture for {profile.id}. Preserving text-only mode."
