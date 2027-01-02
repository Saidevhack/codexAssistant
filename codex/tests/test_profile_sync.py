"""Tests for syncing the active upstream model ID to the isolated Codex profile."""

from __future__ import annotations

from pathlib import Path

from src.config.profile_sync import sync_codex_profile_model


def test_sync_codex_profile_model_updates_when_different(tmp_path: Path) -> None:
    """Verify `model` line is updated when it differs from upstream."""
    cfg = tmp_path / "config.toml"
    cfg.write_text('model = "old-model"\nmodel_provider = "kaggle_llama_proxy"\n', encoding="utf-8")

    result = sync_codex_profile_model("muse-glimmer-1.5", profile_path=cfg)

    assert result == "updated"
    assert 'model = "muse-glimmer-1.5"' in cfg.read_text(encoding="utf-8")


def test_sync_codex_profile_model_skips_when_matching(tmp_path: Path) -> None:
    """Verify `model` line is left untouched when it already matches."""
    cfg = tmp_path / "config.toml"
    original = 'model = "muse-glimmer-1.5"\nmodel_provider = "kaggle_llama_proxy"\n'
    cfg.write_text(original, encoding="utf-8")

    result = sync_codex_profile_model("muse-glimmer-1.5", profile_path=cfg)

    assert result == "unchanged"
    assert cfg.read_text(encoding="utf-8") == original

