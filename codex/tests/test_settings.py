"""Unit tests for `src.config.settings` and `main.create_app` settings injection."""

from __future__ import annotations

from main import create_app
from src.config.settings import Settings, load_settings


def test_load_settings_from_env(monkeypatch) -> None:
    """Ensure `load_settings` reads values from environment variables cleanly."""
    monkeypatch.setenv("UPSTREAM_BASE_URL", "https://demo.trycloudflare.com/")
    monkeypatch.setenv("UPSTREAM_API_KEY", "test-api-key")
    monkeypatch.setenv("PROXY_HOST", "0.0.0.0")
    monkeypatch.setenv("PROXY_PORT", "9000")
    monkeypatch.setenv("UPSTREAM_TIMEOUT_SECONDS", "120")

    settings = load_settings()

    assert settings.upstream_base_url == "https://demo.trycloudflare.com"
    assert settings.upstream_api_key == "test-api-key"
    assert settings.has_upstream_api_key is True
    assert settings.proxy_host == "0.0.0.0"
    assert settings.proxy_port == 9000
    assert settings.upstream_timeout_seconds == 120.0


def test_create_app_accepts_custom_settings() -> None:
    """Verify `create_app` uses injected `Settings` without reading `.env`."""
    custom_settings = Settings(
        upstream_base_url="https://custom.trycloudflare.com",
        upstream_api_key="",
        proxy_host="127.0.0.1",
        proxy_port=8123,
        upstream_timeout_seconds=60.0,
    )

    app = create_app(settings=custom_settings)

    assert app.state.settings is custom_settings
    assert app.state.settings.has_upstream_api_key is False

