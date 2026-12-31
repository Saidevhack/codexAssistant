"""Application configuration loaded from environment variables / `.env`.

Provides a strongly-typed immutable `Settings` dataclass so the rest of the
proxy never reads `os.environ` directly. Required variables must exist in
`.env` or the process environment; no silent fallback defaults are used.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Immutable proxy configuration values."""

    upstream_base_url: str
    upstream_api_key: str
    proxy_host: str
    proxy_port: int
    upstream_timeout_seconds: float

    @property
    def has_upstream_api_key(self) -> bool:
        """Return True when a non-empty upstream API key is configured."""
        return bool(self.upstream_api_key.strip())


def _require_env(name: str, *, allow_empty: bool = False) -> str:
    """Read an environment variable or raise `ValueError` if it is missing."""
    value = os.getenv(name)
    if value is None:
        raise ValueError(f"Missing required environment variable: {name}")
    stripped = value.strip()
    if not allow_empty and not stripped:
        raise ValueError(f"Environment variable cannot be empty: {name}")
    return stripped


def load_settings() -> Settings:
    """Load `.env` (if present) and construct a `Settings` instance.

    Values already present in the process environment take precedence over `.env`.
    """
    load_dotenv(override=False)

    return Settings(
        upstream_base_url=_require_env("UPSTREAM_BASE_URL").rstrip("/"),
        upstream_api_key=_require_env("UPSTREAM_API_KEY", allow_empty=True),
        proxy_host=_require_env("PROXY_HOST"),
        proxy_port=int(_require_env("PROXY_PORT")),
        upstream_timeout_seconds=float(_require_env("UPSTREAM_TIMEOUT_SECONDS")),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached `Settings` singleton for the current process."""
    return load_settings()
