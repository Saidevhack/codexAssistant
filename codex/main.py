"""FastAPI entrypoint for the Codex -> Kaggle llama-server thin proxy.

Manages a single app-scoped persistent `httpx.AsyncClient` via FastAPI
`lifespan` so connections are pooled and never closed prematurely during
streaming responses.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
import uvicorn
from fastapi import FastAPI

from src.adapters.inbound.routes import (
    check_upstream_health,
    fetch_upstream_model_info,
    router as proxy_router,
)
from src.config.profile_sync import sync_codex_profile_model
from src.config.settings import Settings, get_settings
from src.utils.logging import get_logger, log_action


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create the FastAPI application instance with loaded settings."""
    # Allow passing custom Settings in tests without touching the real `.env` file.
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Initialize and cleanly close the shared persistent `httpx.AsyncClient`."""
        startup_logger = get_logger("proxy")
        app.state.http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(resolved_settings.upstream_timeout_seconds)
        )
        is_healthy = await check_upstream_health(app.state.http_client, resolved_settings)
        status_label = "OK (200)" if is_healthy else "FAILED (upstream unavailable)"
        log_action(
            startup_logger,
            "STARTUP_HEALTH_CHECK",
            upstream=resolved_settings.upstream_base_url,
            status=status_label,
        )
        model_info = None
        if is_healthy:
            model_info = await fetch_upstream_model_info(
                app.state.http_client,
                resolved_settings,
            )
        app.state.model_info = model_info
        if model_info:
            log_action(
                startup_logger,
                "STARTUP_MODEL_INFO",
                model_id=model_info.get("model_id"),
                n_ctx=model_info.get("n_ctx"),
                n_ctx_train=model_info.get("n_ctx_train"),
            )
            model_id = model_info.get("model_id")
            if isinstance(model_id, str) and model_id:
                sync_status = sync_codex_profile_model(model_id)
                log_action(
                    startup_logger,
                    "STARTUP_PROFILE_SYNC",
                    model_id=model_id,
                    status=sync_status,
                )
        try:
            yield
        finally:
            await app.state.http_client.aclose()
            log_action(startup_logger, "SHUTDOWN")

    app = FastAPI(
        title="Codex Llama Proxy",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.include_router(proxy_router)
    return app


app = create_app()


if __name__ == "__main__":
    cfg = app.state.settings
    uvicorn.run(
        "main:app",
        host=cfg.proxy_host,
        port=cfg.proxy_port,
        reload=False,
    )
