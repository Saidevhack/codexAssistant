"""Tests for inbound HTTP routes."""

from __future__ import annotations

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import httpx
from fastapi.testclient import TestClient

from main import create_app
from src.config.settings import Settings


def _test_settings() -> Settings:
    """Return sample settings for route unit tests."""
    return Settings(
        upstream_base_url="https://demo.trycloudflare.com",
        upstream_api_key="super-secret-key",
        proxy_host="127.0.0.1",
        proxy_port=8000,
        upstream_timeout_seconds=300.0,
    )


def test_health_endpoint_returns_200_when_upstream_health_ok() -> None:
    """Verify `GET /health` returns 200 when upstream `/health` returns 200."""
    app = create_app(settings=_test_settings())

    with TestClient(app) as client:
        mock_response = httpx.Response(200, json={"status": "ok"})
        mock_get = AsyncMock(return_value=mock_response)
        app.state.http_client.get = mock_get

        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    mock_get.assert_awaited_once_with(
        "https://demo.trycloudflare.com/health",
        headers={"Authorization": "Bearer super-secret-key"},
    )


def test_health_endpoint_returns_503_when_upstream_fails() -> None:
    """Verify `GET /health` returns 503 when upstream `/health` is not 200."""
    app = create_app(settings=_test_settings())

    with TestClient(app) as client:
        mock_response = httpx.Response(502, text="Bad Gateway")
        app.state.http_client.get = AsyncMock(return_value=mock_response)

        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "error"}


def test_models_endpoint_proxies_upstream_response() -> None:
    """Verify `GET /v1/models` forwards to upstream `/v1/models` with auth header."""
    app = create_app(settings=_test_settings())

    with TestClient(app) as client:
        mock_response = httpx.Response(
            200,
            json={"object": "list", "data": [{"id": "muse-glimmer-1.5"}]},
            headers={"content-type": "application/json"},
        )
        mock_get = AsyncMock(return_value=mock_response)
        app.state.http_client.get = mock_get

        response = client.get("/v1/models")

    assert response.status_code == 200
    assert response.json() == {"object": "list", "data": [{"id": "muse-glimmer-1.5"}]}
    mock_get.assert_awaited_once_with(
        "https://demo.trycloudflare.com/v1/models",
        headers={"Authorization": "Bearer super-secret-key"},
    )


def test_responses_endpoint_streams_raw_bytes_with_no_buffer_headers() -> None:
    """Verify `POST /v1/responses` streams SSE bytes untouched with anti-buffer headers."""
    app = create_app(settings=_test_settings())

    class FakeStreamResponse:
        status_code = 200
        headers = {"content-type": "text/event-stream"}

        async def aiter_bytes(self) -> AsyncIterator[bytes]:
            yield b'data: {"type":"response.created"}\n\n'
            yield b'data: {"type":"response.completed"}\n\n'

        async def aclose(self) -> None:
            return None

    with TestClient(app) as client:
        app.state.http_client.send = AsyncMock(return_value=FakeStreamResponse())
        response = client.post(
            "/v1/responses",
            json={"model": "test-model", "input": "hi", "stream": True},
        )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert b"response.created" in response.content
    assert b"response.completed" in response.content


def test_responses_endpoint_propagates_upstream_error_status() -> None:
    """Verify non-200 upstream responses return their real status code and JSON body."""
    app = create_app(settings=_test_settings())

    err_response = httpx.Response(
        401,
        content=b'{"error":{"message":"Unauthorized"}}',
        headers={"content-type": "application/json"},
    )

    with TestClient(app) as client:
        app.state.http_client.send = AsyncMock(return_value=err_response)
        response = client.post(
            "/v1/responses",
            json={"model": "test-model", "input": "hi", "stream": True},
        )

    assert response.status_code == 401
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"error": {"message": "Unauthorized"}}
