"""Inbound FastAPI HTTP routes (driving adapter).

Exposes:
- `GET /health`: Calls upstream `{UPSTREAM_BASE_URL}/health`; returns HTTP 200
  if upstream responds with 200, otherwise HTTP 503.
- `GET /v1/models`: Proxies upstream `{UPSTREAM_BASE_URL}/v1/models` and returns
  the upstream status code and JSON body.
- `POST /v1/responses`: Raw-byte streaming passthrough to upstream
  `/v1/responses` using the shared persistent `httpx.AsyncClient`, with
  per-session action logging under `logs/<session_id>/proxy.log`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import orjson
from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse

from src.config.settings import Settings
from src.domain.apply_patch_stream import ApplyPatchStreamTranslator
from src.domain.tool_normalizer import normalize_tools_with_map
from src.utils.logging import get_logger, log_action, save_payload

router = APIRouter()

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


def _build_headers(settings: Settings) -> dict[str, str]:
    """Build upstream HTTP headers, attaching Bearer auth if configured."""
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if settings.has_upstream_api_key:
        headers["Authorization"] = f"Bearer {settings.upstream_api_key}"
    return headers


def _models_url(settings: Settings) -> str:
    """Resolve the upstream `/v1/models` URL without duplicating `/v1`."""
    base = settings.upstream_base_url.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/models"
    return f"{base}/v1/models"


def _responses_url(settings: Settings) -> str:
    """Resolve the upstream `/v1/responses` URL without duplicating `/v1`."""
    base = settings.upstream_base_url.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/responses"
    return f"{base}/v1/responses"


_TERMINAL_EVENTS = (
    '"response.completed"',
    '"response.incomplete"',
    '"response.failed"',
)


def _is_terminal_event_line(stripped: str) -> bool:
    """Return True if an SSE `data:` line is a terminal Responses event."""
    return stripped.startswith("data:") and any(ev in stripped for ev in _TERMINAL_EVENTS)


_TITLE_PROMPT_PREFIXES = (
    "generate a concise, single-line task title",
    "you are a helpful assistant. you will be presented with a user prompt, and your job is to provide a short title",
)


def _is_title_request(payload: dict[str, object] | None) -> bool:
    """Return True if a user `input_text` message starts with a Codex title prompt."""
    if not isinstance(payload, dict):
        return False
    raw_input = payload.get("input")
    if not isinstance(raw_input, list):
        return False
    for item in raw_input:
        if not isinstance(item, dict):
            continue
        if item.get("type") != "message" or item.get("role") != "user":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "input_text":
                continue
            text = part.get("text")
            if isinstance(text, str) and text.lstrip().lower().startswith(
                _TITLE_PROMPT_PREFIXES
            ):
                return True
    return False


def _extract_session_id(request: Request, body: bytes) -> str | None:
    """Extract Codex's session ID from header `session-id` or body `prompt_cache_key`."""
    payload: dict[str, object] | None = None
    if body:
        try:
            parsed = orjson.loads(body)
            if isinstance(parsed, dict):
                payload = parsed
        except orjson.JSONDecodeError:
            payload = None

    header_id = request.headers.get("session-id")
    session_id: str | None = header_id
    if not session_id and payload is not None:
        key = payload.get("prompt_cache_key")
        session_id = str(key) if key else None

    if session_id and _is_title_request(payload):
        return f"title_{session_id}"
    return session_id


async def fetch_upstream_model_info(
    client: httpx.AsyncClient,
    settings: Settings,
) -> dict[str, str | int | None] | None:
    """Fetch active model ID and context window sizes from upstream `/v1/models`.

    Returns `None` if upstream is unreachable or returns a non-200 response.
    """
    headers: dict[str, str] = {}
    if settings.has_upstream_api_key:
        headers["Authorization"] = f"Bearer {settings.upstream_api_key}"

    try:
        upstream_response = await client.get(_models_url(settings), headers=headers)
    except httpx.HTTPError:
        return None

    if upstream_response.status_code != 200:
        return None

    try:
        payload = orjson.loads(upstream_response.content)
    except orjson.JSONDecodeError:
        return None

    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        return None

    first = data[0]
    meta = first.get("meta") if isinstance(first.get("meta"), dict) else {}
    return {
        "model_id": first.get("id"),
        "n_ctx": meta.get("n_ctx"),
        "n_ctx_train": meta.get("n_ctx_train"),
    }


async def check_upstream_health(client: httpx.AsyncClient, settings: Settings) -> bool:
    """Return True if upstream `{UPSTREAM_BASE_URL}/health` responds with HTTP 200."""
    headers: dict[str, str] = {}
    if settings.has_upstream_api_key:
        headers["Authorization"] = f"Bearer {settings.upstream_api_key}"

    try:
        upstream_response = await client.get(
            f"{settings.upstream_base_url}/health",
            headers=headers,
        )
    except httpx.HTTPError:
        return False

    return upstream_response.status_code == 200


@router.get("/health", summary="Proxy and upstream health check")
async def health_check(request: Request, response: Response) -> dict[str, str]:
    """Check upstream `/health` availability and return HTTP 200 only if it returns 200."""
    logger = get_logger("proxy")
    is_healthy = await check_upstream_health(
        request.app.state.http_client,
        request.app.state.settings,
    )
    log_action(logger, "HEALTH_CHECK", status="ok" if is_healthy else "error")
    if is_healthy:
        return {"status": "ok"}

    response.status_code = 503
    return {"status": "error"}


@router.get("/v1/models", summary="List available models from upstream")
async def proxy_models(request: Request) -> Response:
    """Forward GET /v1/models to upstream and return its status code and body."""
    settings: Settings = request.app.state.settings
    client: httpx.AsyncClient = request.app.state.http_client
    target_url = _models_url(settings)
    headers: dict[str, str] = {}
    if settings.has_upstream_api_key:
        headers["Authorization"] = f"Bearer {settings.upstream_api_key}"

    logger = get_logger("proxy")
    try:
        upstream_response = await client.get(target_url, headers=headers)
    except httpx.HTTPError as exc:
        log_action(logger, "UPSTREAM_MODELS_ERROR", error=repr(exc))
        return Response(
            content=b'{"error":{"message":"Upstream connection failed"}}',
            status_code=502,
            media_type="application/json",
        )

    log_action(
        logger,
        "MODELS_REQUEST",
        target_url=target_url,
        status_code=upstream_response.status_code,
    )
    return Response(
        content=upstream_response.content,
        status_code=upstream_response.status_code,
        media_type=upstream_response.headers.get("content-type", "application/json"),
    )


@router.post("/v1/responses", summary="Stream passthrough to upstream /v1/responses")
async def proxy_responses(request: Request) -> Response:
    """Forward POST /v1/responses raw bytes to upstream and stream bytes back untouched.

    Checks upstream status before starting the SSE stream so 4xx/5xx responses
    propagate with their real HTTP status code and JSON body.
    """
    settings: Settings = request.app.state.settings
    client: httpx.AsyncClient = request.app.state.http_client
    body = await request.body()
    headers = _build_headers(settings)
    target_url = _responses_url(settings)

    session_id = _extract_session_id(request, body)
    logger = get_logger("proxy", session_id=session_id)
    req_file = save_payload(session_id, "request", body)
    log_action(
        logger,
        "REQUEST_RECEIVED",
        target_url=target_url,
        bytes=len(body),
        file=req_file,
    )

    upstream_body, namespace_map = normalize_tools_with_map(body)

    upstream_request = client.build_request(
        "POST",
        target_url,
        content=upstream_body,
        headers=headers,
    )

    try:
        upstream_response = await client.send(upstream_request, stream=True)
    except httpx.HTTPError as exc:
        log_action(logger, "UPSTREAM_CONNECTION_ERROR", error=repr(exc))
        return Response(
            content=b'{"error":{"message":"Upstream connection failed"}}',
            status_code=502,
            media_type="application/json",
        )

    if upstream_response.status_code >= 400:
        err_body = await upstream_response.aread()
        await upstream_response.aclose()
        err_file = save_payload(session_id, "error", err_body)
        log_action(
            logger,
            "UPSTREAM_ERROR",
            status_code=upstream_response.status_code,
            file=err_file,
        )
        return Response(
            content=err_body,
            status_code=upstream_response.status_code,
            media_type=upstream_response.headers.get("content-type", "application/json"),
        )

    async def stream_upstream() -> AsyncIterator[bytes]:
        # Always close the upstream stream on completion or client disconnect (Ctrl+C).
        bytes_sent = 0
        pending = ""
        completed_payload: bytes | None = None
        translator = ApplyPatchStreamTranslator(namespace_map=namespace_map)
        try:
            async for chunk in upstream_response.aiter_bytes():
                out_chunk = translator.feed(chunk)
                if out_chunk:
                    bytes_sent += len(out_chunk)
                    yield out_chunk
                    pending += out_chunk.decode("utf-8", errors="replace")
                    lines = pending.split("\n")
                    pending = lines.pop()
                    for line in lines:
                        stripped = line.strip()
                        if _is_terminal_event_line(stripped):
                            completed_payload = stripped[5:].strip().encode("utf-8")
            tail = translator.flush()
            if tail:
                bytes_sent += len(tail)
                yield tail
                pending += tail.decode("utf-8", errors="replace")
            for line in pending.split("\n"):
                stripped = line.strip()
                if _is_terminal_event_line(stripped):
                    completed_payload = stripped[5:].strip().encode("utf-8")
        finally:
            await upstream_response.aclose()
            resp_file = (
                save_payload(session_id, "response", completed_payload)
                if completed_payload
                else None
            )
            log_action(
                logger,
                "STREAM_COMPLETED",
                status_code=upstream_response.status_code,
                bytes_sent=bytes_sent,
                file=resp_file,
            )

    return StreamingResponse(
        stream_upstream(),
        status_code=upstream_response.status_code,
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@router.post("/v1/chat/completions", summary="Stream passthrough to upstream /v1/chat/completions")
async def proxy_chat_completions(request: Request) -> Response:
    """Forward POST /v1/chat/completions raw bytes to upstream and stream bytes back."""
    settings: Settings = request.app.state.settings
    client: httpx.AsyncClient = request.app.state.http_client
    body = await request.body()
    headers = _build_headers(settings)
    base = settings.upstream_base_url.rstrip("/")
    target_url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"

    session_id = _extract_session_id(request, body)
    logger = get_logger("proxy", session_id=session_id)
    req_file = save_payload(session_id, "request", body)
    log_action(logger, "CHAT_COMPLETIONS_RECEIVED", target_url=target_url, bytes=len(body), file=req_file)

    upstream_request = client.build_request("POST", target_url, content=body, headers=headers)
    try:
        upstream_response = await client.send(upstream_request, stream=True)
    except httpx.HTTPError as exc:
        log_action(logger, "UPSTREAM_CHAT_ERROR", error=repr(exc))
        return Response(
            content=b'{"error":{"message":"Upstream connection failed"}}',
            status_code=502,
            media_type="application/json",
        )

    if upstream_response.status_code >= 400:
        err_body = await upstream_response.aread()
        await upstream_response.aclose()
        return Response(
            content=err_body,
            status_code=upstream_response.status_code,
            media_type=upstream_response.headers.get("content-type", "application/json"),
        )

    async def stream_chat() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream_response.aiter_bytes():
                yield chunk
        finally:
            await upstream_response.aclose()

    return StreamingResponse(
        stream_chat(),
        status_code=upstream_response.status_code,
        media_type=upstream_response.headers.get("content-type", "text/event-stream"),
        headers=_SSE_HEADERS,
    )
