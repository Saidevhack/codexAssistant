"""Standalone model-aware admission helpers for a trusted local llama-server.

Call from the authenticated gateway before proxying any chat completion. Never
forward a request when token admission is unavailable or inconclusive.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import time
from typing import Any, Callable, Mapping, Optional
from urllib.request import Request, urlopen


class AdmissionError(Exception):
    """Malformed or context-exceeding client request."""
    status_code = 400
    error_code = 'INVALID_REQUEST'


class ContextExceeded(AdmissionError):
    error_code = 'CONTEXT_LENGTH_EXCEEDED'


class CountingUnavailable(AdmissionError):
    status_code = 503
    error_code = 'TOKEN_COUNT_UNAVAILABLE'


@dataclass(frozen=True)
class AdmissionResult:
    input_tokens: int
    reserved_output_tokens: int
    context_limit: int

    @property
    def remaining_tokens(self) -> int:
        return self.context_limit - self.input_tokens - self.reserved_output_tokens


def get_system_output_cap() -> int:
    """Retrieve system maximum output token limit dynamically from environment without hardcoding."""
    try:
        return int(os.environ.get("RESERVED_OUTPUT_TOKENS", os.environ.get("MAX_TOKENS", 8192)))
    except (ValueError, TypeError):
        return 8192


def effective_output_reserve(
    payload: Mapping[str, Any],
    *,
    default: Optional[int] = None,
    max_allowed: Optional[int] = None,
) -> int:
    """Reserve actual request output capacity; reject unbounded / excessive requests."""
    cap = get_system_output_cap()
    if default is None:
        default = min(4096, cap)
    if max_allowed is None:
        max_allowed = cap

    if 'max_tokens' in payload and 'max_completion_tokens' in payload:
        raise AdmissionError('Specify only one completion limit')
    value = payload.get('max_completion_tokens', payload.get('max_tokens', default))
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= max_allowed:
        raise AdmissionError(f'Completion token limit must be an integer between 1 and {max_allowed}')
    return value


def resolve_slot_context_limit(total_context: int = 64000, parallel_slots: int = 2) -> int:
    """Calculate the physical per-slot token boundary in llama-server."""
    return total_context // max(1, parallel_slots)


def admission_from_count(
    payload: Mapping[str, Any],
    count_response: Mapping[str, Any],
    *,
    context_limit: int = 64000,
    output_cap: Optional[int] = None,
    parallel_slots: int = 1,
) -> AdmissionResult:
    if not isinstance(payload, Mapping) or not isinstance(payload.get('messages'), list):
        raise AdmissionError('Missing chat messages')
    if output_cap is None:
        output_cap = get_system_output_cap()
    output_tokens = effective_output_reserve(payload, max_allowed=output_cap)
    count = count_response.get('input_tokens') if isinstance(count_response, Mapping) else None
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise CountingUnavailable('Upstream returned no valid model-aware input token count')
    
    # Calculate per-slot context boundary: in llama-server, --ctx-size is divided equally across slots
    effective_limit = context_limit // parallel_slots if parallel_slots > 1 else context_limit
    result = AdmissionResult(count, output_tokens, effective_limit)
    if result.remaining_tokens < 0:
        if parallel_slots > 1:
            raise ContextExceeded(f'Input {count} + output reserve {output_tokens} exceeds slot context {effective_limit} (total {context_limit} / {parallel_slots} slots)')
        raise ContextExceeded(f'Input {count} + output reserve {output_tokens} exceeds context {context_limit}')
    return result


def count_using_local_llama_server(
    payload: Mapping[str, Any],
    *,
    url: str = 'http://127.0.0.1:8080/v1/chat/completions/input_tokens',
    timeout: float = 20.0,
    max_chars: Optional[int] = None,
    retries: int = 1,
) -> Mapping[str, Any]:
    """Count the complete request with the same model, template, tools and media.

    URL is a deployment-owned constant, never derived from untrusted client input.
    This helper should run after gateway authentication and body-size validation.
    """
    # Fast-path check: If raw character length already exceeds physical slot ceiling,
    # reject immediately without generating an expensive multi-minute prompt eval in the upstream engine.
    messages = payload.get('messages', []) if isinstance(payload, Mapping) else []
    char_sum = 0
    if isinstance(messages, list):
        for m in messages:
            if isinstance(m, Mapping):
                c = m.get('content', '')
                if isinstance(c, str):
                    char_sum += len(c)
    if max_chars is None:
        try:
            env_cap = os.environ.get('MAX_PROMPT_CHARS')
            if env_cap:
                max_chars = int(env_cap)
            else:
                ctx = int(os.environ.get('MAX_CONTEXT_TOKENS', os.environ.get('CTX_SIZE', 131072)))
                max_chars = max(250000, ctx * 5)
        except (TypeError, ValueError):
            max_chars = 250000
    if char_sum > max_chars:
        raise ContextExceeded(f'Prompt character length ({char_sum:,}) exceeds absolute maximum context ceiling ({max_chars:,}).')

    data = json.dumps(dict(payload), ensure_ascii=False).encode('utf-8')
    attempts = max(0, int(retries)) + 1
    answer = None
    last_exc: Optional[BaseException] = None
    for attempt in range(attempts):
        request = Request(url, data=data, headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise CountingUnavailable(f'Upstream counter returned HTTP {response.status}')
                answer = json.loads(response.read(1024 * 1024))
            break
        except CountingUnavailable as exc:
            last_exc = exc
        except (OSError, TimeoutError, ValueError) as exc:
            last_exc = exc
        if attempt + 1 < attempts:
            time.sleep(0.25)
    else:
        if isinstance(last_exc, CountingUnavailable):
            raise last_exc
        raise CountingUnavailable('Model-aware token counter unavailable') from last_exc

    if not isinstance(answer, dict):
        raise CountingUnavailable('Invalid token counter response')
    return answer


def validate_before_proxy(
    payload: Mapping[str, Any],
    *,
    counter: Callable[[Mapping[str, Any]], Mapping[str, Any]] = count_using_local_llama_server,
    context_limit: int = 64000,
    output_cap: Optional[int] = None,
    parallel_slots: int = 1,
) -> AdmissionResult:
    """Gateway integration hook: call only AFTER authentication and body-size checks."""
    if not isinstance(payload, Mapping) or not isinstance(payload.get('messages'), list):
        raise AdmissionError('Missing chat messages')
    if output_cap is None:
        output_cap = get_system_output_cap()
    effective_output_reserve(payload, max_allowed=output_cap)
    effective_limit = context_limit // parallel_slots if parallel_slots > 1 else context_limit
    dynamic_max_chars = max(250000, effective_limit * 5)
    try:
        if counter is count_using_local_llama_server:
            count_response = count_using_local_llama_server(payload, max_chars=dynamic_max_chars)
        else:
            count_response = counter(payload)
    except AdmissionError:
        raise
    except Exception as exc:
        raise CountingUnavailable('Unable to count request tokens') from exc
    return admission_from_count(
        payload,
        count_response,
        context_limit=context_limit,
        output_cap=output_cap,
        parallel_slots=parallel_slots,
    )
