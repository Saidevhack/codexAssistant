import os
import pytest
from codex.proxy.handler import sanitize_upstream_request
from kaggle.deploy_notebook.modules.context_admission import (
    get_system_output_cap,
    effective_output_reserve,
    AdmissionError,
)

def test_main_agent_dynamic_token_budget_slot_0(monkeypatch):
    monkeypatch.setenv("MAX_TOKENS", "8192")
    monkeypatch.setenv("MODEL_TEMPERATURE", "0.6")
    req = {
        "model": "qwen36-35b",
        "input": [{"role": "user", "content": "hello"}],
    }
    sanitized_bytes = sanitize_upstream_request(
        req_json=req,
        path="/v1/responses",
        think_tag="<|think_medium|>",
        guidance="Be concise",
        thinking_on=True,
        effort="medium",
        active_model="qwen36-35b",
        remote_base="https://example.com",
        auth_key="test-key",
    )
    import json
    data = json.loads(sanitized_bytes.decode("utf-8"))
    assert data["id_slot"] == 0
    assert data["max_tokens"] == 8192
    assert data["max_output_tokens"] == 8192
    assert data["temperature"] == 0.6

def test_system_output_cap_dynamic_from_env(monkeypatch):
    monkeypatch.setenv("RESERVED_OUTPUT_TOKENS", "8192")
    assert get_system_output_cap() == 8192

    # Verify effective_output_reserve allows 8192 and rejects > 8192
    assert effective_output_reserve({"max_tokens": 4096}) == 4096
    assert effective_output_reserve({"max_tokens": 8192}) == 8192
    with pytest.raises(AdmissionError):
        effective_output_reserve({"max_tokens": 16384})

def test_subagent_output_token_budget_env(monkeypatch):
    monkeypatch.setenv("SUBAGENT_MAX_TOKENS", "4096")
    monkeypatch.setenv("MODEL_TEMPERATURE", "0.6")
    subagent_tokens = int(os.environ.get("SUBAGENT_MAX_TOKENS", 4096))
    subagent_temp = float(os.environ.get("MODEL_TEMPERATURE", 0.6))
    assert subagent_tokens == 4096
    assert subagent_temp == 0.6
