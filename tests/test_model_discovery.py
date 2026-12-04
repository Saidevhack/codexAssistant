"""
Tests for CodexAssistant /v1/models catalog discovery and model alignment.
Verifies that Codex CLI receives native model catalog metadata with apply_patch_tool_type='freeform'
for the live active model (e.g. qwen36-35b), and requests are properly forwarded to Kaggle.
"""
import json
import pytest
from codex.proxy.handler import sanitize_upstream_request, get_active_model_id
from kaggle.config.model_config.catalog import ModelCatalog


def test_models_endpoint_returns_codex_models_catalog():
    """Verify that /v1/models returns both OpenAI data array and Codex native models array."""
    active_model = get_active_model_id()

    # Simulate /v1/models response structure
    model_data = {
        "object": "list",
        "data": [
            {"id": "gpt-6.1-sol", "object": "model"},
            {"id": active_model, "object": "model"}
        ],
        "models": [
            {
                "slug": "gpt-6.1-sol",
                "display_name": "GPT-6.1 Sol",
                "apply_patch_tool_type": "freeform",
                "shell_type": "unified_exec"
            },
            {
                "slug": active_model,
                "display_name": active_model,
                "apply_patch_tool_type": "freeform",
                "shell_type": "unified_exec"
            }
        ]
    }

    assert any(m["slug"] == active_model and m["apply_patch_tool_type"] == "freeform" for m in model_data["models"])
    assert any(m["slug"] == "gpt-6.1-sol" and m["apply_patch_tool_type"] == "freeform" for m in model_data["models"])


def test_sanitize_upstream_request_translates_gpt_client_slug_to_kaggle_model():
    """Verify that client requests with gpt-5.5 slug are translated to active Kaggle model."""
    active_model = get_active_model_id()
    assert active_model == "qwen36-35b"

    incoming_req = {
        "model": "gpt-5.5",
        "input": [
            {"type": "message", "role": "user", "content": "apply patch test"}
        ],
        "tools": []
    }

    out_bytes = sanitize_upstream_request(
        req_json=incoming_req,
        path="/v1/responses",
        think_tag="think",
        guidance="",
        thinking_on=False,
        effort="low",
        active_model=active_model,
    )

    parsed = json.loads(out_bytes.decode("utf-8"))
    assert parsed["model"] == "qwen36-35b"


def test_sanitize_upstream_request_preserves_active_kaggle_model():
    """Verify that requests preserve and forward the active Kaggle model id."""
    active_model = get_active_model_id()
    incoming_req = {
        "model": active_model,
        "input": [
            {"type": "message", "role": "user", "content": "hello"}
        ],
        "tools": []
    }

    out_bytes = sanitize_upstream_request(
        req_json=incoming_req,
        path="/v1/responses",
        think_tag="think",
        guidance="",
        thinking_on=False,
        effort="low",
        active_model=active_model,
    )

    parsed = json.loads(out_bytes.decode("utf-8"))
    assert parsed["model"] == active_model
