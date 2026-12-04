import json
from codex.proxy.handler import sanitize_upstream_request


def test_plan_mode_developer_instruction_appends_dynamic_tail():
    plan_text = (
        "# Plan Mode (Conversational)\n\n"
        "You work in 3 phases, and you should *chat your way* to a great plan before finalizing it.\n\n"
        "## Mode rules (strict)\n\n"
        "You are in **Plan Mode** until a developer message explicitly ends it.\n"
        "Wrap it in a `<proposed_plan>` block."
    )
    req = {
        "model": "qwen36-35b",
        "input": [
            {
                "type": "message",
                "role": "developer",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"<collaboration_mode>{plan_text}</collaboration_mode>",
                    }
                ],
            },
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Plan refactor"}]},
        ],
    }

    out_bytes = sanitize_upstream_request(
        req_json=req,
        path="/v1/responses",
        think_tag="<|think_high|>",
        guidance="Think carefully",
        thinking_on=True,
        effort="high",
        active_model="qwen36-35b",
    )
    out = json.loads(out_bytes.decode("utf-8"))
    instr = out["instructions"]
    assert "# Plan Mode (Conversational)" in instr
    assert "<proposed_plan>" in instr


def test_default_mode_keeps_static_instructions_prefix_for_kv_cache():
    req_default = {
        "model": "qwen36-35b",
        "input": [
            {
                "type": "message",
                "role": "developer",
                "content": [
                    {
                        "type": "input_text",
                        "text": "<collaboration_mode># Collaboration Mode: Default\n\nYou are now in Default mode.\n</collaboration_mode>",
                    }
                ],
            },
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]},
        ],
    }
    req_plain = {
        "model": "qwen36-35b",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]},
        ],
    }

    out_default = json.loads(
        sanitize_upstream_request(
            req_json=req_default,
            path="/v1/responses",
            think_tag="<|think_high|>",
            guidance="Think carefully",
            thinking_on=True,
            effort="high",
            active_model="qwen36-35b",
        ).decode("utf-8")
    )
    out_plain = json.loads(
        sanitize_upstream_request(
            req_json=req_plain,
            path="/v1/responses",
            think_tag="<|think_high|>",
            guidance="Think carefully",
            thinking_on=True,
            effort="high",
            active_model="qwen36-35b",
        ).decode("utf-8")
    )
    assert out_default["instructions"] == out_plain["instructions"]
    assert "# Plan Mode (Conversational)" not in out_default["instructions"]


def test_switching_back_from_plan_to_default_clears_plan_tail():
    req = {
        "model": "qwen36-35b",
        "input": [
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "<collaboration_mode># Plan Mode (Conversational)\nYou are in **Plan Mode** until a developer message explicitly ends it.\n</collaboration_mode>"}],
            },
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Plan it"}]},
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "<collaboration_mode># Collaboration Mode: Default\nYou are now in Default mode.\n</collaboration_mode>"}],
            },
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Implement it"}]},
        ],
    }
    out = json.loads(
        sanitize_upstream_request(
            req_json=req,
            path="/v1/responses",
            think_tag="<|think_high|>",
            guidance="Be direct",
            thinking_on=True,
            effort="high",
            active_model="qwen36-35b",
        ).decode("utf-8")
    )
    assert "# Plan Mode (Conversational)" not in out["instructions"]


def test_update_plan_and_request_user_input_discoverable_and_client_native():
    from codex.tools.discovery import search_tools, is_internal_proxy_tool
    from codex.proxy.stream import process_tool_call_item

    res_plan = search_tools("update_plan")
    names_plan = [t.get("name") for t in res_plan["tools"]]
    assert "update_plan" in names_plan

    res_input = search_tools("request_user_input")
    names_input = [t.get("name") for t in res_input["tools"]]
    assert "request_user_input" in names_input

    assert is_internal_proxy_tool("update_plan") is False
    assert is_internal_proxy_tool("request_user_input") is False

    fc_plan = process_tool_call_item({
        "type": "function_call",
        "id": "fc_p1",
        "call_id": "call_p1",
        "name": "update_plan",
        "arguments": json.dumps({"plan": [{"step": "Audit config", "status": "in_progress"}]}),
    })
    assert fc_plan["name"] == "update_plan"
    assert fc_plan.get("namespace") != "collaboration"


def test_sync_config_enables_default_mode_request_user_input_idempotently(tmp_path, monkeypatch):
    from codex.probe import sync_config_with_live_model

    cfg = tmp_path / "config.toml"
    cfg.write_text(
        'model = "gpt-5.5"\nmodel_provider = "assistant-gpu-proxy"\n\n[features]\nmulti_agent_v2 = true\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("CODEX_CONFIG_PATH", str(cfg))

    assert sync_config_with_live_model("qwen36-35b", 65536, "high") is True
    assert sync_config_with_live_model("qwen36-35b", 65536, "high") is True

    text = cfg.read_text(encoding="utf-8")
    assert text.count("default_mode_request_user_input = true") == 1
    assert text.count("[tools.update_plan]") == 1
    assert text.count("[tools.experimental_request_user_input]") == 1


def test_execute_tool_search_tools_returns_exact_schema_dictionary():
    from codex.tools.discovery import execute_tool, search_tools

    py_res = search_tools("exec_command")
    assert "matches" in py_res and "tools" in py_res

    raw_json = execute_tool("search_tools", {"query": "exec_command"})
    assert raw_json is not None
    parsed = json.loads(raw_json)
    assert "matches" not in parsed
    assert parsed == {k: v for k, v in py_res.items() if k != "matches"}


def test_authoritative_instructions_follow_plan_todo_and_non_hardcoded_contracts():
    from codex.config.storage import load_authoritative_instructions

    instr = load_authoritative_instructions()
    # Must define core mode & state tracking mechanisms
    assert "<proposed_plan>" in instr
    assert "update_plan" in instr
    assert "request_user_input" in instr
    assert "search_tools" in instr
    assert "call_tool" in instr
    # Must remove stale/contradictory directives that caused drift
    assert "active_agents > 0" not in instr
    assert "Get-Content -Head 40" not in instr
    assert "git ls-files" not in instr


def test_agents_md_instructions_preserved_while_harness_tags_stripped():
    req = {
        "model": "qwen36-35b",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "<environment_context><cwd>C:\\repo</cwd></environment_context>\n"
                            "# AGENTS.md instructions for C:\\repo\n\n"
                            "<INSTRUCTIONS>\nAlways run pytest -q before finishing.\n</INSTRUCTIONS>"
                        ),
                    }
                ],
            },
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fix bug"}]},
        ],
    }
    out = json.loads(
        sanitize_upstream_request(
            req_json=req,
            path="/v1/responses",
            think_tag="<|think_high|>",
            guidance="Be direct",
            thinking_on=True,
            effort="high",
            active_model="qwen36-35b",
        ).decode("utf-8")
    )
    joined_user = json.dumps(out["input"])
    assert "Always run pytest -q before finishing." in joined_user
    assert "<environment_context>" not in joined_user


def test_process_tool_call_item_strips_stray_xml_brackets_from_tool_name():
    from codex.proxy.stream import process_tool_call_item

    processed = process_tool_call_item({
        "type": "function_call",
        "id": "fc_wf1",
        "call_id": "call_wf1",
        "name": "web_fetch>",
        "arguments": json.dumps({"url": "https://example.com"}),
    })
    assert processed["name"] == "web_fetch"


def test_instructions_include_compaction_and_specialist_contracts():
    from codex.config.storage import load_authoritative_instructions

    instr = load_authoritative_instructions()
    assert "Compaction & Resume Protocol" in instr
    assert "review the latest plan" in instr
    assert "### Specialist Role Output Contracts" in instr
    assert "**Explorer" in instr
    assert "**Researcher" in instr
    assert "**Implementer / Drafter" in instr
    assert "**Verifier / Reviewer" in instr



