from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def test_universal_proxy_commands_and_paths():
    from codex.universal_proxy import (
        DEFAULT_UNIVERSAL_PROXY_PORT,
        build_preset_add_command,
        build_serve_command,
        get_universal_proxy_bin,
    )

    assert DEFAULT_UNIVERSAL_PROXY_PORT == 11436
    bin_path = get_universal_proxy_bin()
    assert bin_path.exists()
    assert bin_path.name == "codex-universal-proxy"

    preset_cmd = build_preset_add_command(
        endpoint="https://example.trycloudflare.com",
        api_key="sk-test",
        model_id="qwen2.5-coder",
        node_bin="node",
        proxy_bin=bin_path,
    )
    assert preset_cmd[0] == "node"
    assert str(bin_path) == preset_cmd[1]
    assert "preset" in preset_cmd
    assert "add" in preset_cmd
    assert "kaggle" in preset_cmd
    assert "--adaptor" in preset_cmd
    assert "chat-completion" in preset_cmd
    assert "https://example.trycloudflare.com/v1" in preset_cmd
    assert "qwen2.5-coder,gpt-5.5" in preset_cmd
    assert "qwen2.5-coder" in preset_cmd
    assert "sk-test" in preset_cmd

    serve_cmd = build_serve_command(
        preset_name="kaggle",
        node_bin="node",
        proxy_bin=bin_path,
    )
    assert serve_cmd == ["node", str(bin_path), "serve", "--preset", "kaggle", "--replace"]

    empty_model_cmd = build_preset_add_command(
        endpoint="https://example.trycloudflare.com/",
        api_key="sk-test",
        model_id="",
        node_bin="node",
        proxy_bin=bin_path,
    )
    assert "gpt-5.5" in empty_model_cmd


def test_completion_adaptor_clamps_max_tokens():
    import subprocess
    from codex.universal_proxy import get_universal_proxy_dir

    adaptor_path = get_universal_proxy_dir() / "adaptor" / "completion-api-adaptor.js"
    script = (
        f"const m = require({str(adaptor_path)!r});"
        "const fn = m.buildChatBody;"
        "if (typeof fn !== 'function') { process.exit(2); }"
        "const out = fn({ model: 'x', input: 'hi', max_output_tokens: 32768 }, { maxTokens: 8192, defaultModel: 'x' });"
        "if (out.max_tokens !== 8192) { console.error('got', out.max_tokens); process.exit(1); }"
    )
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"



def test_completion_adaptor_requests_and_maps_usage():
    import subprocess
    from codex.universal_proxy import get_universal_proxy_dir

    adaptor_path = get_universal_proxy_dir() / "adaptor" / "completion-api-adaptor.js"
    script = (
        f"const m = require({str(adaptor_path)!r});"
        "const chatBody = m.buildChatBody({ model: 'x', input: 'hi' }, { maxTokens: 8192, defaultModel: 'x' }, true);"
        "if (!chatBody.stream_options || chatBody.stream_options.include_usage !== true) {"
        "  console.error('missing stream_options', chatBody); process.exit(1);"
        "}"
        "const resp = m.completionToResponse({ choices: [{ message: { content: 'ok' } }], usage: { prompt_tokens: 120, completion_tokens: 30, total_tokens: 150 } }, 'x');"
        "if (!resp.usage || resp.usage.input_tokens !== 120 || resp.usage.output_tokens !== 30 || resp.usage.total_tokens !== 150) {"
        "  console.error('bad usage', resp.usage); process.exit(2);"
        "}"
    )
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"



def test_start_universal_proxy_sets_max_tokens_env(tmp_path):
    from codex.universal_proxy import start_universal_proxy

    captured_envs = []
    mock_proc = MagicMock()
    mock_proc.poll.return_value = None

    def fake_run(cmd, env=None, **kwargs):
        captured_envs.append(dict(env or {}))
        return MagicMock(returncode=0)

    def fake_popen(cmd, env=None, **kwargs):
        captured_envs.append(dict(env or {}))
        return mock_proc

    with patch("codex.universal_proxy.get_tunnel_endpoint", return_value="https://example.trycloudflare.com"), \
         patch("codex.universal_proxy.get_worker_auth_key", return_value="sk-test"), \
         patch("codex.universal_proxy.find_node_binary", return_value="node"), \
         patch("codex.universal_proxy.subprocess.run", side_effect=fake_run), \
         patch("codex.universal_proxy.subprocess.Popen", side_effect=fake_popen), \
         patch("codex.universal_proxy._wait_for_port", return_value=True):
        start_universal_proxy(port=11436, model_id="qwen36-35b", codex_home=str(tmp_path))

    assert captured_envs[-1]["CHAT_COMPLETION_MAX_TOKENS"] == "8192"
    assert captured_envs[-1]["CHAT_COMPLETION_REQUEST_TIMEOUT_MS"] == "300000"
    assert captured_envs[-1]["CHAT_COMPLETION_AUTO_CONTINUE_TURNS"] == "0"
    assert captured_envs[-1]["PROXY_MAX_STREAM_LOOPS"] == "20"


def test_completion_adaptor_preserves_reasoning_content_on_tool_calls():
    import subprocess
    from codex.universal_proxy import get_universal_proxy_dir

    adaptor_path = get_universal_proxy_dir() / "adaptor" / "completion-api-adaptor.js"
    script = (
        f"const m = require({str(adaptor_path)!r});"
        "const msgs = m.responsesInputToChatMessages({ input: ["
        "  { role: 'user', content: 'hi' },"
        "  { type: 'reasoning', summary: [{ type: 'summary_text', text: 'step 1 think' }] },"
        "  { type: 'function_call', call_id: 'c1', name: 'tool_a', arguments: '{}' },"
        "  { type: 'function_call_output', call_id: 'c1', output: 'ok' }"
        "] });"
        "const asst = msgs.find(x => x.role === 'assistant' && Array.isArray(x.tool_calls));"
        "if (!asst || asst.reasoning_content !== 'step 1 think') {"
        "  console.error('msgs=', JSON.stringify(msgs)); process.exit(1);"
        "}"
    )
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"



def test_completion_adaptor_requests_and_maps_usage():
    import subprocess
    from codex.universal_proxy import get_universal_proxy_dir

    adaptor_path = get_universal_proxy_dir() / "adaptor" / "completion-api-adaptor.js"
    script = (
        f"const m = require({str(adaptor_path)!r});"
        "const chatBody = m.buildChatBody({ model: 'x', input: 'hi' }, { maxTokens: 8192, defaultModel: 'x' }, true);"
        "if (!chatBody.stream_options || chatBody.stream_options.include_usage !== true) {"
        "  console.error('missing stream_options', chatBody); process.exit(1);"
        "}"
        "const resp = m.completionToResponse({ choices: [{ message: { content: 'ok' } }], usage: { prompt_tokens: 120, completion_tokens: 30, total_tokens: 150 } }, 'x');"
        "if (!resp.usage || resp.usage.input_tokens !== 120 || resp.usage.output_tokens !== 30 || resp.usage.total_tokens !== 150) {"
        "  console.error('bad usage', resp.usage); process.exit(2);"
        "}"
    )
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"



def test_proxy_drops_orphan_web_search_call_marker():
    import subprocess
    from codex.universal_proxy import get_universal_proxy_dir

    proxy_path = get_universal_proxy_dir() / "src" / "proxy.js"
    adaptor_path = get_universal_proxy_dir() / "adaptor" / "completion-api-adaptor.js"
    script = (
        f"const p = require({str(proxy_path)!r});"
        f"const a = require({str(adaptor_path)!r});"
        "const out = p.translateInputItem({ type: 'web_search_call', status: 'completed', action: { type: 'search', query: 'news' } });"
        "if (!out || out.type !== 'message' || out.role !== 'assistant') { console.error('bad out=', JSON.stringify(out)); process.exit(1); }"
        "const chatMsgs = a.responsesInputToChatMessages({ input: [out, { role: 'user', content: 'next' }] });"
        "if (!chatMsgs[0] || String(chatMsgs[0].content).startsWith('[web_search_call]')) { console.error('raw marker leaked=', chatMsgs); process.exit(2); }"
    )
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"



def test_completion_adaptor_requests_and_maps_usage():
    import subprocess
    from codex.universal_proxy import get_universal_proxy_dir

    adaptor_path = get_universal_proxy_dir() / "adaptor" / "completion-api-adaptor.js"
    script = (
        f"const m = require({str(adaptor_path)!r});"
        "const chatBody = m.buildChatBody({ model: 'x', input: 'hi' }, { maxTokens: 8192, defaultModel: 'x' }, true);"
        "if (!chatBody.stream_options || chatBody.stream_options.include_usage !== true) {"
        "  console.error('missing stream_options', chatBody); process.exit(1);"
        "}"
        "const resp = m.completionToResponse({ choices: [{ message: { content: 'ok' } }], usage: { prompt_tokens: 120, completion_tokens: 30, total_tokens: 150 } }, 'x');"
        "if (!resp.usage || resp.usage.input_tokens !== 120 || resp.usage.output_tokens !== 30 || resp.usage.total_tokens !== 150) {"
        "  console.error('bad usage', resp.usage); process.exit(2);"
        "}"
    )
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"



def test_runner_uses_universal_proxy_when_flag_passed(tmp_path):
    import codex.runner as runner

    mock_proc = MagicMock()
    mock_proc.poll.return_value = None

    with patch("codex.runner.cleanup_stale_daemons"), \
         patch("codex.runner.run_launch_probe"), \
         patch("codex.runner.get_active_model_id", return_value="qwen2.5-coder"), \
         patch("codex.runner.get_appdata_dir", return_value=tmp_path), \
         patch("codex.runner.find_codex_binary", return_value="codex"), \
         patch("codex.runner.start_universal_proxy", return_value=mock_proc) as mock_start_up, \
         patch("codex.runner.stop_universal_proxy") as mock_stop_up, \
         patch("codex.runner.start_in_process_proxy") as mock_legacy, \
         patch("codex.runner.free_port"), \
         patch("codex.runner.subprocess.run", return_value=MagicMock(returncode=0)) as mock_run:
        rc = runner.run_assistant_session(str(tmp_path), ["--universal-proxy"])

    assert rc == 0
    mock_start_up.assert_called_once()
    mock_legacy.assert_not_called()
    mock_stop_up.assert_called_once_with(mock_proc)
    launched_cmd = mock_run.call_args[0][0]
    assert "--universal-proxy" not in launched_cmd
    assert 'model_providers.assistant-gpu-proxy.base_url="http://127.0.0.1:11436/v1"' in launched_cmd
    assert 'model_reasoning_effort="medium"' in launched_cmd
    assert any(a.startswith("model_context_window=") for a in launched_cmd)
    assert any(a.startswith("model_auto_compact_token_limit=") for a in launched_cmd)


def test_runner_default_uses_in_process_proxy(tmp_path):
    import codex.runner as runner

    mock_server = MagicMock()

    with patch("codex.runner.cleanup_stale_daemons"), \
         patch("codex.runner.run_launch_probe"), \
         patch("codex.runner.get_active_model_id", return_value="qwen2.5-coder"), \
         patch("codex.runner.get_appdata_dir", return_value=tmp_path), \
         patch("codex.runner.find_codex_binary", return_value="codex"), \
         patch("codex.runner.start_universal_proxy") as mock_start_up, \
         patch("codex.runner.start_in_process_proxy", return_value=mock_server) as mock_legacy, \
         patch("codex.runner.free_port"), \
         patch("codex.runner.subprocess.run", return_value=MagicMock(returncode=0)) as mock_run:
        rc = runner.run_assistant_session(str(tmp_path), [])

    assert rc == 0
    mock_legacy.assert_called_once()
    mock_start_up.assert_not_called()



def test_completion_adaptor_injects_tool_alignment_rule():
    import subprocess
    from codex.universal_proxy import get_universal_proxy_dir

    adaptor_path = get_universal_proxy_dir() / "adaptor" / "completion-api-adaptor.js"
    script = (
        f"const m = require({str(adaptor_path)!r});"
        "const withTools = m.buildChatBody("
        "  { model: 'x', instructions: 'Base sys', input: 'hi', tools: [{ type: 'function', name: 't1', parameters: { type: 'object', properties: {} } }] },"
        "  { maxTokens: 8192, defaultModel: 'x' }, true"
        ");"
        "const sys = withTools.messages.find(x => x.role === 'system');"
        "if (!sys || !sys.content.includes('Never end a turn with only a promise to call a tool')) {"
        "  console.error('missing rule', withTools.messages); process.exit(1);"
        "}"
        "const noTools = m.buildChatBody({ model: 'x', instructions: 'Base sys', input: 'hi' }, { maxTokens: 8192, defaultModel: 'x' }, true);"
        "const sysNoTools = noTools.messages.find(x => x.role === 'system');"
        "if (sysNoTools.content.includes('Never end a turn with only a promise to call a tool')) {"
        "  console.error('unexpected rule without tools'); process.exit(2);"
        "}"
    )
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"


def test_kaggle_jinja_template_allows_commentary_with_tool_call():
    from pathlib import Path
    from kaggle.deploy_notebook.worker import _QWEN36_FIXED_TEMPLATE

    jinja_path = Path(__file__).resolve().parent.parent / "kaggle" / "deploy_notebook" / "modules" / "qwen_fixed_chat_template.jinja"
    jinja_src = jinja_path.read_text(encoding="utf-8")

    for name, tmpl in (("worker", _QWEN36_FIXED_TEMPLATE), ("module", jinja_src)):
        assert "NO conversational text before it" not in tmpl, f"{name} still forbids conversational text"
        assert "ONLY reply in the following format with NO suffix" not in tmpl, f"{name} still forces ONLY reply with NO suffix"
        assert "together with any brief commentary" in tmpl, f"{name} missing commentary-with-tool-call rule"


def test_completion_adaptor_retries_on_503():
    import subprocess
    from codex.universal_proxy import get_universal_proxy_dir

    adaptor_path = get_universal_proxy_dir() / "adaptor" / "completion-api-adaptor.js"
    script = (
        f"const m = require({str(adaptor_path)!r});"
        "if (typeof m.callChatCompletion !== 'function') process.exit(2);"
        "let calls = 0;"
        "globalThis.fetch = async () => {"
        "  calls++;"
        "  if (calls === 1) return { ok: false, status: 503, text: async () => 'TOKEN_COUNT_UNAVAILABLE' };"
        "  return { ok: true, status: 200, json: async () => ({ choices: [] }) };"
        "};"
        "(async () => {"
        "  const res = await m.callChatCompletion({ model: 'x', input: 'hi' }, { baseUrl: 'https://example.com/v1', maxTokens: 8192, defaultModel: 'x', retry503DelayMs: 1 }, false);"
        "  if (calls !== 2 || res.status !== 200) { console.error({ calls, status: res.status }); process.exit(1); }"
        "})().catch(e => { console.error(e); process.exit(3); });"
    )
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"


def test_completion_adaptor_guards_trailing_assistant_message():
    import subprocess
    from codex.universal_proxy import get_universal_proxy_dir

    adaptor_path = get_universal_proxy_dir() / "adaptor" / "completion-api-adaptor.js"
    script = (
        f"const m = require({str(adaptor_path)!r});"
        "const msgs = m.responsesInputToChatMessages({ input: ["
        "  { role: 'user', content: 'find tools' },"
        "  { type: 'message', role: 'assistant', content: 'Let me dig deeper.' }"
        "] });"
        "if (!msgs.length || msgs[msgs.length - 1].role !== 'user') {"
        "  console.error('last role not user:', msgs); process.exit(1);"
        "}"
    )
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"


def test_web_search_falls_back_to_python_when_ddg_fails():
    import subprocess
    import sys
    from pathlib import Path
    from codex.universal_proxy import get_universal_proxy_dir

    ws_path = get_universal_proxy_dir() / "src" / "web-search.js"
    root_dir = Path(__file__).resolve().parent.parent
    script = (
        f"process.env.CODEX_ASSISTANT_PYTHON = {sys.executable!r};"
        f"process.env.CODEX_ASSISTANT_ROOT = {str(root_dir)!r};"
        f"const ws = require({str(ws_path)!r});"
        "ws.__setSearchBackendsForTest({"
        "  duckDuckGoSearch: async () => { throw new Error('DuckDuckGo returned no parseable results'); }"
        "});"
        "(async () => {"
        "  const res = await ws.searchWeb({ query: 'python programming language' });"
        "  if (!res || !Array.isArray(res.results) || res.results.length === 0 || res.source !== 'codex_assistant') {"
        "    console.error('bad fallback:', res); process.exit(1);"
        "  }"
        "})().catch(e => { console.error(e); process.exit(2); });"
    )
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"


def test_kaggle_context_admission_scales_char_ceiling_and_retries_counter(monkeypatch):
    import json
    from kaggle.deploy_notebook.modules import context_admission as mod_ca
    from kaggle.deploy_notebook import worker as worker_mod

    payload = {"messages": [{"role": "user", "content": "x" * 280_000}], "max_tokens": 8192}
    attempts = {"count": 0}

    class FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, _n=None):
            return json.dumps({"input_tokens": 70000}).encode("utf-8")

    def fake_urlopen(_req, timeout=None):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TimeoutError("transient busy slot")
        return FakeResp()

    monkeypatch.setattr(mod_ca, "urlopen", fake_urlopen)
    monkeypatch.setattr(worker_mod, "urlopen", fake_urlopen)
    monkeypatch.setenv("MAX_TOKENS", "8192")

    res_mod = mod_ca.validate_before_proxy(
        payload,
        context_limit=131072,
        parallel_slots=1,
    )
    assert res_mod.input_tokens == 70000
    assert attempts["count"] == 2

    attempts["count"] = 0
    res_worker = worker_mod.validate_before_proxy(
        payload,
        context_limit=131072,
        parallel_slots=1,
    )
    assert res_worker.input_tokens == 70000
    assert attempts["count"] == 2


def test_kaggle_gateway_acquires_slot_before_validating_context_limits():
    from kaggle.deploy_notebook.modules import auth_gateway as mod_ag
    from kaggle.deploy_notebook import worker as worker_mod

    for name, mod in (("auth_gateway", mod_ag), ("worker", worker_mod)):
        events = []
        handler = mod.AuthenticatedGatewayHandler.__new__(mod.AuthenticatedGatewayHandler)
        handler.path = "/v1/chat/completions"
        handler.headers = {}
        handler.upstream_port = 8080
        handler.max_context_tokens = 131072

        def fake_acquire(rid, request_kind="main"):
            events.append("acquire")
            return True, None

        def fake_release(rid):
            events.append("release")

        def fake_validate(_body):
            events.append("validate_context")
            return False, 400, "CONTEXT_LENGTH_EXCEEDED", "too big"

        handler.validate_context_limits = fake_validate
        sent_errors = []
        handler.send_json_error = lambda status, code, msg, headers_extra=None: sent_errors.append((status, code))

        with patch.object(mod.GLOBAL_SCHEDULER, "acquire", side_effect=fake_acquire), \
             patch.object(mod.GLOBAL_SCHEDULER, "release", side_effect=fake_release):
            handler.proxy_request("POST", b'{"model":"qwen36-35b","messages":[]}')

        assert events == ["acquire", "validate_context", "release"], f"{name}: bad order {events}"
        assert sent_errors == [(400, "CONTEXT_LENGTH_EXCEEDED")]


def test_sync_bundled_plugins_and_node_repl_preserves_existing_config(tmp_path):
    import tomllib
    from codex.runner import sync_bundled_plugins_and_node_repl

    appdata = tmp_path / "appdata"
    appdata.mkdir()
    cfg_path = appdata / "config.toml"
    cfg_path.write_text(
        'model = "gpt-5.5"\nmodel_reasoning_effort = "high"\n\n[mcp_servers.gmail]\ncommand = "python"\n',
        encoding="utf-8",
    )

    user_codex = tmp_path / "user_codex"
    (user_codex / "plugins" / "cache" / "openai-bundled" / "chrome" / "1.0").mkdir(parents=True)
    (user_codex / "plugins" / "cache" / "openai-bundled" / "chrome" / "1.0" / "marker.txt").write_text("ok", encoding="utf-8")
    (user_codex / ".tmp" / "bundled-marketplaces" / "openai-bundled").mkdir(parents=True)
    (user_codex / ".tmp" / "bundled-marketplaces" / "openai-bundled" / "index.json").write_text("{}", encoding="utf-8")

    sync_bundled_plugins_and_node_repl(appdata, user_codex_dir=user_codex)
    parsed = tomllib.loads(cfg_path.read_text(encoding="utf-8"))

    assert parsed["model_reasoning_effort"] == "high"
    assert "gmail" in parsed["mcp_servers"]
    assert "node_repl" in parsed["mcp_servers"]
    assert "openai-bundled" in parsed["marketplaces"]
    assert parsed["plugins"]["chrome@openai-bundled"]["enabled"] is True
    assert parsed["plugins"]["computer-use@openai-bundled"]["enabled"] is True
    assert (appdata / "plugins" / "cache" / "openai-bundled" / "chrome" / "1.0" / "marker.txt").exists()
    assert (appdata / ".tmp" / "bundled-marketplaces" / "openai-bundled" / "index.json").exists()

    before = cfg_path.read_text(encoding="utf-8")
    sync_bundled_plugins_and_node_repl(appdata, user_codex_dir=user_codex)
    assert cfg_path.read_text(encoding="utf-8") == before


def test_run_desktop_proxy_session_targets_desktop_codex_home(tmp_path, monkeypatch):
    from codex.universal_proxy import run_desktop_proxy_session

    desktop_home = tmp_path / ".codex"
    monkeypatch.setenv("CODEX_DESKTOP_HOME", str(desktop_home))

    mock_proc = MagicMock()
    mock_proc.wait.side_effect = KeyboardInterrupt()

    with patch("codex.proxy.handler.get_active_model_id", return_value="qwen36-35b"), \
         patch("codex.universal_proxy.start_universal_proxy", return_value=mock_proc) as mock_start, \
         patch("codex.universal_proxy.launch_codex_desktop_app", return_value=True) as mock_launch, \
         patch("codex.universal_proxy.stop_universal_proxy") as mock_stop:
        rc = run_desktop_proxy_session(port=11436, verbose=False)

    assert rc == 0
    assert desktop_home.exists()
    mock_launch.assert_called_once()
    mock_start.assert_called_once_with(
        port=11436,
        model_id="qwen36-35b",
        codex_home=str(desktop_home),
        preset_name="kaggle",
        verbose=False,
        model_override="qwen36-35b",
    )
    mock_stop.assert_called_once_with(mock_proc)


def test_sync_desktop_context_limits_updates_existing_and_missing(tmp_path, monkeypatch):
    import json
    from codex.universal_proxy import sync_desktop_context_limits

    monkeypatch.setenv("MODEL_CONTEXT_TOKENS", "180000")
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        'model = "qwen36-35b"\nmodel_context_window = 1000000\nmodel_auto_compact_token_limit = 900000\n',
        encoding="utf-8",
    )
    cat = tmp_path / "codex-universal-models-working.json"
    cat.write_text(
        json.dumps({"models": [{"slug": "qwen36-35b", "context_window": 1000000, "auto_compact_token_limit": None}]}),
        encoding="utf-8",
    )
    sync_desktop_context_limits(tmp_path)
    text = cfg.read_text(encoding="utf-8")
    assert "model_context_window = 180000" in text
    assert "model_auto_compact_token_limit = 135000" in text
    assert "1000000" not in text
    assert "900000" not in text
    cat_data = json.loads(cat.read_text(encoding="utf-8"))
    assert cat_data["models"][0]["context_window"] == 180000
    assert cat_data["models"][0]["auto_compact_token_limit"] == 135000
    assert cat_data["models"][0]["default_reasoning_level"] == "medium"
    assert cat_data["models"][0]["supports_reasoning_summaries"] is True
    assert len(cat_data["models"][0]["supported_reasoning_levels"]) == 3


def test_completion_adaptor_sets_qwen36_thinking_and_sampling_defaults():
    import subprocess
    from codex.universal_proxy import get_universal_proxy_dir

    adaptor_path = get_universal_proxy_dir() / "adaptor" / "completion-api-adaptor.js"
    script = (
        f"const m = require({str(adaptor_path)!r});"
        "const on = m.buildChatBody({ model: 'qwen36-35b', input: 'hi', reasoning: { effort: 'medium' } }, { maxTokens: 8192, defaultModel: 'qwen36-35b' }, true);"
        "if (on.temperature !== 0.6 || on.top_p !== 0.95 || on.top_k !== 20) { console.error('bad sampling', on); process.exit(1); }"
        "if (!on.chat_template_kwargs || on.chat_template_kwargs.enable_thinking !== true || on.chat_template_kwargs.preserve_thinking !== true) { console.error('bad kwargs on', on); process.exit(2); }"
        "const off = m.buildChatBody({ model: 'qwen36-35b', input: 'hi', reasoning: { effort: 'none' } }, { maxTokens: 8192, defaultModel: 'qwen36-35b' }, true);"
        "if (!off.chat_template_kwargs || off.chat_template_kwargs.enable_thinking !== false || off.chat_template_kwargs.preserve_thinking !== false) { console.error('bad kwargs off', off); process.exit(3); }"
    )
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"
