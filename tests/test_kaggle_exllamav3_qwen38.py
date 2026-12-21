import http.client
import http.server
import json
import socket
import threading
import time
from pathlib import Path

from scripts import kaggle_exllamav3_qwen38 as runner


def test_write_tabby_config_includes_security_and_sampling_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "TABBY_DIR", tmp_path)
    runner._write_tabby_config(
        target_name="Qwen3.8-27B-EXL3-4.00bpw",
        draft_name="Qwen3.8-27B-DFlash2-EXL3-4.00bpw",
        tensor_parallel=True,
    )
    cfg = (tmp_path / "config.yml").read_text(encoding="utf-8")
    assert "allowed_origins: []" in cfg
    assert "sampling:\n  override_preset: safe_defaults" in cfg
    assert "  temperature:\n    override: 0.7\n    force: false" in cfg
    assert "  top_p:\n    override: 0.95\n    force: false" in cfg
    assert "  top_k:\n    override: 20\n    force: false" in cfg
    assert "  chunk_size: 4096" in cfg
    assert "  max_seq_len: 150016" in cfg
    assert "  cache_size: 150016" in cfg
    assert "developer:\n  uvloop: true" in cfg
    assert "tensor_parallel: true" in cfg


def test_stop_previous_runs_invalidates_prior_tunnel_across_reexec(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "BASE_DIR", tmp_path)
    monkeypatch.setattr(runner, "TUNNEL_GEN_FILE", tmp_path / "tunnel_gen.txt")
    monkeypatch.setattr(runner, "TABBY_PID_FILE", tmp_path / "tabby.pid")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: None)

    old_ev = threading.Event()
    stopped_gw = {"called": False}

    class DummyGW:
        def shutdown(self):
            stopped_gw["called"] = True

        def server_close(self):
            pass

    state = runner._kernel_state()
    state["stop_events"].append(old_ev)
    state["gateways"].append(DummyGW())

    # Simulate Kaggle cell re-execution wiping module globals
    monkeypatch.setattr(runner, "_TUNNEL_STOP_EVENT", None)
    monkeypatch.setattr(runner, "_ACTIVE_GW", None)

    gen1 = runner._stop_previous_runs()
    assert old_ev.is_set()
    assert stopped_gw["called"] is True
    assert not runner._tunnel_should_stop(runner._TUNNEL_STOP_EVENT, gen1)

    ev1 = runner._TUNNEL_STOP_EVENT
    gen2 = runner._stop_previous_runs()
    assert gen2 > gen1
    assert ev1.is_set()
    assert runner._tunnel_should_stop(ev1, gen1)


def test_stop_previous_runs_stops_unregistered_legacy_threads(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "BASE_DIR", tmp_path)
    monkeypatch.setattr(runner, "TUNNEL_GEN_FILE", tmp_path / "tunnel_gen.txt")
    monkeypatch.setattr(runner, "TABBY_PID_FILE", tmp_path / "tabby.pid")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: None)

    legacy_ev = threading.Event()
    exited = threading.Event()

    def start_cloudflared(gw_port, stop_event):
        stop_event.wait(5.0)
        exited.set()

    legacy_gw = runner._ReusableHTTPServer(("127.0.0.1", 0), runner.BearerGatewayHandler)
    gw_thread = threading.Thread(target=legacy_gw.serve_forever, daemon=True)
    gw_thread.start()
    tunnel_thread = threading.Thread(target=start_cloudflared, args=(4000, legacy_ev), daemon=True)
    tunnel_thread.start()

    try:
        runner._stop_previous_runs()
        assert legacy_ev.is_set()
        assert exited.wait(timeout=1.0)
        gw_thread.join(timeout=1.0)
        assert not gw_thread.is_alive()
    finally:
        legacy_ev.set()
        legacy_gw.server_close()


def test_gateway_auth_sanitization_chunked_sse_and_disconnect(monkeypatch):
    upstream_aborted = threading.Event()

    class MockUpstream(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if payload.get("messages", [{}])[-1].get("content") == "slow_disconnect":
                # Simulate long prefill while checking for gateway disconnect
                for _ in range(40):
                    if runner._client_disconnected(self.connection):
                        upstream_aborted.set()
                        return
                    time.sleep(0.1)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            chunks = [
                f"data: {json.dumps({'echo_model': payload['model'], 'echo_top_k': payload.get('top_k'), 'echo_sys': payload['messages'][0]['content']})}\n\n".encode("utf-8"),
                b"data: [DONE]\n\n",
            ]
            for ch in chunks:
                self.wfile.write(f"{len(ch):X}\r\n".encode("ascii") + ch + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    upstream_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
    up_port = upstream_srv.server_address[1]
    threading.Thread(target=upstream_srv.serve_forever, daemon=True).start()

    monkeypatch.setattr(runner.BearerGatewayHandler, "upstream_port", up_port)
    gw_srv = runner._ReusableHTTPServer(("127.0.0.1", 0), runner.BearerGatewayHandler)
    gw_port = gw_srv.server_address[1]
    threading.Thread(target=gw_srv.serve_forever, daemon=True).start()

    try:
        # 1. Unauthorized request rejected
        conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=5)
        conn.request("POST", "/v1/chat/completions", body=b"{}", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 401
        conn.close()

        # 2. Authorized request sanitizes messages/model/sampling and relays chunked SSE cleanly
        req_body = json.dumps({
            "model": "wrong-model",
            "reasoning_effort": "high",
            "messages": [
                {"role": "system", "content": "sys1"},
                {"role": "user", "content": "hi"},
                {"role": "developer", "content": "dev2"},
            ],
            "stream": True,
        }).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=req_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {runner.MASTER_KEY}",
            },
        )
        resp = conn.getresponse()
        assert resp.status == 200
        body_text = resp.read().decode("utf-8")
        conn.close()
        assert "Qwen3.8-27B-EXL3-4.00bpw" in body_text
        assert '"echo_sys": "sys1"' in body_text
        assert "sys1\\n\\ndev2" not in body_text
        assert '"echo_top_k": 20' in body_text
        assert "data: [DONE]" in body_text

        # 2a. Contiguous leading system+developer messages merge at index 0, while mid-thread ones stay in place as user
        leading_merged = json.loads(
            runner.BearerGatewayHandler._sanitize_for_tabby(
                None,
                json.dumps({
                    "messages": [
                        {"role": "developer", "content": "lead1"},
                        {"role": "system", "content": "lead2"},
                        {"role": "user", "content": "hi"},
                        {"role": "developer", "content": "mid_dev"},
                    ],
                }).encode("utf-8"),
            ).decode("utf-8")
        )
        assert leading_merged["messages"] == [
            {"role": "system", "content": "lead1\n\nlead2"},
            {"role": "user", "content": "hi"},
            {"role": "user", "content": "mid_dev"},
        ]

        # 2b. Omitted sampling & reasoning_effort default to 0.7 / 0.95 / 20 / medium, and tools sort deterministically
        raw_sanitized = json.loads(
            runner.BearerGatewayHandler._sanitize_for_tabby(
                None,
                json.dumps({
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [
                        {"type": "function", "function": {"name": "zebra"}},
                        {"type": "function", "function": {"name": "alpha"}},
                    ],
                }).encode("utf-8"),
            ).decode("utf-8")
        )
        assert raw_sanitized["temperature"] == 0.7
        assert raw_sanitized["top_p"] == 0.95
        assert raw_sanitized["top_k"] == 20
        assert raw_sanitized["reasoning_effort"] == "medium"
        assert raw_sanitized["chat_template_kwargs"]["reasoning_effort"] == "medium"
        assert [t["function"]["name"] for t in raw_sanitized["tools"]] == ["alpha", "zebra"]

        # 3. Client disconnect during prefill aborts upstream quickly (<2s)
        slow_body = json.dumps({
            "messages": [{"role": "user", "content": "slow_disconnect"}],
            "stream": True,
        }).encode("utf-8")
        sock = socket.create_connection(("127.0.0.1", gw_port), timeout=5)
        raw_req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{gw_port}\r\n"
            f"Authorization: Bearer {runner.MASTER_KEY}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(slow_body)}\r\n\r\n"
        ).encode("ascii") + slow_body
        sock.sendall(raw_req)
        time.sleep(0.15)
        sock.close()  # Disconnect while upstream is still prefilling
        assert upstream_aborted.wait(timeout=2.0)

        # Subsequent normal request should acquire the semaphore promptly without waiting 4s
        t0 = time.monotonic()
        conn2 = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=3)
        conn2.request(
            "POST",
            "/v1/chat/completions",
            body=req_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {runner.MASTER_KEY}",
            },
        )
        resp2 = conn2.getresponse()
        assert resp2.status == 200
        _ = resp2.read()
        conn2.close()
        assert (time.monotonic() - t0) < 2.0
    finally:
        gw_srv.shutdown()
        gw_srv.server_close()
        upstream_srv.shutdown()
        upstream_srv.server_close()


def test_setup_uses_hf_xet_not_hf_transfer():
    src = Path(runner.__file__).read_text(encoding="utf-8")
    assert 'os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"' in src
    assert 'os.environ["HF_HUB_ENABLE_HF_TRANSFER"]' not in src
    for flag in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "EXL3_HC_FOLD",
        "EXL3_GRAPHS",
        "EXL3_BC_GDN",
        "EXL3_INT8_PREFILL",
        "EXL3_TP_SPIN_RECV",
        "NCCL_ALGO",
        "NCCL_PROTO",
        "TORCH_NCCL_AVOID_RECORD_STREAMS",
    ):
        assert flag in src


def test_install_exllamav3_uses_dataset_before_source_fallback(tmp_path, monkeypatch):
    assert runner.WHEEL_DATASET == "rohitvijayadapa2006/exllamav3-172-sm75-cp313"

    wheels_dir = tmp_path / "wheels"
    ds_whl = tmp_path / "exllamav3-1.7.2-cp313-cp313-linux_x86_64.whl"
    ds_whl.write_bytes(b"fake-whl")

    monkeypatch.setattr(runner, "WHEELS_DIR", wheels_dir)
    monkeypatch.setattr(runner, "BASE_DIR", tmp_path)
    monkeypatch.setattr(runner, "_find_cached_exl3_wheels", lambda: [])
    monkeypatch.setattr(runner, "_download_wheel_from_dataset", lambda ds_id: [ds_whl] if ds_id == runner.WHEEL_DATASET else [])

    cmds = []
    monkeypatch.setattr(runner, "run", lambda cmd, cwd=None: cmds.append(cmd))

    verify_calls = {"n": 0}

    def fake_verify(quiet=False):
        verify_calls["n"] += 1
        return verify_calls["n"] >= 2

    monkeypatch.setattr(runner, "_verify_exl3_installed", fake_verify)

    runner._install_exllamav3_aot()
    assert any(str(ds_whl) in c for c in cmds)
    assert not any("git clone" in c for c in cmds)


def test_download_wheel_from_dataset_zip_fallback(tmp_path, monkeypatch):
    import builtins
    import io
    import zipfile

    wheels_dir = tmp_path / "wheels"
    monkeypatch.setattr(runner, "WHEELS_DIR", wheels_dir)
    monkeypatch.setattr(runner, "BASE_DIR", tmp_path)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("exllamav3-1.7.2-cp313-cp313-linux_x86_64.whl", b"wheel-bytes")
    zip_bytes = buf.getvalue()

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "kagglehub":
            raise ImportError("no kagglehub")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    class DummyResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return zip_bytes

    monkeypatch.setattr(runner.urllib.request, "urlopen", lambda req, timeout=60: DummyResp())
    out = runner._download_wheel_from_dataset("rohitvijayadapa2006/exllamav3-172-sm75-cp313")
    assert len(out) == 1
    assert out[0].name == "exllamav3-1.7.2-cp313-cp313-linux_x86_64.whl"
    assert out[0].read_bytes() == b"wheel-bytes"


