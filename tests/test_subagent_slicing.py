from pathlib import Path
from unittest.mock import patch
import pytest
from codex.mcp.servers.subagent import subagent_delegate

def test_subagent_delegate_line_range(tmp_path, monkeypatch):
    test_file = tmp_path / "big_test.py"
    lines = [f"print('line {i}')" for i in range(1, 1001)]
    test_file.write_text("\n".join(lines), encoding="utf-8")

    monkeypatch.setattr("codex.mcp.servers.subagent.get_active_workspace", lambda: tmp_path)

    captured_prompt = None
    def fake_call_remote_gpu_slot(**kwargs):
        nonlocal captured_prompt
        captured_prompt = kwargs.get("prompt", "")
        return True, "Mocked audit output"

    with patch("codex.mcp.servers.subagent.call_remote_gpu_slot", side_effect=fake_call_remote_gpu_slot):
        # 1. Test explicit line_range
        res = subagent_delegate(
            task_name="test_slice",
            goal="test goal",
            scope="big_test.py",
            line_range="100-250",
        )
        assert "Mocked audit output" in res
        assert "lines 100-250 of 1000" in captured_prompt
        assert "print('line 100')" in captured_prompt
        assert "print('line 250')" in captured_prompt
        assert "print('line 251')" not in captured_prompt

        # 2. Test auto-capping large file (> 500 lines) without explicit line_range
        subagent_delegate(
            task_name="test_autocap",
            goal="test autocap",
            scope="big_test.py",
        )
        assert "lines 1-500 of 1000 (Auto-capped; inspect next chunk via line_range='501-1000')" in captured_prompt
        assert "print('line 500')" in captured_prompt
        assert "print('line 501')" not in captured_prompt
