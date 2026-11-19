from pathlib import Path
from unittest.mock import patch
import pytest
from codex.mcp.servers.subagent import subagent_delegate, subagent_consult_skill, subagent_read_skill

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


def test_subagent_consult_skill_extracts_docs_and_calls_gpu(tmp_path, monkeypatch):
    # Setup mock skill directory
    skill_dir = tmp_path / "skills" / "mock-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("# Mock Skill\nUse `npx run-mock-tool --input file.pdf` to convert.", encoding="utf-8")

    monkeypatch.setattr("codex.mcp.servers.subagent.get_active_workspace", lambda: tmp_path)
    monkeypatch.setattr("codex.mcp.servers.subagent.resolve_skill_or_plugin_path", lambda name: skill_dir)

    captured_prompt = None
    captured_sys = None
    def fake_call_remote_gpu_slot(**kwargs):
        nonlocal captured_prompt, captured_sys
        captured_prompt = kwargs.get("prompt", "")
        captured_sys = kwargs.get("system_prompt", "")
        return True, "1. Executive Summary: Run `npx run-mock-tool`\n2. Direct Command: `npx run-mock-tool --input test.pdf`"

    with patch("codex.mcp.servers.subagent.call_remote_gpu_slot", side_effect=fake_call_remote_gpu_slot):
        res = subagent_consult_skill(
            skill_or_plugin="mock-skill",
            goal="Convert test.pdf into markdown",
            target_inputs="test.pdf",
        )
        assert "Skill & Plugin Sub-Agent Result: `mock-skill`" in res
        assert "npx run-mock-tool" in res
        assert "Convert test.pdf into markdown" in captured_prompt
        assert "Use `npx run-mock-tool --input file.pdf`" in captured_prompt
        assert "expert autonomous tool, skill, and plugin research sub-agent" in captured_sys

        # Test alias subagent_read_skill
        res_alias = subagent_read_skill(
            skill_or_plugin="mock-skill",
            goal="Convert test.pdf into markdown",
        )
        assert "Skill & Plugin Sub-Agent Result: `mock-skill`" in res_alias

