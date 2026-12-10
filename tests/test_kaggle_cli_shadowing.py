from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import MagicMock, patch

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_build_kaggle_cli_env_strips_workspace_root_and_enables_safepath():
    from kaggle.config.auth_config.manager import build_kaggle_cli_env

    dirty_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), "/some/unrelated/path"]),
    }
    clean = build_kaggle_cli_env(dirty_env)

    assert clean["PYTHONSAFEPATH"] == "1"
    remaining_paths = [p for p in clean.get("PYTHONPATH", "").split(os.pathsep) if p]
    assert str(REPO_ROOT) not in remaining_paths
    assert "/some/unrelated/path" in remaining_paths


def test_deployer_push_isolates_pythonpath_when_workspace_shadowing_active(tmp_path, monkeypatch):
    from kaggle.deploy_notebook.deployer import push_worker_to_kaggle
    from kaggle.config.model_config.catalog import ModelCatalog

    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT))
    recorded_calls = []

    def fake_run(cmd, **kwargs):
        recorded_calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout="Kernel successfully pushed", stderr="")

    with patch("kaggle.config.auth_config.manager.get_kaggle_cmd", return_value="C:/fake/kaggle.exe"), \
         patch("kaggle.config.auth_config.manager.subprocess.run", side_effect=fake_run):
        model = ModelCatalog.get_by_id("qwen36-35b")
        ok, msg = push_worker_to_kaggle("qwen36-35b", override_model=model)

    assert ok is True, msg
    assert recorded_calls, "Expected subprocess.run to be called for kaggle kernels push"
    cmd, kwargs = recorded_calls[-1]
    assert cmd[0] == "C:/fake/kaggle.exe"
    assert cmd[1:4] == ["kernels", "push", "-p"]
    env = kwargs.get("env") or {}
    assert env.get("PYTHONSAFEPATH") == "1"
    pythonpath_entries = [
        str(Path(p).resolve()).lower()
        for p in env.get("PYTHONPATH", "").split(os.pathsep)
        if p
    ]
    assert str(REPO_ROOT.resolve()).lower() not in pythonpath_entries


def test_kernel_stopper_and_verify_account_isolate_kaggle_cli_env(monkeypatch):
    from kaggle.config.auth_config.manager import verify_account
    from kaggle.tracker import kernel_stopper

    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT))
    recorded_calls = []

    def fake_run(cmd, **kwargs):
        recorded_calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout="ref,title,lastRunTime\nu/k,title,now\n", stderr="")

    with patch("kaggle.config.auth_config.manager.get_kaggle_cmd", return_value="C:/fake/kaggle.exe"), \
         patch("kaggle.config.auth_config.manager.subprocess.run", side_effect=fake_run), \
         patch("urllib.request.urlopen", side_effect=OSError("no tunnel")):
        ok, _ = verify_account("rohitvijayadapa")
        assert ok is True
        kernel_stopper.query_kernel_status("u/k")
        kernel_stopper.list_active_running_kernels()
        stopped, _ = kernel_stopper.stop_gpu_kernel("u/k")
        assert stopped is True

    assert len(recorded_calls) == 4
    for cmd, kwargs in recorded_calls:
        assert cmd[0] == "C:/fake/kaggle.exe"
        env = kwargs.get("env") or {}
        assert env.get("PYTHONSAFEPATH") == "1"
        pythonpath_entries = [
            str(Path(p).resolve()).lower()
            for p in env.get("PYTHONPATH", "").split(os.pathsep)
            if p
        ]
        assert str(REPO_ROOT.resolve()).lower() not in pythonpath_entries


def test_real_kaggle_cli_version_succeeds_even_with_repo_pythonpath(monkeypatch):
    kaggle_exe = shutil.which("kaggle")
    if not kaggle_exe:
        pytest.skip("kaggle CLI not installed on host PATH")

    from kaggle.config.auth_config.manager import run_kaggle_cli

    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT))
    proc = run_kaggle_cli(["--version"], timeout=15)
    assert proc.returncode == 0, f"stderr={proc.stderr} stdout={proc.stdout}"
    assert "Kaggle" in (proc.stdout + proc.stderr)
