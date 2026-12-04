import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codex.runner import run_assistant_session

@patch("subprocess.run")
@patch("codex.runner.start_in_process_proxy")
@patch("codex.runner.run_launch_probe")
@patch("codex.runner.cleanup_stale_daemons")
def test_runner_includes_search_flag(mock_clean, mock_probe, mock_proxy, mock_subproc, capsys):
    mock_subproc.return_value = MagicMock(returncode=0)
    mock_proxy.return_value = MagicMock()
    
    run_assistant_session(caller_dir=".", extra_args=[])
    
    assert mock_subproc.called
    all_calls = [c[0][0] for c in mock_subproc.call_args_list if isinstance(c[0][0], list)]
    codex_calls = [c for c in all_calls if any("--search" in arg for arg in c)]
    assert len(codex_calls) >= 1
    assert "-c" in codex_calls[0]
    assert "tools.web_search=true" in codex_calls[0]
    mock_probe.assert_called_with(quiet=True)
    captured = capsys.readouterr()
    # By default, runner must NOT pollute stdout
    assert "[*] Opening local proxy" not in captured.out
    assert "Launching Codex CLI" not in captured.out


@patch("subprocess.run")
@patch("codex.runner.start_in_process_proxy")
@patch("codex.runner.run_launch_probe")
@patch("codex.runner.cleanup_stale_daemons")
def test_runner_verbose_mode(mock_clean, mock_probe, mock_proxy, mock_subproc, capsys):
    mock_subproc.return_value = MagicMock(returncode=0)
    mock_proxy.return_value = MagicMock()
    
    run_assistant_session(caller_dir=".", extra_args=["--verbose"])
    
    mock_probe.assert_called_with(quiet=False)
    captured = capsys.readouterr()
    assert "[*] Opening local proxy" in captured.out
