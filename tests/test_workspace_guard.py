"""The home folder, anything above it, roots and system folders are never a workspace."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from operator_core.cli import _create_workspace, app
from operator_core.workspace_guard import check_workspace, dangerous_workspace_reason


def test_home_folder_refused():
    assert dangerous_workspace_reason(Path.home()) == "it is your home folder"


def test_ancestors_of_home_refused():
    for parent in Path.home().resolve().parents:
        assert dangerous_workspace_reason(parent) is not None, parent


def test_filesystem_root_refused():
    assert dangerous_workspace_reason(Path(Path.home().anchor)) is not None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows system folders")
def test_windows_system_folders_refused():
    assert dangerous_workspace_reason(Path(r"C:\Windows")) == "it is a system folder"
    assert dangerous_workspace_reason(Path(r"c:\program files")) is not None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX system folders")
def test_posix_system_folders_refused():
    for p in ("/etc", "/usr", "/tmp", "/home"):
        assert dangerous_workspace_reason(Path(p)) is not None, p


def test_project_folders_accepted(tmp_path):
    assert dangerous_workspace_reason(tmp_path) is None
    assert dangerous_workspace_reason(tmp_path / "proj") is None


def test_home_via_dotdot_refused(tmp_path):
    # Resolution happens before the check: ~/x/.. is still the home folder.
    assert dangerous_workspace_reason(Path.home() / "nonexistent-xyz" / "..") is not None


def test_check_workspace_raises():
    with pytest.raises(ValueError, match="home folder"):
        check_workspace(Path.home())


def test_cli_run_refuses_home_workspace():
    import typer

    with pytest.raises(typer.Exit) as exc:
        _create_workspace(Path.home())
    assert exc.value.exit_code == 2


def test_cli_run_end_to_end_refuses_home(monkeypatch):
    result = CliRunner().invoke(app, ["run", "hello", "-w", str(Path.home()),
                                      "--model", "ollama/x"])
    assert result.exit_code == 2
    assert "home folder" in result.output


def test_mcp_sandbox_refuses_home():
    from operator_core.mcp.sandbox import SandboxManager

    with pytest.raises(ValueError, match="home folder"):
        SandboxManager(workspace=Path.home())
