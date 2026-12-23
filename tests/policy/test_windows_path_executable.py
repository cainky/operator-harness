"""Bare program names mean what they mean in the user's shell, on Windows too."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from operator_core.tools.command import (
    _windows_node_shim,
    _windows_path_executable,
    command_problem,
    run_cmd,
)

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="CreateProcess search order")


@pytest.fixture
def path_dir(tmp_path, monkeypatch):
    folder = tmp_path / "project-venv"
    folder.mkdir()
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    return folder


def test_program_on_path_wins_over_the_harness_interpreter(tmp_path, path_dir):
    whoami = Path(os.environ["SystemRoot"]) / "System32" / "whoami.exe"
    shutil.copy2(whoami, path_dir / "python.exe")
    result = run_cmd(["python"], tmp_path)
    assert result.success, result
    assert os.environ["USERNAME"].lower() in result.stdout.lower()


def test_batch_shims_are_never_chosen(tmp_path, path_dir):
    (path_dir / "python.bat").write_text("@echo SHIM\r\n")
    (path_dir / "python.cmd").write_text("@echo SHIM\r\n")
    assert not _windows_path_executable(["python"], str(path_dir))[0].lower().endswith((".bat", ".cmd"))
    assert "SHIM" not in run_cmd(["python", "--version"], tmp_path).stdout


def test_name_that_is_only_a_batch_shim_is_refused_with_the_reason(tmp_path, monkeypatch):
    """pyenv-win: `python` must not silently become the harness's own interpreter."""
    shims = tmp_path / "shims"
    shims.mkdir()
    (shims / "python.bat").write_text("@echo SHIM\r\n")
    monkeypatch.setenv("PATH", str(shims))
    result = run_cmd(["python", "--version"], tmp_path)
    assert not result.success and result.error_code == "NOT_FOUND"
    assert "python.bat" in result.error_message and "virtual environment" in result.error_message
    assert "python.bat" in command_problem(["python", "-m", "pytest"])
    assert command_problem(["no-such-program"]) == "no-such-program was not found on PATH"


@pytest.mark.parametrize("name", ["tools\\python", "./python", "C:python", "python.bat", "", "no-such-program"])
def test_other_names_are_left_alone(path_dir, name):
    (path_dir / "python.exe").write_bytes(b"MZ")
    assert _windows_path_executable([name, "x"], str(path_dir)) == [name, "x"]


def test_relative_path_entries_and_store_placeholders_are_skipped(tmp_path, monkeypatch):
    store = tmp_path / "Microsoft" / "WindowsApps"
    store.mkdir(parents=True)
    for folder in (store, tmp_path):
        (folder / "python.exe").write_bytes(b"MZ")
    monkeypatch.chdir(tmp_path)
    assert _windows_path_executable(["python"], f".;;{store}\\") == ["python"]


def test_planted_node_in_the_current_directory_is_not_used(tmp_path, monkeypatch):
    (tmp_path / "node.exe").write_bytes(b"MZ")
    script = tmp_path / "node_modules" / "npm" / "bin" / "npm-cli.js"
    script.parent.mkdir(parents=True)
    script.write_text("")
    monkeypatch.chdir(tmp_path)
    assert _windows_node_shim(["npm", "test"], "") == ["npm", "test"]
