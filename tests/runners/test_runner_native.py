"""Tests for native runner."""

from __future__ import annotations

import sys

import pytest

from operator_core.runners import NativeRunner


@pytest.fixture
def temp_workspace(tmp_path):
    """Create a temporary workspace."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace


@pytest.fixture
def runner():
    """Create a native runner instance."""
    return NativeRunner()


class TestNativeRunnerBasic:
    """Basic native runner tests."""

    def test_runner_can_be_created(self):
        """Test that NativeRunner can be instantiated."""
        runner = NativeRunner()
        assert runner is not None

    def test_run_simple_command(self, runner, temp_workspace):
        """Test running a simple command."""
        # Create a test script
        script = temp_workspace / "test_script.py"
        script.write_text("print('hello from native')")

        result = runner.run_cmd(
            cmd=[sys.executable, str(script)],
            workspace_root=temp_workspace,
            cwd=".",
            timeout_s=30,
        )

        assert result.success, f"Command failed: {result.error_message}"
        assert "hello from native" in result.stdout

    def test_run_in_subdirectory(self, runner, temp_workspace):
        """Test running command in a subdirectory."""
        # Create subdirectory with script
        subdir = temp_workspace / "subdir"
        subdir.mkdir()
        script = subdir / "pwd_script.py"
        script.write_text("import os; print(os.getcwd())")

        result = runner.run_cmd(
            cmd=[sys.executable, "pwd_script.py"],
            workspace_root=temp_workspace,
            cwd="subdir",
            timeout_s=30,
        )

        assert result.success, f"Command failed: {result.error_message}"
        # Output should contain subdir
        assert "subdir" in result.stdout


class TestNativeRunnerPathJail:
    """Test path jail enforcement in native runner."""

    def test_rejects_path_escape(self, runner, temp_workspace):
        """Test that path traversal is rejected."""
        result = runner.run_cmd(
            cmd=[sys.executable, "--version"],
            workspace_root=temp_workspace,
            cwd="../..",
            timeout_s=30,
        )

        assert not result.success
        assert result.error_code == "PATH_ESCAPE"

    def test_rejects_nonexistent_cwd(self, runner, temp_workspace):
        """Test that nonexistent cwd is rejected."""
        result = runner.run_cmd(
            cmd=[sys.executable, "--version"],
            workspace_root=temp_workspace,
            cwd="nonexistent",
            timeout_s=30,
        )

        assert not result.success
        assert result.error_code == "NOT_FOUND"


class TestNativeRunnerParity:
    """Test that native runner has same behavior as direct run_cmd."""

    def test_produces_same_result_as_run_cmd(self, runner, temp_workspace):
        """Test that runner produces same results as direct function."""
        from operator_core.tools.command import run_cmd

        script = temp_workspace / "test.py"
        script.write_text("print('parity test')")

        cmd = [sys.executable, str(script)]

        # Via runner
        runner_result = runner.run_cmd(
            cmd=cmd,
            workspace_root=temp_workspace,
            timeout_s=30,
        )

        # Via direct function
        direct_result = run_cmd(
            cmd=cmd,
            workspace_root=temp_workspace,
            timeout_s=30,
        )

        # Should have same output
        assert runner_result.success == direct_result.success
        assert runner_result.stdout.strip() == direct_result.stdout.strip()
        assert runner_result.exit_code == direct_result.exit_code
