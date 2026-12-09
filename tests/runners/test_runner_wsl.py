"""Tests for WSL runner."""

from __future__ import annotations

import sys

import pytest

# Skip all tests if not on Windows
pytestmark = pytest.mark.skipif(
    sys.platform != "win32",
    reason="WSL runner tests only run on Windows",
)


@pytest.fixture
def wsl_available():
    """Check if WSL is available."""
    from operator_core.runners.detect import wsl_available as check_wsl
    if not check_wsl():
        pytest.skip("WSL not available")
    return True


@pytest.fixture
def wsl_python_available(wsl_available):
    """Check if python3 is available in WSL."""
    from operator_core.runners.detect import check_wsl_python, default_distro
    distro = default_distro()
    if not distro:
        pytest.skip("No WSL distro available")
    if not check_wsl_python(distro):
        pytest.skip("python3 not available in WSL")
    return distro


@pytest.fixture
def temp_workspace(tmp_path):
    """Create a temporary workspace."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace


@pytest.fixture
def wsl_runner(wsl_python_available):
    """Create a WSL runner instance."""
    from operator_core.runners.wsl import WSLRunner
    return WSLRunner(distro=wsl_python_available)


class TestWSLRunnerBasic:
    """Basic WSL runner tests."""

    def test_runner_can_be_created(self, wsl_python_available):
        """Test that WSLRunner can be instantiated."""
        from operator_core.runners.wsl import WSLRunner
        runner = WSLRunner(distro=wsl_python_available)
        assert runner.distro == wsl_python_available

    def test_run_simple_command(self, wsl_runner, temp_workspace):
        """Test running a simple command in WSL."""
        # Create a test script
        script = temp_workspace / "test_script.py"
        script.write_text("print('hello from wsl')")

        result = wsl_runner.run_cmd(
            cmd=["python3", "test_script.py"],
            workspace_root=temp_workspace,
            cwd=".",
            timeout_s=30,
        )

        assert result.success, f"Command failed: {result.error_message}, stderr: {result.stderr}"
        assert "hello from wsl" in result.stdout

    def test_run_in_subdirectory(self, wsl_runner, temp_workspace):
        """Test running command in a subdirectory."""
        # Create subdirectory with script
        subdir = temp_workspace / "subdir"
        subdir.mkdir()
        script = subdir / "pwd_script.py"
        script.write_text("import os; print(os.getcwd())")

        result = wsl_runner.run_cmd(
            cmd=["python3", "pwd_script.py"],
            workspace_root=temp_workspace,
            cwd="subdir",
            timeout_s=30,
        )

        assert result.success, f"Command failed: {result.error_message}, stderr: {result.stderr}"
        # Output should end with /subdir
        assert result.stdout.strip().endswith("/subdir"), f"Expected cwd ending in /subdir, got: {result.stdout}"


class TestWSLRunnerPathJail:
    """Test path jail enforcement in WSL runner."""

    def test_rejects_path_escape(self, wsl_runner, temp_workspace):
        """Test that path traversal is rejected."""
        result = wsl_runner.run_cmd(
            cmd=["python3", "--version"],
            workspace_root=temp_workspace,
            cwd="../..",
            timeout_s=30,
        )

        assert not result.success
        assert result.error_code == "PATH_ESCAPE"

    def test_rejects_nonexistent_cwd(self, wsl_runner, temp_workspace):
        """Test that nonexistent cwd is rejected."""
        result = wsl_runner.run_cmd(
            cmd=["python3", "--version"],
            workspace_root=temp_workspace,
            cwd="nonexistent",
            timeout_s=30,
        )

        assert not result.success
        assert result.error_code == "NOT_FOUND"


class TestWSLRunnerTimeout:
    """Test timeout behavior in WSL runner."""

    def test_timeout_returns_timeout_code(self, wsl_runner, temp_workspace):
        """Test that timeout returns TIMEOUT error code."""
        # Create a script that runs forever
        script = temp_workspace / "forever.py"
        script.write_text("""
import time
print("started", flush=True)
while True:
    time.sleep(1)
""")

        result = wsl_runner.run_cmd(
            cmd=["python3", "forever.py"],
            workspace_root=temp_workspace,
            timeout_s=2,
        )

        assert not result.success
        assert result.error_code in ("TIMEOUT", "KILL_FAILED"), f"Got error_code: {result.error_code}"
        # Should capture some output before timeout
        # Note: Output may not always be captured depending on timing
