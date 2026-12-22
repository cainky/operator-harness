"""Tests for WSL runner."""

from __future__ import annotations

import subprocess
import sys
import threading
import time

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

    @pytest.mark.parametrize("limit", [0, 1, 16, 128])
    def test_small_output_limit_does_not_hide_cleanup_receipt(self, wsl_runner, temp_workspace, limit):
        result = wsl_runner.run_cmd(
            ["python3", "-c", "print('hello')"], temp_workspace, timeout_s=30, max_output_bytes=limit,
        )
        assert result.success, result.error_message
        assert result.stdout == ("hello\n"[-limit:] if limit else "")
        assert result.stdout_truncated == (limit < 6)

    def test_output_limit_is_applied_before_utf8_decoding(self, wsl_runner, temp_workspace):
        result = wsl_runner.run_cmd(
            ["python3", "-c", "print(chr(233))"], temp_workspace, timeout_s=30, max_output_bytes=2,
        )
        assert result.success, result.error_message
        assert result.stdout == b"\xa9\n".decode("utf-8", errors="replace")
        assert result.stdout_truncated

    @pytest.mark.parametrize("exit_code", [98, 99, 127])
    def test_child_exit_codes_are_not_helper_errors(self, wsl_runner, temp_workspace, exit_code):
        result = wsl_runner.run_cmd(
            ["python3", "-c", f"import sys; sys.exit({exit_code})"], temp_workspace, timeout_s=30,
        )
        assert result.exit_code == exit_code
        assert result.error_code == "COMMAND_FAILED"
        assert result.error_message == f"Command exited with code {exit_code}"

    def test_missing_executable_is_reported_as_not_found(self, wsl_runner, temp_workspace):
        result = wsl_runner.run_cmd(["operator-command-that-does-not-exist"], temp_workspace, timeout_s=30)
        assert result.exit_code == 127
        assert result.error_code == "NOT_FOUND"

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

    def test_normal_exit_kills_background_processes(self, wsl_runner, temp_workspace):
        script = temp_workspace / "spawn_background.py"
        script.write_text(
            "import pathlib, subprocess, sys\n"
            "child_code = \"import pathlib, time\\n"
            "p = pathlib.Path('heartbeat')\\n"
            "while True:\\n"
            " with p.open('a') as f: f.write('x')\\n"
            " time.sleep(0.02)\\n\"\n"
            "child = subprocess.Popen([sys.executable, '-c', child_code], "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
            "start_new_session=True)\n"
            "pathlib.Path('background-child.pid').write_text(str(child.pid))\n",
            encoding="utf-8",
        )
        pid_file = temp_workspace / "background-child.pid"
        heartbeat = temp_workspace / "heartbeat"
        try:
            result = wsl_runner.run_cmd(
                ["python3", "spawn_background.py"], temp_workspace, timeout_s=10
            )
            assert result.success, result.error_message
            assert pid_file.exists()
            time.sleep(0.2)
            first_size = heartbeat.stat().st_size if heartbeat.exists() else 0
            time.sleep(0.2)
            second_size = heartbeat.stat().st_size if heartbeat.exists() else 0
            assert second_size == first_size, "background process survived WSL command"
        finally:
            if pid_file.exists():
                subprocess.run(
                    ["wsl.exe", "-d", wsl_runner.distro, "--", "kill", "-9", pid_file.read_text()],
                    capture_output=True,
                    timeout=5,
                )

    def test_close_cancels_linux_process_group(self, wsl_runner, temp_workspace):
        script = temp_workspace / "cancel_group.py"
        script.write_text(
            "import os, pathlib, subprocess, sys, time\n"
            "child_code = \"import pathlib, time\\np = pathlib.Path('heartbeat')\\n"
            "while True:\\n with p.open('a') as f: f.write('x')\\n time.sleep(0.02)\\n\"\n"
            "child = subprocess.Popen([sys.executable, '-c', child_code], "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
            "start_new_session=True)\n"
            "pathlib.Path('pids').write_text(f'{os.getpid()} {child.pid}')\n"
            "while True: time.sleep(1)\n",
            encoding="utf-8",
        )
        pid_file = temp_workspace / "pids"
        heartbeat = temp_workspace / "heartbeat"
        results = []
        worker = threading.Thread(
            target=lambda: results.append(
                wsl_runner.run_cmd(["python3", "cancel_group.py"], temp_workspace, timeout_s=30)
            )
        )
        worker.start()
        try:
            deadline = time.monotonic() + 10
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert pid_file.exists(), "WSL command did not start"
            assert wsl_runner.close()
            worker.join(timeout=5)
            assert not worker.is_alive()
            assert results and results[0].error_code == "CANCELLED"
            time.sleep(0.2)
            first_size = heartbeat.stat().st_size if heartbeat.exists() else 0
            time.sleep(0.2)
            second_size = heartbeat.stat().st_size if heartbeat.exists() else 0
            assert second_size == first_size, "Linux process group survived WSL cancellation"
        finally:
            for pid in pid_file.read_text().split() if pid_file.exists() else ():
                subprocess.run(
                    ["wsl.exe", "-d", wsl_runner.distro, "--", "kill", "-9", pid],
                    capture_output=True,
                    timeout=5,
                )
            if worker.is_alive():
                wsl_runner.close()
                worker.join(timeout=5)

    def test_helper_death_without_cleanup_receipt_returns_kill_failed(
        self, wsl_runner, temp_workspace
    ):
        result = wsl_runner.run_cmd(
            ["python3", "-c", "import os,signal; os.kill(os.getppid(), signal.SIGKILL)"],
            temp_workspace,
            timeout_s=10,
        )
        assert not result.success
        assert result.error_code == "KILL_FAILED"
        assert "helper exited without its cleanup receipt" in result.error_message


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
        """Timeout cancels the Linux command group and confirms its cleanup."""
        script = temp_workspace / "forever.py"
        script.write_text(
            "import os, pathlib, subprocess, sys, time\n"
            "child_code = \"import pathlib, time\\np = pathlib.Path('heartbeat')\\n"
            "while True:\\n with p.open('a') as f: f.write('x')\\n time.sleep(0.02)\\n\"\n"
            "child = subprocess.Popen([sys.executable, '-c', child_code], "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
            "start_new_session=True)\n"
            "pathlib.Path('child.pid').write_text(str(child.pid))\n"
            "pathlib.Path('forever.pid').write_text(str(os.getpid()))\n"
            "print('started', flush=True)\n"
            "while True: time.sleep(1)\n",
            encoding="utf-8",
        )
        pid_file = temp_workspace / "forever.pid"
        child_pid_file = temp_workspace / "child.pid"
        heartbeat = temp_workspace / "heartbeat"
        try:
            result = wsl_runner.run_cmd(
                cmd=["python3", "forever.py"],
                workspace_root=temp_workspace,
                timeout_s=2,
            )

            assert not result.success
            assert result.error_code == "TIMEOUT"
            time.sleep(0.2)
            first_size = heartbeat.stat().st_size if heartbeat.exists() else 0
            time.sleep(0.2)
            second_size = heartbeat.stat().st_size if heartbeat.exists() else 0
            assert second_size == first_size, "Linux process group survived WSL timeout"
        finally:
            for pid_path in (pid_file, child_pid_file):
                if pid_path.exists():
                    subprocess.run(
                        ["wsl.exe", "-d", wsl_runner.distro, "--", "kill", "-9", pid_path.read_text()],
                        capture_output=True,
                        timeout=5,
                    )
