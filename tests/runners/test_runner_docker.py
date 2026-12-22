"""Tests for Docker runner."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import operator_core.runners.docker.ctl as docker_ctl
from operator_core.runners.docker.ctl import (
    ContainerConfig,
    DockerCtlError,
    _default_user_flag,
    _format_mount_path,
    build_create_argv,
    build_exec_argv,
    ensure_image,
)
from operator_core.runners.docker.detect import docker_available
from operator_core.runners.docker.runner import DockerRunner, _has_external_hard_links

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _docker_reachable() -> bool:
    """Check if Docker daemon is reachable (for skipping integration tests)."""
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=10,
        )
        return result.returncode == 0
    except Exception:
        return False


requires_docker = pytest.mark.skipif(
    not _docker_reachable(),
    reason="Docker daemon not reachable",
)


@pytest.fixture
def temp_workspace(tmp_path):
    """Create a temporary workspace."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace


# ---------------------------------------------------------------------------
# Unit tests - no Docker needed
# ---------------------------------------------------------------------------


class TestFormatMountPath:
    """Test mount path formatting for Docker CLI."""

    def test_resolves_path(self, tmp_path):
        result = _format_mount_path(tmp_path)
        # Should be an absolute path
        assert os.path.isabs(result)

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows-only")
    def test_windows_forward_slashes(self, tmp_path):
        result = _format_mount_path(tmp_path)
        # Should use forward slashes on Windows
        assert "\\" not in result
        # Should still start with drive letter
        assert result[1] == ":"

    @pytest.mark.skipif(sys.platform == "win32", reason="Linux/macOS-only")
    def test_posix_unchanged(self, tmp_path):
        result = _format_mount_path(tmp_path)
        assert result == str(tmp_path.resolve())


class TestDefaultUserFlag:
    """Test platform-specific user flag generation."""

    @pytest.mark.skipif(sys.platform == "win32", reason="Linux/macOS-only")
    def test_linux_uses_current_uid_gid(self):
        result = _default_user_flag()
        assert result == f"{os.getuid()}:{os.getgid()}"

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows-only")
    def test_windows_returns_none(self):
        assert _default_user_flag() is None


def test_docker_exec_reader_start_failure_kills_cli_process(monkeypatch):
    class FakeProcess:
        pid = 43210
        returncode = None

        def __init__(self):
            self.stdout = io.BytesIO()
            self.stderr = io.BytesIO()
            self.killed = False

        def poll(self):
            return self.returncode

        def kill(self):
            self.killed = True
            self.returncode = -9

        def wait(self, timeout=None):
            if self.returncode is None:
                raise subprocess.TimeoutExpired("docker exec", timeout)
            return self.returncode

    proc = FakeProcess()
    monkeypatch.setattr(docker_ctl._subproc, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(
        docker_ctl.threading.Thread,
        "start",
        lambda _thread: (_ for _ in ()).throw(RuntimeError("thread start failed")),
    )

    result = docker_ctl.exec_cmd("container-id", ["echo", "hello"])

    assert proc.killed
    assert result.error_code == "EXECUTION_ERROR"


def test_docker_exec_cancellation_kills_cli_process(monkeypatch):
    import threading

    from operator_core.tools.command import CANCELLED

    class FakeProcess:
        pid = 43211
        returncode = None

        def __init__(self):
            self.stdout = io.BytesIO()
            self.stderr = io.BytesIO()
            self.killed = False

        def poll(self):
            return self.returncode

        def kill(self):
            self.killed = True
            self.returncode = -9

        def wait(self, timeout=None):
            if self.returncode is None:
                raise subprocess.TimeoutExpired("docker exec", timeout)
            return self.returncode

    proc = FakeProcess()
    event = threading.Event()
    event.set()
    monkeypatch.setattr(docker_ctl._subproc, "Popen", lambda *a, **k: proc)

    result = docker_ctl.exec_cmd(
        "container-id", ["sleep", "300"], cancellation_event=event
    )

    assert proc.killed
    assert result.error_code == CANCELLED
    assert result.kill_attempted

def test_docker_exec_does_not_close_stream_with_blocked_reader(monkeypatch):
    import threading

    release = threading.Event()
    readers = []
    proc = MagicMock()
    proc.returncode = 0
    proc.pid = 43212
    proc.poll.return_value = 0
    monkeypatch.setattr(docker_ctl._subproc, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(docker_ctl, "_wait_for_process", lambda *a: "exited")

    def blocked_reader(stream, buffer):
        readers.append(threading.current_thread())
        release.wait()

    monkeypatch.setattr(docker_ctl, "_stream_reader", blocked_reader)
    try:
        result = docker_ctl.exec_cmd("container-id", ["echo", "hello"])
        assert result.error_code == "KILL_FAILED"
        assert not result.success
        assert result.stdout_truncated and result.stderr_truncated
        assert "output cleanup" in result.error_message
        proc.stdout.close.assert_not_called()
        proc.stderr.close.assert_not_called()
    finally:
        release.set()
        for reader in readers:
            reader.join(timeout=2)


class TestBuildCreateArgv:
    """Test docker create argument construction."""

    def test_default_config(self, tmp_path):
        cfg = ContainerConfig(workspace_host=tmp_path)
        argv = build_create_argv(cfg)

        assert argv[0:2] == ["docker", "create"]
        assert "--network" in argv
        assert argv[argv.index("--network") + 1] == "none"
        assert "--cap-drop" in argv
        assert "ALL" in argv
        assert "--security-opt" in argv
        assert "no-new-privileges" in argv
        assert "--read-only" in argv
        assert argv[argv.index("--cpus") + 1] == "2"
        assert argv[argv.index("--memory") + 1] == "2g"
        assert argv[argv.index("--memory-swap") + 1] == "2g"
        assert argv[argv.index("--pids-limit") + 1] == "512"
        # A lease watchdog is PID 1 and the daemon removes the container on exit.
        assert "--rm" in argv
        assert argv[-3:-1] == ["sh", "-c"]
        assert "operator-harness-lease/heartbeat" in argv[-1]

    def test_non_root_on_linux(self, tmp_path):
        """On Linux, --user should be set with caller's UID:GID."""
        cfg = ContainerConfig(workspace_host=tmp_path, allow_root=False)
        argv = build_create_argv(cfg)

        if sys.platform != "win32":
            assert "--user" in argv
            idx = argv.index("--user")
            expected = f"{os.getuid()}:{os.getgid()}"
            assert argv[idx + 1] == expected
        else:
            # On Windows, --user is skipped even with allow_root=False
            assert "--user" not in argv

    def test_workspace_mount_uses_formatted_path(self, tmp_path):
        cfg = ContainerConfig(workspace_host=tmp_path)
        argv = build_create_argv(cfg)

        mount_args = [argv[i + 1] for i, v in enumerate(argv) if v == "-v"]
        workspace_mount = [m for m in mount_args if "/workspace" in m]
        assert len(workspace_mount) == 1

        # Split on ":/workspace" to avoid breaking on drive letter colon
        mount_src = workspace_mount[0].split(":/workspace")[0]
        expected = _format_mount_path(tmp_path)
        assert mount_src == expected

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows-only")
    def test_mount_path_no_backslashes_on_windows(self, tmp_path):
        """Mount path should not contain backslashes on Windows."""
        cfg = ContainerConfig(workspace_host=tmp_path)
        argv = build_create_argv(cfg)

        mount_args = [argv[i + 1] for i, v in enumerate(argv) if v == "-v"]
        for mount in mount_args:
            # Split on container path to get host portion
            src = mount.split(":/workspace")[0]
            assert "\\" not in src

    def test_custom_network(self, tmp_path):
        cfg = ContainerConfig(workspace_host=tmp_path, network="bridge")
        argv = build_create_argv(cfg)

        idx = argv.index("--network")
        assert argv[idx + 1] == "bridge"

    def test_resource_limits(self, tmp_path):
        cfg = ContainerConfig(
            workspace_host=tmp_path,
            cpus="1.5",
            memory="512m",
            pids_limit=100,
        )
        argv = build_create_argv(cfg)

        assert "--cpus" in argv
        assert "1.5" in argv
        assert "--memory" in argv
        assert "512m" in argv
        assert argv[argv.index("--memory-swap") + 1] == "512m"
        assert "--pids-limit" in argv
        assert "100" in argv

    def test_unlimited_memory_does_not_set_a_swap_limit(self, tmp_path):
        cfg = ContainerConfig(workspace_host=tmp_path, memory=None)
        argv = build_create_argv(cfg)

        assert "--memory" not in argv
        assert "--memory-swap" not in argv

    @pytest.mark.parametrize("image", ["--privileged", "", "bad\x00image"])
    def test_rejects_invalid_or_option_shaped_image_refs(self, tmp_path, image):
        from operator_core.runners.docker.ctl import DockerCtlError

        with pytest.raises(DockerCtlError, match="Docker image"):
            build_create_argv(ContainerConfig(workspace_host=tmp_path, image=image))

    def test_writable_root(self, tmp_path):
        cfg = ContainerConfig(workspace_host=tmp_path, readonly_root=False)
        argv = build_create_argv(cfg)

        assert "--read-only" not in argv
        assert "--tmpfs" not in argv

    def test_allow_root(self, tmp_path):
        cfg = ContainerConfig(workspace_host=tmp_path, allow_root=True)
        argv = build_create_argv(cfg)

        assert "--user" not in argv

    def test_readonly_workspace_and_explicit_user(self, tmp_path):
        cfg = ContainerConfig(workspace_host=tmp_path, readonly_workspace=True,
                              user="65534:65534")
        argv = build_create_argv(cfg)
        assert any(arg.endswith(":/workspace:ro") for arg in argv)
        assert argv[argv.index("--user") + 1] == "65534:65534"

    def test_readonly_creates_tmpfs(self, tmp_path):
        cfg = ContainerConfig(workspace_host=tmp_path, readonly_root=True)
        argv = build_create_argv(cfg)

        assert "--tmpfs" in argv
        tmpfs_idx = argv.index("--tmpfs")
        assert "/tmp:" in argv[tmpfs_idx + 1]

    def test_custom_image(self, tmp_path):
        cfg = ContainerConfig(workspace_host=tmp_path, image="ubuntu:22.04")
        argv = build_create_argv(cfg)

        assert "ubuntu:22.04" in argv

    def test_create_name_is_explicit_and_validated(self, tmp_path):
        cfg = ContainerConfig(workspace_host=tmp_path)
        argv = build_create_argv(cfg, "operator-harness-0123456789abcdef")

        assert argv[argv.index("--name") + 1] == "operator-harness-0123456789abcdef"
        with pytest.raises(DockerCtlError, match="container name"):
            build_create_argv(cfg, "--rm")

    def test_create_timeout_is_marked_as_possibly_created(self, tmp_path):
        with patch(
            "operator_core.runners.docker.ctl._subproc.run",
            side_effect=subprocess.TimeoutExpired(["docker", "create"], 60),
        ) as mock_run:
            with pytest.raises(DockerCtlError, match="timed out") as caught:
                docker_ctl.create_container(
                    ContainerConfig(workspace_host=tmp_path),
                    name="operator-harness-0123456789abcdef",
                )

        assert caught.value.may_have_created
        argv = mock_run.call_args.args[0]
        assert argv[argv.index("--name") + 1] == "operator-harness-0123456789abcdef"

    @pytest.mark.parametrize("returncode,stdout", [
        (1, ""), (0, "a" * 63), (0, "g" * 64), (0, "a" * 64 + "\nextra"),
    ])
    def test_unreliable_create_response_is_marked_as_possibly_created(self, tmp_path, returncode, stdout):
        response = subprocess.CompletedProcess(["docker", "create"], returncode, stdout, "connection lost")
        with patch("operator_core.runners.docker.ctl._subproc.run", return_value=response):
            with pytest.raises(DockerCtlError) as caught:
                docker_ctl.create_container(ContainerConfig(workspace_host=tmp_path))
        assert caught.value.may_have_created

    def test_create_accepts_full_container_id(self, tmp_path):
        response = subprocess.CompletedProcess(["docker", "create"], 0, "a" * 64 + "\n", "")
        with patch("operator_core.runners.docker.ctl._subproc.run", return_value=response):
            assert docker_ctl.create_container(ContainerConfig(workspace_host=tmp_path)) == "a" * 64

    @pytest.mark.parametrize("error", [PermissionError, FileNotFoundError])
    def test_create_os_error_is_marked_as_possibly_created(self, tmp_path, error):
        with patch(
            "operator_core.runners.docker.ctl._subproc.run",
            side_effect=error("sensitive operating system detail"),
        ):
            with pytest.raises(DockerCtlError, match=f"docker create.*{error.__name__}") as caught:
                docker_ctl.create_container(ContainerConfig(workspace_host=tmp_path))

        assert caught.value.may_have_created
        assert "sensitive operating system detail" not in str(caught.value)

    def test_create_argv_carries_the_lease_claim_label(self, tmp_path):
        argv = build_create_argv(
            ContainerConfig(workspace_host=tmp_path, lease_id="a" * 32),
            name="operator-harness-0123456789abcdef0123456789abcdef",
        )

        assert argv[argv.index("--label") + 1] == f"operator-harness.lease={'a' * 32}"

    def test_create_argv_rejects_malformed_lease_claim(self, tmp_path):
        with pytest.raises(DockerCtlError, match="lease claim ID"):
            build_create_argv(ContainerConfig(workspace_host=tmp_path, lease_id="../claim"))

    @pytest.mark.parametrize(("missing_is_success", "expected"), [(True, True), (False, False)])
    def test_remove_missing_container_is_configurable(self, missing_is_success, expected):
        result = subprocess.CompletedProcess(
            args=["docker", "rm"], returncode=1, stdout="", stderr="Error: No such container: pending"
        )
        with patch("operator_core.runners.docker.ctl._subproc.run", return_value=result):
            assert docker_ctl.rm_container("pending", missing_is_success=missing_is_success) is expected

    def test_remove_confirms_container_disappeared_after_auto_remove_race(self):
        removal = subprocess.CompletedProcess(
            args=["docker", "rm"], returncode=1, stdout="",
            stderr="Error: removal of container abc is already in progress",
        )
        inspect = subprocess.CompletedProcess(
            args=["docker", "inspect"], returncode=1, stdout="",
            stderr="Error: No such object: abc",
        )
        with patch(
            "operator_core.runners.docker.ctl._subproc.run", side_effect=[removal, inspect]
        ) as mock_run:
            assert docker_ctl.rm_container("abc")

        assert mock_run.call_count == 2
        assert mock_run.call_args_list[1].args[0] == [
            "docker", "inspect", "--type", "container", "abc"
        ]

    def test_remove_waits_for_auto_remove_to_finish(self):
        removal = subprocess.CompletedProcess(
            args=["docker", "rm"], returncode=1, stdout="",
            stderr="Error: removal of container abc is already in progress",
        )
        present = subprocess.CompletedProcess(
            args=["docker", "inspect"], returncode=0, stdout="[{\"Id\":\"abc\"}]", stderr="",
        )
        missing = subprocess.CompletedProcess(
            args=["docker", "inspect"], returncode=1, stdout="",
            stderr="Error: No such object: abc",
        )
        with patch(
            "operator_core.runners.docker.ctl._subproc.run", side_effect=[removal, present, missing]
        ) as mock_run:
            with patch("operator_core.runners.docker.ctl.time.sleep"):
                assert docker_ctl.rm_container("abc")

        assert mock_run.call_count == 3

    @pytest.mark.parametrize("missing_is_success", [True, False])
    def test_remove_does_not_claim_success_while_container_still_exists(
        self, missing_is_success, monkeypatch
    ):
        monkeypatch.setattr(docker_ctl, "_REMOVE_CONFIRM_TIMEOUT_S", 0.0)
        removal = subprocess.CompletedProcess(
            args=["docker", "rm"], returncode=1, stdout="",
            stderr="Error: removal of container abc is already in progress",
        )
        inspect = subprocess.CompletedProcess(
            args=["docker", "inspect"], returncode=0, stdout="[{\"Id\":\"abc\"}]", stderr="",
        )
        with patch(
            "operator_core.runners.docker.ctl._subproc.run", side_effect=[removal, inspect]
        ) as mock_run:
            assert not docker_ctl.rm_container("abc", missing_is_success=missing_is_success)

        assert mock_run.call_count == (2 if missing_is_success else 1)


class TestBuildExecArgv:
    """Test docker exec argument construction."""

    def test_basic_exec(self):
        argv = build_exec_argv("abc123", ["ls", "-la"])

        assert argv[0:2] == ["docker", "exec"]
        assert "-w" in argv
        assert "/workspace" in argv
        assert "abc123" in argv
        assert argv[-2:] == ["ls", "-la"]

    def test_custom_workdir(self):
        argv = build_exec_argv("abc123", ["pwd"], workdir="/workspace/src")

        idx = argv.index("-w")
        assert argv[idx + 1] == "/workspace/src"

    def test_env_vars(self):
        argv = build_exec_argv(
            "abc123", ["env"], env={"FOO": "bar", "BAZ": "qux"}
        )

        env_pairs = []
        for i, v in enumerate(argv):
            if v == "-e" and i + 1 < len(argv):
                env_pairs.append(argv[i + 1])

        assert "BAZ=qux" in env_pairs
        assert "FOO=bar" in env_pairs

    def test_env_sorted(self):
        """Env vars should be sorted for deterministic argv."""
        argv = build_exec_argv(
            "abc123", ["env"], env={"Z": "1", "A": "2"}
        )

        env_indices = [i for i, v in enumerate(argv) if v == "-e"]
        assert len(env_indices) == 2
        assert argv[env_indices[0] + 1] == "A=2"
        assert argv[env_indices[1] + 1] == "Z=1"

    def test_no_env_leakage(self):
        """Env vars should not persist between separate build_exec_argv calls."""
        argv1 = build_exec_argv("abc123", ["env"], env={"SECRET": "val"})
        argv2 = build_exec_argv("abc123", ["env"])

        assert "-e" in argv1
        assert "-e" not in argv2


class TestDockerRunnerPathMapping:
    """Test path translation from host to container."""

    def test_dot_cwd_maps_to_workspace(self, temp_workspace):
        runner = DockerRunner.__new__(DockerRunner)
        result = runner._host_cwd_to_container(".", temp_workspace)
        assert result == "/workspace"

    def test_subdir_maps_correctly(self, temp_workspace):
        subdir = temp_workspace / "src" / "app"
        subdir.mkdir(parents=True)

        runner = DockerRunner.__new__(DockerRunner)
        result = runner._host_cwd_to_container("src/app", temp_workspace)
        assert result == "/workspace/src/app"

    def test_dot_dot_rejected(self, temp_workspace):
        runner = DockerRunner.__new__(DockerRunner)
        with pytest.raises(ValueError):
            runner._host_cwd_to_container("../escape", temp_workspace)

    @pytest.mark.parametrize("cleanup_ok, expected", [(True, "TIMEOUT"), (False, "KILL_FAILED")])
    def test_expired_setup_never_starts_command_and_cleans_container(
        self, temp_workspace, cleanup_ok, expected
    ):
        import time

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None

        def slow_setup(_workspace):
            time.sleep(0.08)
            runner._container_id = "created-id"
            return runner._container_id

        def clean():
            runner._container_id = None
            return cleanup_ok

        with patch.object(runner, "_ensure_container", side_effect=slow_setup), \
             patch.object(runner, "cleanup_container", side_effect=clean) as cleanup, \
             patch("operator_core.runners.docker.runner.exec_cmd") as execute:
            result = runner.run_cmd(["touch", "late"], temp_workspace, timeout_s=0.02)

        assert result.error_code == expected
        execute.assert_not_called()
        cleanup.assert_called_once()

    def test_waiting_for_runner_counts_toward_timeout(self, temp_workspace):
        import threading

        from operator_core.tools.command import TIMEOUT

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._run_lock = threading.RLock()
        runner._run_lock.acquire()
        results = []
        try:
            with patch.object(runner, "_ensure_container") as setup:
                worker = threading.Thread(target=lambda: results.append(
                    runner.run_cmd(["touch", "late"], temp_workspace, timeout_s=0.05)
                ))
                worker.start()
                worker.join(timeout=1)
                assert not worker.is_alive()
                assert results[0].error_code == TIMEOUT
                setup.assert_not_called()
        finally:
            runner._run_lock.release()

    def test_setup_time_reduces_command_timeout(self, temp_workspace):
        import time

        from operator_core.tools.command import CmdResult

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None

        def slow_setup(_workspace):
            time.sleep(0.05)
            return "created-id"

        with patch.object(runner, "_ensure_container", side_effect=slow_setup), \
             patch.object(runner, "cleanup_container", return_value=True), \
             patch("operator_core.runners.docker.runner.exec_cmd",
                   return_value=CmdResult(success=True, exit_code=0)) as execute:
            result = runner.run_cmd(["true"], temp_workspace, timeout_s=1)

        assert result.success
        assert 0 < execute.call_args.kwargs["timeout_s"] < 0.98

    def test_waiting_command_observes_cancellation(self, temp_workspace):
        import threading

        from operator_core.tools.command import CANCELLED

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._run_lock = threading.RLock()
        runner._run_lock.acquire()
        cancelled = threading.Event()
        results = []
        worker = threading.Thread(target=lambda: results.append(
            runner.run_cmd(["true"], temp_workspace, timeout_s=3, cancellation_event=cancelled)
        ))
        try:
            worker.start()
            cancelled.set()
            worker.join(timeout=1)
            assert not worker.is_alive()
            assert results[0].error_code == CANCELLED
        finally:
            runner._run_lock.release()
            worker.join(timeout=3)

    def test_concurrent_commands_do_not_share_ephemeral_container_lifecycle(
        self, temp_workspace
    ):
        import threading

        from operator_core.runners.docker import runner as docker_runner
        from operator_core.tools.command import CmdResult

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        first_exec_entered = threading.Event()
        release_first_exec = threading.Event()
        second_exec_entered = threading.Event()
        results = []

        def exec_command(*, container_id, cmd, **_kwargs):
            if cmd == ["first"]:
                first_exec_entered.set()
                assert release_first_exec.wait(timeout=3)
            else:
                second_exec_entered.set()
            return CmdResult(success=True, exit_code=0, stdout=container_id, duration_ms=1)

        with patch.object(runner, "_ensure_container", side_effect=["first-id", "second-id"]), \
             patch.object(runner, "cleanup_container", return_value=True), \
             patch.object(docker_runner, "exec_cmd", side_effect=exec_command):
            first = threading.Thread(target=lambda: results.append(
                runner.run_cmd(["first"], temp_workspace)
            ))
            second = threading.Thread(target=lambda: results.append(
                runner.run_cmd(["second"], temp_workspace)
            ))
            first.start()
            assert first_exec_entered.wait(timeout=3)
            second.start()
            try:
                assert not second_exec_entered.wait(timeout=0.1)
            finally:
                release_first_exec.set()
            first.join(timeout=3)
            second.join(timeout=3)

        assert not first.is_alive()
        assert not second.is_alive()
        assert second_exec_entered.is_set()
        assert [result.stdout for result in results] == ["first-id", "second-id"]


class TestDockerRunnerClose:
    """Test cleanup behavior."""

    def test_close_cancels_active_command_and_prevents_reuse(self, temp_workspace):
        import threading

        from operator_core.tools.command import CANCELLED, CmdResult

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "running-container"
        runner._workspace_root = temp_workspace
        entered = threading.Event()
        results = []

        def execute(**kwargs):
            entered.set()
            assert kwargs["cancellation_event"].shutdown.wait(timeout=3)
            assert kwargs["cancellation_event"].is_set()
            return CmdResult(success=False, error_code=CANCELLED)

        with patch.object(runner, "_ensure_container", return_value="running-container"), \
             patch("operator_core.runners.docker.runner.exec_cmd", side_effect=execute), \
             patch("operator_core.runners.docker.runner.kill_container"), \
             patch("operator_core.runners.docker.runner.rm_container", return_value=True):
            worker = threading.Thread(target=lambda: results.append(runner.run_cmd(["sleep"], temp_workspace)))
            worker.start()
            assert entered.wait(timeout=3)
            assert runner.close()
            worker.join(timeout=3)
            assert not worker.is_alive()
            assert results[0].error_code == CANCELLED
            assert runner.run_cmd(["true"], temp_workspace).error_code == CANCELLED
            assert runner._container_id is None

    def test_close_reports_unfinished_cleanup_and_late_success_is_cancelled(self, temp_workspace):
        import threading

        from operator_core.tools.command import CANCELLED, CmdResult

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "running-container"
        runner._workspace_root = temp_workspace
        entered = threading.Event()
        release = threading.Event()
        results = []

        def execute(**kwargs):
            entered.set()
            assert release.wait(timeout=3)
            return CmdResult(success=True, exit_code=0)

        with patch.object(runner, "_ensure_container", return_value="running-container"), \
             patch("operator_core.runners.docker.runner._CLOSE_WAIT_S", 0.05), \
             patch("operator_core.runners.docker.runner.exec_cmd", side_effect=execute), \
             patch("operator_core.runners.docker.runner.kill_container"), \
             patch("operator_core.runners.docker.runner.rm_container", return_value=True):
            worker = threading.Thread(target=lambda: results.append(runner.run_cmd(["sleep"], temp_workspace)))
            worker.start()
            assert entered.wait(timeout=3)
            try:
                assert not runner.close()
            finally:
                release.set()
                worker.join(timeout=3)
            assert not worker.is_alive()
            assert results[0].error_code == CANCELLED
            assert not results[0].success
            assert runner.close()

    def test_close_waits_for_inflight_container_creation(self, temp_workspace):
        import threading

        from operator_core.tools.command import CmdResult

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._workspace_root = None
        runner._pending_create = False
        runner._lease = None
        runner._run_lock = threading.RLock()
        create_entered = threading.Event()
        release_create = threading.Event()
        close_returned = threading.Event()
        results = []

        def create(_workspace):
            create_entered.set()
            assert release_create.wait(timeout=3)
            runner._container_id = "created-during-close"
            runner._workspace_root = temp_workspace
            return runner._container_id

        with patch.object(runner, "_ensure_container", side_effect=create), \
             patch("operator_core.runners.docker.runner.exec_cmd",
                   return_value=CmdResult(success=True, duration_ms=1)), \
             patch("operator_core.runners.docker.runner.kill_container"), \
             patch("operator_core.runners.docker.runner.rm_container", return_value=True):
            worker = threading.Thread(target=lambda: results.append(
                runner.run_cmd(["true"], temp_workspace)
            ))
            closer = threading.Thread(target=lambda: (
                results.append(runner.close()), close_returned.set()
            ))
            worker.start()
            assert create_entered.wait(timeout=3)
            closer.start()
            assert not close_returned.wait(timeout=0.1)
            release_create.set()
            worker.join(timeout=3)
            closer.join(timeout=3)

        assert not worker.is_alive()
        assert not closer.is_alive()
        assert close_returned.is_set()
        assert runner._container_id is None
        assert any(getattr(result, "error_code", None) == "CANCELLED" for result in results)
        assert True in results

    def test_close_noop_when_no_container(self):
        """close() should not fail when no container was ever created."""
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._workspace_root = None
        assert runner.close()

    @patch("operator_core.runners.docker.runner.rm_container", return_value=True)
    @patch("operator_core.runners.docker.runner.kill_container")
    def test_close_kills_and_removes(self, mock_kill, mock_rm):
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "abc123def456"
        runner._workspace_root = Path("/tmp/ws")

        assert runner.close()

        mock_kill.assert_called_once_with("abc123def456")
        mock_rm.assert_called_once_with("abc123def456")
        assert runner._container_id is None

    @patch("operator_core.runners.docker.runner.rm_container", side_effect=Exception("boom"))
    @patch("operator_core.runners.docker.runner.kill_container", side_effect=Exception("boom"))
    def test_close_never_raises(self, mock_kill, mock_rm):
        """close() must swallow exceptions."""
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "abc123def456"
        runner._workspace_root = Path("/tmp/ws")

        assert not runner.close()
        assert runner._container_id == "abc123def456"

    def test_failed_removal_is_reported_and_retained_for_retry(self):
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "abc123def456"
        runner._workspace_root = Path("/tmp/ws")

        with patch("operator_core.runners.docker.runner.kill_container"), \
             patch("operator_core.runners.docker.runner.rm_container", return_value=False):
            assert not runner.close()

        assert runner._container_id == "abc123def456"

    @pytest.mark.parametrize("removal_result", [None, False, 0, 1, "yes"])
    def test_invalid_removal_result_does_not_discard_container_handle(self, removal_result):
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "abc123def456"
        runner._workspace_root = Path("/tmp/ws")
        try:
            with patch("operator_core.runners.docker.runner.kill_container"), \
                 patch("operator_core.runners.docker.runner.rm_container", return_value=removal_result):
                assert runner.close() is False
            assert runner._container_id == "abc123def456"
        finally:
            runner._container_id = None


class TestDockerRunnerCrashRecovery:
    """Test disposal and fresh-container creation."""

    def test_failed_lease_directory_removal_can_be_retried(self):
        from operator_core.runners.docker.runner import _ContainerLease

        lease = _ContainerLease()
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._lease = lease
        try:
            with patch("operator_core.runners.docker.runner.remove_lease_root", return_value=False):
                assert runner.close() is False
                assert runner._lease is lease
            assert lease.root.exists()
            assert runner.close() is True
            assert runner._lease is None
            assert not lease.root.exists()
        finally:
            lease.stop()

    def test_lease_thread_construction_failure_releases_claim(self):
        from operator_core.runners.docker.claim import ContainerClaim, remove_lease_root
        from operator_core.runners.docker.runner import _ContainerLease

        claims = []
        create = ContainerClaim.create

        def capture(claim_id):
            claim = create(claim_id)
            claims.append((claim_id, claim))
            return claim

        try:
            with patch.object(ContainerClaim, "create", side_effect=capture), \
                 patch("operator_core.runners.docker.runner.threading.Thread",
                       side_effect=RuntimeError("thread creation failed")):
                with pytest.raises(RuntimeError, match="thread creation failed"):
                    _ContainerLease()
            assert claims[0][1]._released
            assert not claims[0][1].path.parent.exists()
        finally:
            for claim_id, claim in claims:
                claim.release(remove=True)
                remove_lease_root(claim_id)

    def test_definite_create_failure_retains_unstopped_lease(self, tmp_path):
        from operator_core.runners.docker.runner import DockerCleanupError

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._workspace_root = None
        runner._lease = None
        runner.image = "test"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True
        lease = MagicMock(root=tmp_path, claim_id="a" * 32)
        lease.stop.side_effect = [False, True]
        with patch.object(runner, "_reap_orphaned_created_containers"), \
             patch("operator_core.runners.docker.runner.ensure_image"), \
             patch("operator_core.runners.docker.runner._ContainerLease", return_value=lease), \
             patch("operator_core.runners.docker.runner.create_container",
                   side_effect=DockerCtlError("create failed")):
            with pytest.raises(DockerCleanupError, match="lease"):
                runner._create_fresh_container(tmp_path)
        assert runner._lease is lease
        assert runner.close()
        assert runner._lease is None

    @pytest.mark.parametrize("stop_fails", [False, True])
    def test_pre_create_failure_cleans_or_retains_lease(self, tmp_path, stop_fails):
        from operator_core.runners.docker.runner import DockerCleanupError, _ContainerLease

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._workspace_root = None
        runner._lease = None
        runner.image = "test"
        lease = _ContainerLease()
        original_stop = lease.stop
        try:
            with patch.object(runner, "_reap_orphaned_created_containers"), \
                 patch("operator_core.runners.docker.runner.ensure_image"), \
                 patch("operator_core.runners.docker.runner._ContainerLease", return_value=lease), \
                 patch("operator_core.runners.docker.runner._format_mount_path",
                       side_effect=RuntimeError("pre-create failure")), \
                 patch.object(lease, "stop", return_value=False) if stop_fails else \
                 patch.object(lease, "stop", wraps=original_stop):
                with pytest.raises(DockerCleanupError if stop_fails else RuntimeError):
                    runner._create_fresh_container(tmp_path)
            if stop_fails:
                assert runner._lease is lease
                assert lease.root.exists()
                assert runner.close()
            else:
                assert runner._lease is None
            assert not lease.root.exists()
        finally:
            runner._container_id = None
            original_stop()

    def test_failed_removal_retains_lease_until_retry_succeeds(self, tmp_path):
        from operator_core.runners.docker.claim import ContainerClaim
        from operator_core.runners.docker.runner import _ContainerLease

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "synthetic-id"
        runner._workspace_root = tmp_path
        runner._pending_create = False
        lease = _ContainerLease()
        runner._lease = lease
        try:
            with patch("operator_core.runners.docker.runner.kill_container"), \
                 patch("operator_core.runners.docker.runner.rm_container", side_effect=[False, True]):
                assert not runner.cleanup_container()
                assert runner._lease is lease
                assert ContainerClaim.try_acquire(lease.claim_id) is None
                assert runner.cleanup_container()
            assert runner._lease is None
            assert not lease.root.exists()
        finally:
            runner._container_id = None
            lease.stop()

    def test_close_reports_unstopped_lease_and_retries(self):
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        lease = MagicMock()
        lease.stop.side_effect = [False, True]
        runner._lease = lease

        assert runner.close() is False
        assert runner._lease is lease
        assert runner.close() is True
        assert runner._lease is None
        assert lease.stop.call_count == 2

    def test_unstopped_lease_blocks_new_container(self, tmp_path):
        from operator_core.runners.docker.runner import DockerCleanupError

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._lease = MagicMock()
        runner._lease.stop.return_value = False
        with patch.object(runner, "_create_fresh_container") as create:
            with pytest.raises(DockerCleanupError):
                runner._ensure_container(tmp_path)
        create.assert_not_called()
        runner._lease = None

    @pytest.mark.parametrize("phase", ["leftover", "create", "unexpected_create", "start"])
    def test_setup_cleanup_exception_reports_kill_failed(self, tmp_path, phase):
        from operator_core.tools.command import KILL_FAILED

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "old_id" if phase == "leftover" else None
        runner._workspace_root = None
        runner.image = "test"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True
        create_failure = (RuntimeError("unexpected") if phase == "unexpected_create"
                          else DockerCtlError("lost response", may_have_created=True))
        try:
            with patch.object(runner, "_reap_orphaned_created_containers"), \
                 patch.object(runner, "cleanup_container", side_effect=RuntimeError("private")), \
                 patch("operator_core.runners.docker.runner.ensure_image"), \
                 patch("operator_core.runners.docker.runner.create_container",
                       side_effect=create_failure if phase in ("create", "unexpected_create") else None,
                       return_value="created_id"), \
                 patch("operator_core.runners.docker.runner.start_container",
                       side_effect=RuntimeError("start failed")):
                result = runner.run_cmd(["echo", "ok"], tmp_path)
            assert result.error_code == KILL_FAILED
            assert not result.success
            assert runner._container_id is not None
            assert "private" not in result.error_message
        finally:
            runner._container_id = None
            runner._stop_lease()

    def test_create_decode_error_keeps_uncertain_cleanup_handle(self, tmp_path):
        from operator_core.tools.command import KILL_FAILED

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._workspace_root = None
        runner.image = "test"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True
        decode_error = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid")
        try:
            with patch.object(runner, "_reap_orphaned_created_containers"), \
                 patch("operator_core.runners.docker.runner.ensure_image"), \
                 patch("operator_core.runners.docker.ctl._subproc.run", side_effect=decode_error), \
                 patch("operator_core.runners.docker.runner.rm_container", return_value=False):
                result = runner.run_cmd(["echo", "ok"], tmp_path)
            assert result.error_code == KILL_FAILED
            assert runner._container_id.startswith("operator-harness-")
            assert runner._pending_create
        finally:
            runner._container_id = None
            runner._stop_lease()

    @pytest.mark.parametrize("returncode,stdout", [(1, ""), (0, "truncated-id")])
    def test_unreliable_create_response_retains_generated_cleanup_name(self, tmp_path, returncode, stdout):
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._workspace_root = None
        runner.image = "python:3.11-slim"
        runner.network = "none"
        runner.cpus = runner.memory = runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True
        response = subprocess.CompletedProcess(["docker", "create"], returncode, stdout, "connection lost")
        try:
            with patch.object(runner, "_reap_orphaned_created_containers"), \
                 patch("operator_core.runners.docker.runner.ensure_image"), \
                 patch("operator_core.runners.docker.ctl._subproc.run", return_value=response), \
                 patch("operator_core.runners.docker.runner.rm_container", return_value=False) as remove:
                result = runner.run_cmd(["echo", "ok"], tmp_path)
            assert result.error_code == "KILL_FAILED"
            assert runner._container_id.startswith("operator-harness-")
            assert runner._pending_create
            remove.assert_called_once_with(runner._container_id, missing_is_success=False)
        finally:
            runner._container_id = None
            runner._stop_lease()

    @patch("operator_core.runners.docker.runner.rm_container", return_value=False)
    @patch("operator_core.runners.docker.ctl._subproc.run", side_effect=PermissionError("private"))
    @patch("operator_core.runners.docker.runner.ensure_image")
    @patch("operator_core.runners.docker.runner.DockerRunner._reap_orphaned_created_containers")
    def test_create_os_error_keeps_cleanup_handle(
        self, mock_reap, mock_image, mock_run, mock_rm, tmp_path
    ):
        from operator_core.runners.docker.runner import DockerCleanupError

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._workspace_root = None
        runner.image = "python:3.11-slim"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True

        with pytest.raises(DockerCleanupError, match="create response was lost"):
            runner._create_fresh_container(tmp_path)

        assert runner._container_id.startswith("operator-harness-")
        assert runner._pending_create
        mock_rm.assert_called_once_with(runner._container_id, missing_is_success=False)
        with patch("operator_core.runners.docker.runner.rm_container", return_value=True):
            assert runner.close()

    @patch("operator_core.runners.docker.runner.rm_container", return_value=False)
    @patch("operator_core.runners.docker.runner.create_container",
           side_effect=DockerCtlError("docker create timed out", may_have_created=True))
    @patch("operator_core.runners.docker.runner.ensure_image")
    def test_uncertain_create_retains_name_and_blocks_until_cleanup(
        self, mock_image, mock_create, mock_rm, tmp_path
    ):
        from operator_core.runners.docker.runner import DockerCleanupError

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._workspace_root = None
        runner.image = "python:3.11-slim"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True
        workspace = tmp_path / "ws"
        workspace.mkdir()

        with pytest.raises(DockerCleanupError, match="create response was lost"):
            runner._create_fresh_container(workspace)

        assert runner._container_id.startswith("operator-harness-")
        assert runner._pending_create
        mock_create.assert_called_once()
        mock_rm.assert_called_once_with(runner._container_id, missing_is_success=False)

        with patch(
            "operator_core.runners.docker.runner.rm_container", return_value=True
        ) as retry_rm, patch("operator_core.runners.docker.runner.kill_container") as kill:
            assert runner.close()

        retry_rm.assert_called_once_with(runner._container_id or mock_create.call_args.kwargs["name"], missing_is_success=False)
        kill.assert_not_called()
        assert runner._container_id is None
        assert not runner._pending_create

    @patch("operator_core.runners.docker.runner.rm_container", return_value=True)
    @patch("operator_core.runners.docker.runner.kill_container")
    @patch("operator_core.runners.docker.runner.start_container", side_effect=RuntimeError("start timed out"))
    @patch("operator_core.runners.docker.runner.create_container", return_value="created_id")
    @patch("operator_core.runners.docker.runner.ensure_image")
    def test_start_failure_removes_created_container(
        self, mock_image, mock_create, mock_start, mock_kill, mock_rm, tmp_path
    ):
        from operator_core.runners.docker.runner import DockerRunnerError

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._workspace_root = None
        runner.image = "python:3.11-slim"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True
        workspace = tmp_path / "ws"
        workspace.mkdir()

        with pytest.raises(DockerRunnerError, match="start timed out"):
            runner._create_fresh_container(workspace)

        assert runner._container_id is None
        mock_kill.assert_called_once_with("created_id")
        mock_rm.assert_called_once_with("created_id")

    @patch("operator_core.runners.docker.runner.rm_container", return_value=False)
    @patch("operator_core.runners.docker.runner.kill_container")
    @patch("operator_core.runners.docker.runner.start_container", side_effect=RuntimeError("start timed out"))
    @patch("operator_core.runners.docker.runner.create_container", return_value="created_id")
    @patch("operator_core.runners.docker.runner.ensure_image")
    def test_start_and_removal_failure_retains_id_and_reports_kill_failed(
        self, mock_image, mock_create, mock_start, mock_kill, mock_rm, tmp_path
    ):
        from operator_core.runners.docker.runner import DockerCleanupError

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._workspace_root = None
        runner.image = "python:3.11-slim"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True
        workspace = tmp_path / "ws"
        workspace.mkdir()

        with pytest.raises(DockerCleanupError, match="removal .* could not be confirmed"):
            runner._create_fresh_container(workspace)

        assert runner._container_id == "created_id"
        mock_kill.assert_called_once_with("created_id")
        mock_rm.assert_called_once_with("created_id")

    @patch("operator_core.runners.docker.runner.rm_container", return_value=True)
    @patch("operator_core.runners.docker.runner.start_container")
    @patch("operator_core.runners.docker.runner.create_container", return_value="new_container_id")
    @patch("operator_core.runners.docker.runner.ensure_image")
    def test_recreates_leftover_container(
        self, mock_image, mock_create, mock_start, mock_rm, tmp_path
    ):
        """Any leftover container is removed before creating a fresh one."""
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "dead_container"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        runner._workspace_root = workspace
        runner.image = "python:3.11-slim"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True

        cid = runner._ensure_container(workspace)

        assert cid == "new_container_id"
        mock_rm.assert_called_once_with("dead_container")
        mock_create.assert_called_once()
        mock_start.assert_called_once_with("new_container_id")

    @patch("operator_core.runners.docker.runner.rm_container", return_value=True)
    @patch("operator_core.runners.docker.runner.start_container")
    @patch("operator_core.runners.docker.runner.create_container", return_value="fresh_id")
    @patch("operator_core.runners.docker.runner.ensure_image")
    def test_always_replaces_live_container(
        self, mock_image, mock_create, mock_start, mock_rm, tmp_path
    ):
        """A live container is also discarded before a new command."""
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "live_container"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        runner._workspace_root = workspace
        runner.image = "python:3.11-slim"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True

        cid = runner._ensure_container(workspace)

        assert cid == "fresh_id"
        mock_rm.assert_called_once_with("live_container")
        mock_create.assert_called_once()

    @patch("operator_core.runners.docker.runner.rm_container", return_value=False)
    @patch("operator_core.runners.docker.runner.kill_container")
    @patch("operator_core.runners.docker.runner.create_container")
    def test_leftover_container_cleanup_failure_blocks_new_container(
        self, mock_create, mock_kill, mock_rm, tmp_path
    ):
        """Never start another command while an old container may still run."""
        from operator_core.runners.docker.runner import DockerRunnerError

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "old_container"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        runner._workspace_root = workspace

        with pytest.raises(DockerRunnerError, match="Could not confirm removal"):
            runner._ensure_container(workspace)

        assert runner._container_id == "old_container"
        mock_rm.assert_called_once_with("old_container")
        mock_create.assert_not_called()

    def test_replaced_lexical_root_is_not_passed_to_docker(self, tmp_path, monkeypatch):
        from operator_core.path_jail import validate_path as real_validate_path
        from operator_core.runners.docker import runner as docker_runner

        workspace = tmp_path / "ws"
        workspace.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "sentinel.txt").write_text("outside secret")
        runner = DockerRunner.__new__(DockerRunner)

        def validate_then_swap(requested, root):
            validated = real_validate_path(requested, root)
            if requested == "." and root == workspace:
                workspace.rename(tmp_path / "ws_before_swap")
                if os.name == "nt":
                    result = subprocess.run(
                        ["cmd", "/c", "mklink", "/J", str(workspace), str(outside)],
                        capture_output=True,
                        timeout=5,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    if result.returncode:
                        pytest.skip("Cannot create Windows junction")
                else:
                    workspace.symlink_to(outside, target_is_directory=True)
            return validated

        monkeypatch.setattr(docker_runner, "validate_path", validate_then_swap)
        with patch.object(runner, "_ensure_container") as ensure_container:
            result = runner.run_cmd(cmd=["python", "--version"], workspace_root=workspace)

        assert not result.success
        ensure_container.assert_not_called()
        assert (outside / "sentinel.txt").read_text() == "outside secret"

    def test_internal_hardlinks_are_safe_for_workspace_mount(self, tmp_path):
        workspace = tmp_path / "ws"
        workspace.mkdir()
        (workspace / "one.txt").write_text("project data")
        os.link(workspace / "one.txt", workspace / "two.txt")

        assert not _has_external_hard_links(workspace)

    def test_hardlink_scan_has_a_workspace_entry_limit(self, tmp_path):
        workspace = tmp_path / "ws"
        workspace.mkdir()
        (workspace / "one.txt").write_text("project data")
        (workspace / "two.txt").write_text("project data")

        with patch("operator_core.runners.docker.runner.MAX_WORKSPACE_ENTRIES", 1):
            with pytest.raises(OSError, match="hard-link scan exceeds"):
                _has_external_hard_links(workspace)

    def test_external_hardlink_blocks_container_creation(self, tmp_path):
        workspace = tmp_path / "ws"
        workspace.mkdir()
        outside = tmp_path / "outside-secret.txt"
        outside.write_text("outside secret")
        try:
            os.link(outside, workspace / "notes.txt")
        except OSError as exc:
            pytest.skip(f"Cannot create hard link: {exc}")

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._workspace_root = None
        runner.image = "test"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True

        with patch("operator_core.runners.docker.runner.ensure_image"), patch(
            "operator_core.runners.docker.runner.create_container"
        ) as create_container:
            result = runner.run_cmd(cmd=["python", "write.py"], workspace_root=workspace)

        assert not result.success
        assert "hard-linked outside" in result.error_message
        assert outside.read_text() == "outside secret"
        create_container.assert_not_called()

    def test_cancellation_is_passed_to_exec_and_destroys_container(self, tmp_path):
        import threading

        from operator_core.tools.command import CANCELLED, CmdResult

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "some_id"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        runner._workspace_root = workspace
        runner.image = "test"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True
        cancellation_event = threading.Event()
        cancelled = CmdResult(
            success=False, error_code=CANCELLED, error_message="Command cancelled",
            duration_ms=1,
        )

        with patch("operator_core.runners.docker.runner.exec_cmd", return_value=cancelled) as mock_exec, \
             patch.object(runner, "_ensure_container", return_value="some_id"), \
             patch("operator_core.runners.docker.runner.kill_container") as mock_kill, \
             patch("operator_core.runners.docker.runner.rm_container", return_value=True) as mock_rm:
            result = runner.run_cmd(
                cmd=["sleep", "300"],
                workspace_root=workspace,
                cancellation_event=cancellation_event,
            )

        assert result.error_code == CANCELLED
        forwarded = mock_exec.call_args.kwargs["cancellation_event"]
        assert not forwarded.is_set()
        cancellation_event.set()
        assert forwarded.is_set()
        assert runner._container_id is None
        mock_kill.assert_called_once_with("some_id")
        mock_rm.assert_called_once_with("some_id")

    def test_timeout_destroys_container(self, tmp_path):
        """A timed-out command's ephemeral container is removed immediately."""
        from operator_core.tools.command import TIMEOUT as T
        from operator_core.tools.command import CmdResult

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "some_id"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        runner._workspace_root = workspace
        runner.image = "test"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True

        # Mock exec_cmd to return TIMEOUT
        timeout_result = CmdResult(
            success=False, error_code=T, error_message="timed out",
            duration_ms=1000,
        )
        with patch("operator_core.runners.docker.runner.exec_cmd", return_value=timeout_result), \
             patch.object(runner, "_ensure_container", return_value="some_id"), \
             patch("operator_core.runners.docker.runner.kill_container") as mock_kill, \
             patch("operator_core.runners.docker.runner.rm_container", return_value=True) as mock_rm:
            result = runner.run_cmd(
                cmd=["sleep", "999"],
                workspace_root=workspace,
            )

        assert result.error_code == T
        assert runner._container_id is None
        mock_kill.assert_called_once_with("some_id")
        mock_rm.assert_called_once_with("some_id")

    def test_successful_command_destroys_container(self, tmp_path):
        from operator_core.tools.command import CmdResult

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "some_id"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        runner._workspace_root = workspace
        runner.image = "test"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True
        result = CmdResult(success=True, exit_code=0, stdout="ok", duration_ms=1)

        with patch("operator_core.runners.docker.runner.exec_cmd", return_value=result), \
             patch.object(runner, "_ensure_container", return_value="some_id"), \
             patch("operator_core.runners.docker.runner.kill_container") as mock_kill, \
             patch("operator_core.runners.docker.runner.rm_container", return_value=True) as mock_rm:
            actual = runner.run_cmd(cmd=["echo", "ok"], workspace_root=workspace)

        assert actual.success
        assert runner._container_id is None
        mock_kill.assert_called_once_with("some_id")
        mock_rm.assert_called_once_with("some_id")

    def test_cleanup_failure_overrides_success_with_kill_failed(self, tmp_path):
        from operator_core.tools.command import KILL_FAILED, CmdResult

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "some_id"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        runner._workspace_root = workspace
        runner.image = "test"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True

        with patch("operator_core.runners.docker.runner.exec_cmd", return_value=CmdResult(success=True, exit_code=0)), \
             patch.object(runner, "_ensure_container", return_value="some_id"), \
             patch("operator_core.runners.docker.runner.kill_container"), \
             patch("operator_core.runners.docker.runner.rm_container", return_value=False):
            result = runner.run_cmd(cmd=["echo", "ok"], workspace_root=workspace)

        assert not result.success
        assert result.error_code == KILL_FAILED
        assert "may still be running" in result.error_message
        assert runner._container_id == "some_id"

    @pytest.mark.parametrize("outcome", ["cleanup", "malformed", "contradictory", "exception"])
    def test_unconfirmed_exec_client_cleanup_blocks_reuse_and_close(self, tmp_path, outcome):
        from operator_core.tools.command import CmdResult

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        if outcome == "exception":
            execute = {"side_effect": RuntimeError("private failure")}
        elif outcome == "malformed":
            execute = {"return_value": None}
        elif outcome == "contradictory":
            execute = {"return_value": CmdResult(success=True, exit_code=0, error_code="TIMEOUT")}
        else:
            execute = {"return_value": CmdResult(success=False, error_code="KILL_FAILED")}
        with patch.object(runner, "_ensure_container", return_value="some_id"), \
             patch.object(runner, "cleanup_container", return_value=True), \
             patch("operator_core.runners.docker.runner.exec_cmd", **execute):
            if outcome == "exception":
                with pytest.raises(RuntimeError, match="private failure"):
                    runner.run_cmd(["echo"], tmp_path)
            elif outcome in ("malformed", "contradictory"):
                assert runner.run_cmd(["echo"], tmp_path).error_code == "INVALID_RUNNER_RESULT"
            else:
                assert runner.run_cmd(["echo"], tmp_path).error_code == "KILL_FAILED"
            assert runner.run_cmd(["echo"], tmp_path).error_code == "CANCELLED"
            assert runner.close() is False

    @pytest.mark.parametrize("cleanup_raises", [False, True])
    def test_cleanup_failure_overrides_execution_exception(self, tmp_path, cleanup_raises):
        from operator_core.tools.command import KILL_FAILED

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "some_id"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        runner._workspace_root = workspace
        cleanup = RuntimeError("private cleanup error") if cleanup_raises else False
        try:
            with patch.object(runner, "_ensure_container", return_value="some_id"), \
                 patch.object(runner, "cleanup_container", side_effect=cleanup if cleanup_raises else None,
                              return_value=False), \
                 patch("operator_core.runners.docker.runner.exec_cmd",
                       side_effect=RuntimeError("private execution error")):
                result = runner.run_cmd(cmd=["echo", "ok"], workspace_root=workspace)

            assert not result.success
            assert result.error_code == KILL_FAILED
            assert "may still be running" in result.error_message
            assert "private" not in result.error_message
            assert runner._container_id == "some_id"
        finally:
            runner._container_id = None  # Do not invoke Docker for the synthetic ID.

    def test_execution_exception_propagates_after_successful_cleanup(self, tmp_path):
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "some_id"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        runner._workspace_root = workspace
        with patch.object(runner, "_ensure_container", return_value="some_id"), \
             patch.object(runner, "cleanup_container", return_value=True) as cleanup, \
             patch("operator_core.runners.docker.runner.exec_cmd", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError, match="boom"):
                runner.run_cmd(cmd=["echo", "ok"], workspace_root=workspace)
        cleanup.assert_called_once_with()
        runner._container_id = None


class TestBuildCreateArgvSpaces:
    """Test mount path handling with spaces in path."""

    def test_workspace_with_spaces(self, tmp_path):
        """Paths with spaces should be preserved as a single -v arg element."""
        spaced_dir = tmp_path / "My Workspace"
        spaced_dir.mkdir()

        cfg = ContainerConfig(workspace_host=spaced_dir)
        argv = build_create_argv(cfg)

        # Find the -v argument
        mount_args = [argv[i + 1] for i, v in enumerate(argv) if v == "-v"]
        workspace_mount = [m for m in mount_args if "/workspace" in m]
        assert len(workspace_mount) == 1

        # The mount should contain the space - it's a single argv element
        mount_str = workspace_mount[0]
        assert "My Workspace" in mount_str or "My%20Workspace" in mount_str


class TestEnsureImage:
    """Docker image metadata and registry output must not be buffered in memory."""

    @pytest.mark.parametrize("error,expected", [
        (subprocess.TimeoutExpired(["docker", "image", "inspect"], 10), "image inspect timed out"),
        (FileNotFoundError("missing"), "docker CLI not found"),
        (PermissionError("denied"), "could not run docker image inspect"),
    ])
    def test_inspect_process_errors_are_normalized(self, error, expected):
        with patch("operator_core.runners.docker.ctl._subproc.run", side_effect=error) as run:
            with pytest.raises(DockerCtlError, match=expected):
                ensure_image("example/image:tag")
        assert run.call_count == 1

    @pytest.mark.parametrize("error,expected", [
        (FileNotFoundError("missing"), "docker CLI not found"),
        (PermissionError("denied"), "could not run docker pull"),
    ])
    def test_pull_process_errors_are_normalized(self, error, expected):
        with patch("operator_core.runners.docker.ctl._subproc.run",
                   side_effect=[MagicMock(returncode=1), error]):
            with pytest.raises(DockerCtlError, match=expected):
                ensure_image("example/image:tag")

    @patch("operator_core.runners.docker.ctl._subproc.run")
    def test_existing_image_inspect_discards_output(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)

        ensure_image("example/image:tag")

        kwargs = mock_run.call_args.kwargs
        assert kwargs["stdout"] == subprocess.DEVNULL
        assert kwargs["stderr"] == subprocess.DEVNULL
        assert "capture_output" not in kwargs

    @patch("operator_core.runners.docker.ctl._subproc.run")
    def test_pull_discards_registry_output(self, mock_run):
        mock_run.side_effect = [MagicMock(returncode=1), MagicMock(returncode=0)]

        ensure_image("example/image:tag")

        assert mock_run.call_count == 2
        kwargs = mock_run.call_args.kwargs
        assert kwargs["stdout"] == subprocess.DEVNULL
        assert kwargs["stderr"] == subprocess.DEVNULL
        assert "capture_output" not in kwargs

    @patch("operator_core.runners.docker.ctl._subproc.run")
    def test_pull_error_is_bounded_and_actionable(self, mock_run):
        mock_run.side_effect = [MagicMock(returncode=1), MagicMock(returncode=17)]

        with pytest.raises(
            DockerCtlError,
            match=r"docker pull failed for example/image:tag \(exit 17\)",
        ):
            ensure_image("example/image:tag")

    @pytest.mark.parametrize("image", ["--privileged", "", "bad\x00image"])
    @patch("operator_core.runners.docker.ctl._subproc.run")
    def test_rejects_invalid_or_option_shaped_image_refs(self, mock_run, image):
        with pytest.raises(DockerCtlError, match="Docker image"):
            ensure_image(image)

        mock_run.assert_not_called()


class TestDockerDetect:
    """Test Docker detection utilities."""

    @patch("subprocess.run")
    def test_docker_available_true(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        assert docker_available() is True
        kwargs = mock_run.call_args.kwargs
        assert kwargs["stdout"] == subprocess.DEVNULL
        assert kwargs["stderr"] == subprocess.DEVNULL
        assert "capture_output" not in kwargs

    @patch("subprocess.run", side_effect=FileNotFoundError)
    def test_docker_available_no_cli(self, mock_run):
        assert docker_available() is False

    @patch("subprocess.run")
    def test_docker_available_daemon_down(self, mock_run):
        mock_run.return_value = MagicMock(returncode=1)
        assert docker_available() is False


# ---------------------------------------------------------------------------
# Integration tests - require Docker daemon
# ---------------------------------------------------------------------------


@requires_docker
@pytest.mark.integration
class TestDockerRunnerIntegration:
    """Integration tests that require a running Docker daemon."""

    @pytest.fixture(autouse=True)
    def _setup_runner(self, temp_workspace):
        self.workspace = temp_workspace
        self.runner = DockerRunner(
            image="python:3.11-slim",
            network="none",
            allow_root=True,  # Simplify permissions for tests
        )
        yield
        self.runner.close()

    def test_simple_command(self):
        result = self.runner.run_cmd(
            cmd=["echo", "hello from docker"],
            workspace_root=self.workspace,
        )

        assert result.success, f"Failed: {result.error_message}"
        assert "hello from docker" in result.stdout

    def test_close_cancels_running_command_and_prevents_reuse(self):
        import threading
        import time

        from operator_core.tools.command import CANCELLED

        results = []
        command = ["python", "-c", (
            "from pathlib import Path; import time; "
            "Path('/workspace/ready').write_text('ready'); time.sleep(30)"
        )]
        worker = threading.Thread(target=lambda: results.append(
            self.runner.run_cmd(command, self.workspace, timeout_s=40)
        ))
        worker.start()
        try:
            deadline = time.monotonic() + 25
            while not (self.workspace / "ready").exists() and worker.is_alive():
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.05)
            assert (self.workspace / "ready").exists(), results
            started = time.monotonic()
            assert self.runner.close()
            worker.join(timeout=15)
            assert not worker.is_alive()
            assert time.monotonic() - started < 15
            assert results[0].error_code == CANCELLED
            assert self.runner._container_id is None
            assert self.runner.run_cmd(["true"], self.workspace).error_code == CANCELLED
        finally:
            self.runner.close()
            worker.join(timeout=45)

    def test_workdir_is_workspace(self):
        result = self.runner.run_cmd(
            cmd=["pwd"],
            workspace_root=self.workspace,
        )

        assert result.success
        assert "/workspace" in result.stdout

    def test_subdirectory_execution(self):
        subdir = self.workspace / "mydir"
        subdir.mkdir()

        result = self.runner.run_cmd(
            cmd=["pwd"],
            workspace_root=self.workspace,
            cwd="mydir",
        )

        assert result.success
        assert "/workspace/mydir" in result.stdout

    def test_path_escape_rejected(self):
        result = self.runner.run_cmd(
            cmd=["pwd"],
            workspace_root=self.workspace,
            cwd="../..",
        )

        assert not result.success
        assert result.error_code == "PATH_ESCAPE"

    def test_network_isolation(self):
        """With --network none, network should be unreachable."""
        result = self.runner.run_cmd(
            cmd=[
                "python3", "-c",
                "import socket; s=socket.socket(); s.settimeout(2); "
                "s.connect(('8.8.8.8', 53)); print('CONNECTED')",
            ],
            workspace_root=self.workspace,
            timeout_s=10,
        )

        # Should fail - network is isolated
        assert not result.success or "CONNECTED" not in result.stdout

    def test_timeout_kills_process(self):
        result = self.runner.run_cmd(
            cmd=["sleep", "9999"],
            workspace_root=self.workspace,
            timeout_s=2,
        )

        assert not result.success
        assert result.error_code in ("TIMEOUT", "KILL_FAILED")

    def test_container_is_recreated_after_timeout(self):
        """A later command gets a fresh container after timeout cleanup."""
        # Trigger a timeout
        self.runner.run_cmd(
            cmd=["sleep", "9999"],
            workspace_root=self.workspace,
            timeout_s=1,
        )

        # The next command should work in a fresh container.
        result = self.runner.run_cmd(
            cmd=["echo", "still alive"],
            workspace_root=self.workspace,
        )

        assert result.success
        assert "still alive" in result.stdout
        assert self.runner._container_id is None

    def test_output_truncation(self):
        """Output exceeding max_output_bytes should be truncated."""
        result = self.runner.run_cmd(
            cmd=[
                "python3", "-c",
                "print('x' * 5000)",
            ],
            workspace_root=self.workspace,
            max_output_bytes=1024,
        )

        assert result.success
        assert result.stdout_truncated or len(result.stdout) <= 1100

    def test_workspace_files_visible(self):
        """Files in workspace should be visible inside container."""
        test_file = self.workspace / "hello.txt"
        test_file.write_text("docker test content")

        result = self.runner.run_cmd(
            cmd=["cat", "/workspace/hello.txt"],
            workspace_root=self.workspace,
        )

        assert result.success
        assert "docker test content" in result.stdout

    def test_workspace_write_persists_to_host(self):
        """Writes to /workspace inside container should appear on host.

        Validates that --read-only root doesn't affect the workspace
        bind mount (which is RW by default).
        """
        result = self.runner.run_cmd(
            cmd=[
                "python3", "-c",
                "with open('/workspace/written_by_container.txt', 'w') as f: "
                "f.write('container wrote this')",
            ],
            workspace_root=self.workspace,
        )

        assert result.success, f"Failed: {result.error_message}"
        host_file = self.workspace / "written_by_container.txt"
        assert host_file.exists()
        assert host_file.read_text() == "container wrote this"

    def test_container_is_destroyed_after_each_command(self):
        """Each command gets a disposable container; workspace data still persists."""
        result1 = self.runner.run_cmd(
            cmd=["python3", "-c", "open('/workspace/persist.txt', 'w').write('first')"],
            workspace_root=self.workspace,
        )
        assert result1.success
        assert self.runner._container_id is None

        result2 = self.runner.run_cmd(
            cmd=["cat", "/workspace/persist.txt"],
            workspace_root=self.workspace,
        )

        assert result2.success
        assert "first" in result2.stdout
        assert self.runner._container_id is None

    def test_each_command_starts_with_a_clean_container(self):
        """A new command starts clean after the previous container was removed."""
        result1 = self.runner.run_cmd(
            cmd=["echo", "before crash"],
            workspace_root=self.workspace,
        )
        assert result1.success
        assert self.runner._container_id is None

        result2 = self.runner.run_cmd(
            cmd=["echo", "after crash"],
            workspace_root=self.workspace,
        )
        assert result2.success
        assert "after crash" in result2.stdout
        assert self.runner._container_id is None

    def test_env_override(self):
        result = self.runner.run_cmd(
            cmd=["python3", "-c", "import os; print(os.environ.get('MY_VAR', 'unset'))"],
            workspace_root=self.workspace,
            env_override={"MY_VAR": "hello_env"},
        )

        assert result.success
        assert "hello_env" in result.stdout

    def test_env_not_leaked_between_calls(self):
        """Env from one call should not leak to the next."""
        self.runner.run_cmd(
            cmd=["echo", "with env"],
            workspace_root=self.workspace,
            env_override={"LEAKED": "secret"},
        )

        result = self.runner.run_cmd(
            cmd=["python3", "-c", "import os; print(os.environ.get('LEAKED', 'clean'))"],
            workspace_root=self.workspace,
        )

        assert result.success
        assert "clean" in result.stdout

    def test_nonexistent_command(self):
        result = self.runner.run_cmd(
            cmd=["this_command_does_not_exist_xyz"],
            workspace_root=self.workspace,
        )

        assert not result.success

    def test_nonexistent_cwd(self):
        result = self.runner.run_cmd(
            cmd=["pwd"],
            workspace_root=self.workspace,
            cwd="no_such_dir",
        )

        assert not result.success
        assert result.error_code == "NOT_FOUND"

    def test_exit_code_preserved(self):
        result = self.runner.run_cmd(
            cmd=["python3", "-c", "import sys; sys.exit(42)"],
            workspace_root=self.workspace,
        )

        assert not result.success
        assert result.exit_code == 42
