"""Tests for Docker runner."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from operator_core.runners.docker.ctl import (
    ContainerConfig,
    _default_user_flag,
    _format_mount_path,
    build_create_argv,
    build_exec_argv,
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
        result = _default_user_flag()
        assert result is None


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
        assert argv[argv.index("--pids-limit") + 1] == "512"
        # Entrypoint
        assert argv[-2:] == ["sleep", "infinity"]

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
        assert "--pids-limit" in argv
        assert "100" in argv

    def test_writable_root(self, tmp_path):
        cfg = ContainerConfig(workspace_host=tmp_path, readonly_root=False)
        argv = build_create_argv(cfg)

        assert "--read-only" not in argv
        assert "--tmpfs" not in argv

    def test_allow_root(self, tmp_path):
        cfg = ContainerConfig(workspace_host=tmp_path, allow_root=True)
        argv = build_create_argv(cfg)

        assert "--user" not in argv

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


class TestDockerRunnerClose:
    """Test cleanup behavior."""

    def test_close_noop_when_no_container(self):
        """close() should not fail when no container was ever created."""
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = None
        runner._workspace_root = None
        runner.close()  # Should not raise

    @patch("operator_core.runners.docker.runner.rm_container")
    @patch("operator_core.runners.docker.runner.kill_container")
    def test_close_kills_and_removes(self, mock_kill, mock_rm):
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "abc123def456"
        runner._workspace_root = Path("/tmp/ws")

        runner.close()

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

        runner.close()  # Should not raise


class TestDockerRunnerCrashRecovery:
    """Test disposal and fresh-container creation."""

    @patch("operator_core.runners.docker.runner.rm_container")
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
        runner._tainted = False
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

    @patch("operator_core.runners.docker.runner.rm_container")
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
        runner._tainted = False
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

    @patch("operator_core.runners.docker.runner.rm_container")
    @patch("operator_core.runners.docker.runner.start_container")
    @patch("operator_core.runners.docker.runner.create_container", return_value="fresh_id")
    @patch("operator_core.runners.docker.runner.ensure_image")
    def test_tainted_container_gets_recreated(
        self, mock_image, mock_create, mock_start, mock_rm, tmp_path
    ):
        """Tainted container (from timeout) should be destroyed and recreated."""
        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "tainted_container"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        runner._workspace_root = workspace
        runner._tainted = True
        runner.image = "python:3.11-slim"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True

        cid = runner._ensure_container(workspace)

        assert cid == "fresh_id"
        assert runner._tainted is False
        mock_rm.assert_called_once_with("tainted_container")
        mock_create.assert_called_once()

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
        runner._tainted = False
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

    def test_timeout_destroys_container_and_sets_tainted_flag(self, tmp_path):
        """A timed-out command is marked tainted and its container is stopped immediately."""
        from operator_core.tools.command import TIMEOUT as T
        from operator_core.tools.command import CmdResult

        runner = DockerRunner.__new__(DockerRunner)
        runner._container_id = "some_id"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        runner._workspace_root = workspace
        runner._tainted = False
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
             patch("operator_core.runners.docker.runner.rm_container") as mock_rm:
            result = runner.run_cmd(
                cmd=["sleep", "999"],
                workspace_root=workspace,
            )

        assert result.error_code == T
        assert runner._tainted is True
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
        runner._tainted = False
        runner.image = "test"
        runner.network = "none"
        runner.cpus = None
        runner.memory = None
        runner.pids_limit = None
        runner.readonly_root = True
        runner.allow_root = True
        result = CmdResult(success=True, stdout="ok", duration_ms=1)

        with patch("operator_core.runners.docker.runner.exec_cmd", return_value=result), \
             patch.object(runner, "_ensure_container", return_value="some_id"), \
             patch("operator_core.runners.docker.runner.kill_container") as mock_kill, \
             patch("operator_core.runners.docker.runner.rm_container") as mock_rm:
            actual = runner.run_cmd(cmd=["echo", "ok"], workspace_root=workspace)

        assert actual.success
        assert runner._container_id is None
        mock_kill.assert_called_once_with("some_id")
        mock_rm.assert_called_once_with("some_id")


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


class TestDockerDetect:
    """Test Docker detection utilities."""

    @patch("subprocess.run")
    def test_docker_available_true(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        assert docker_available() is True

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
