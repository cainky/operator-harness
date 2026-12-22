"""Tests for native runner."""

from __future__ import annotations

import os
import signal
import sys
import threading
import time

import pytest

from operator_core.runners import NativeRunner
from tests.process_utils import wait_dead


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

    def test_startup_abort_preserves_unconfirmed_tree_cleanup(self):
        import io
        from types import SimpleNamespace

        from operator_core.tools.command import _abort_started_process

        class UnconfirmedTree:
            cleanup_confirmed = False

            def kill_all(self):
                return ["job_close_kill_requested"]

        proc = SimpleNamespace(
            pid=123,
            poll=lambda: 0,
            stdin=io.BytesIO(),
            stdout=io.BytesIO(),
            stderr=io.BytesIO(),
        )

        process_alive, cleanup_confirmed, methods = _abort_started_process(
            proc, UnconfirmedTree(), []
        )

        assert not process_alive
        assert not cleanup_confirmed
        assert methods == ["job_close_kill_requested"]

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

    def test_successful_command_kills_background_descendant(
        self, runner, temp_workspace
    ):
        pid_file = temp_workspace / "background-child-pid"
        script = temp_workspace / "spawn_background_child.py"
        script.write_text(
            "import pathlib, subprocess, sys\n"
            "child = subprocess.Popen(\n"
            "    [sys.executable, '-c', 'import time; time.sleep(60)'],\n"
            "    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
            ")\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))\n",
            encoding="utf-8",
        )
        child_pid = None
        child_exited = False
        try:
            result = runner.run_cmd(
                cmd=[sys.executable, str(script)],
                workspace_root=temp_workspace,
                timeout_s=10,
            )
            assert result.success, result.error_message
            child_pid = int(pid_file.read_text(encoding="utf-8"))

            child_exited = wait_dead(child_pid, within=3)
            assert child_exited, f"background child {child_pid} survived command completion"
        finally:
            if child_pid is not None and not child_exited:
                try:
                    os.kill(child_pid, signal.SIGTERM)
                except OSError:
                    pass

    def test_reader_thread_start_failure_kills_started_process(
        self, runner, temp_workspace, monkeypatch
    ):
        import operator_core.tools.command as command_module

        pid_file = temp_workspace / "child-pid"
        script = temp_workspace / "long_child.py"
        script.write_text(
            "import os, pathlib, time\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        original_start = threading.Thread.start
        started_threads = 0

        def fail_second_start(thread):
            nonlocal started_threads
            started_threads += 1
            if started_threads == 2:
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    try:
                        if pid_file.read_text(encoding="utf-8").strip():
                            break
                    except OSError:
                        pass
                    time.sleep(0.01)
                raise RuntimeError("simulated thread startup failure")
            return original_start(thread)

        monkeypatch.setattr(command_module.threading.Thread, "start", fail_second_start)
        result = runner.run_cmd(
            cmd=[sys.executable, str(script)],
            workspace_root=temp_workspace,
            timeout_s=30,
        )

        assert not result.success
        assert result.error_code == "EXECUTION_ERROR"
        pid = int(pid_file.read_text(encoding="utf-8"))
        assert wait_dead(pid, within=3), f"process {pid} survived startup cleanup"

    def test_process_tree_setup_failure_kills_started_process(
        self, runner, temp_workspace, monkeypatch
    ):
        import operator_core.tools.command as command_module

        script = temp_workspace / "tree_setup_child.py"
        script.write_text("import time; time.sleep(30)\n", encoding="utf-8")
        spawned = []
        original_popen = command_module.subprocess.Popen

        def track_popen(*args, **kwargs):
            proc = original_popen(*args, **kwargs)
            spawned.append(proc)
            return proc

        def fail_process_tree(_proc):
            raise RuntimeError("simulated process-tree setup failure")

        monkeypatch.setattr(command_module.subprocess, "Popen", track_popen)
        monkeypatch.setattr(command_module, "ProcessTree", fail_process_tree)
        result = runner.run_cmd(
            cmd=[sys.executable, str(script)],
            workspace_root=temp_workspace,
            timeout_s=30,
        )

        assert not result.success
        assert result.error_code == "EXECUTION_ERROR"
        assert spawned
        assert spawned[0].poll() is not None

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object only")
    def test_job_assignment_failure_does_not_run_uncontained_command(
        self, runner, temp_workspace, monkeypatch
    ):
        import operator_core.tools.command as command_module

        child_pid_file = temp_workspace / "detached-child-pid"
        script = temp_workspace / "spawn_detached_child.py"
        script.write_text(
            "import pathlib, subprocess, sys\n"
            "child = subprocess.Popen(\n"
            "    [sys.executable, '-c', 'import time; time.sleep(30)'],\n"
            "    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
            "    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS,\n"
            ")\n"
            f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid))\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(
            command_module.ProcessTree,
            "_make_job",
            staticmethod(lambda _proc: None),
        )
        try:
            result = runner.run_cmd(
                cmd=[sys.executable, str(script)],
                workspace_root=temp_workspace,
                timeout_s=10,
            )
            assert not result.success
            assert result.error_code == "EXECUTION_ERROR"
            assert not child_pid_file.exists()
        finally:
            if child_pid_file.exists():
                try:
                    os.kill(int(child_pid_file.read_text(encoding="utf-8")), signal.SIGTERM)
                except OSError:
                    pass

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object only")
    def test_job_cleanup_failure_returns_kill_failed(
        self, runner, temp_workspace, monkeypatch
    ):
        import operator_core.tools.command as command_module

        class UnconfirmedTree:
            cleanup_confirmed = False
            contained = True

            def __init__(self, proc):
                self.proc = proc

            def kill_all(self):
                return []

        monkeypatch.setattr(command_module, "ProcessTree", UnconfirmedTree)
        monkeypatch.setattr(command_module, "popen_flags", lambda: (0, False))

        result = runner.run_cmd(
            cmd=[sys.executable, "-c", "pass"],
            workspace_root=temp_workspace,
            timeout_s=5,
        )

        assert not result.success
        assert result.error_code == "KILL_FAILED"
        assert "Could not confirm process-tree cleanup" in result.error_message
        assert result.exit_code == 0

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object only")
    def test_job_api_double_failure_marks_cleanup_unconfirmed(self, monkeypatch):
        import operator_core.tools._proctree as proctree_module

        tree = object.__new__(proctree_module.ProcessTree)
        tree._lock = threading.Lock()
        tree.proc = None
        tree._job = 12345
        tree._cleanup_confirmed = True
        monkeypatch.setattr(proctree_module._kernel32, "TerminateJobObject", lambda *_: 0)
        monkeypatch.setattr(proctree_module._kernel32, "CloseHandle", lambda *_: 0)

        try:
            assert tree.kill_all() == []
            assert not tree.cleanup_confirmed
            assert tree._job == 12345
        finally:
            # Avoid passing this synthetic handle to the real kernel API in __del__.
            tree._job = None

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object only")
    def test_job_cleanup_waits_until_active_process_count_is_zero(self, monkeypatch):
        import ctypes

        import operator_core.tools._proctree as proctree_module

        tree = object.__new__(proctree_module.ProcessTree)
        tree._lock = threading.Lock()
        tree.proc = None
        tree._job = 12345
        tree._cleanup_confirmed = False
        active_counts = iter((1, 0))
        queried = []

        def query(_job, info_class, info_ptr, info_size, _returned):
            assert info_class == proctree_module._JobObjectBasicAccountingInformation
            assert info_size == ctypes.sizeof(proctree_module._BasicAccounting)
            info = ctypes.cast(
                info_ptr, ctypes.POINTER(proctree_module._BasicAccounting)
            ).contents
            info.ActiveProcesses = next(active_counts)
            queried.append(info.ActiveProcesses)
            return 1

        monkeypatch.setattr(proctree_module._kernel32, "TerminateJobObject", lambda *_: 1)
        monkeypatch.setattr(proctree_module._kernel32, "QueryInformationJobObject", query)
        monkeypatch.setattr(proctree_module._kernel32, "CloseHandle", lambda *_: 1)

        try:
            assert tree.kill_all() == ["job_terminate"]
            assert queried == [1, 0]
            assert tree.cleanup_confirmed
            assert tree._job is None
        finally:
            tree._job = None

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object only")
    def test_kill_on_close_fallback_is_not_reported_as_confirmed(self, monkeypatch):
        import ctypes

        import operator_core.tools._proctree as proctree_module

        tree = object.__new__(proctree_module.ProcessTree)
        tree._lock = threading.Lock()
        tree.proc = None
        tree._job = 12345
        tree._cleanup_confirmed = True

        def query(_job, _info_class, info_ptr, _info_size, _returned):
            info = ctypes.cast(
                info_ptr, ctypes.POINTER(proctree_module._BasicAccounting)
            ).contents
            info.ActiveProcesses = 1
            return 1

        monkeypatch.setattr(proctree_module, "_JOB_CLEANUP_TIMEOUT_S", 0.0)
        monkeypatch.setattr(proctree_module._kernel32, "TerminateJobObject", lambda *_: 0)
        monkeypatch.setattr(proctree_module._kernel32, "QueryInformationJobObject", query)
        monkeypatch.setattr(proctree_module._kernel32, "CloseHandle", lambda *_: 1)

        try:
            assert tree.kill_all() == ["job_close_kill_requested"]
            assert not tree.cleanup_confirmed
            assert tree._job is None
        finally:
            tree._job = None

    def test_process_tree_serializes_concurrent_kill_requests(self, monkeypatch):
        import operator_core.tools._proctree as proctree_module

        tree = object.__new__(proctree_module.ProcessTree)
        tree._lock = threading.Lock()
        entered = threading.Event()
        second_entered = threading.Event()
        release = threading.Event()
        active = 0
        max_active = 0
        active_lock = threading.Lock()

        def terminate_boundary():
            nonlocal active, max_active
            with active_lock:
                active += 1
                max_active = max(max_active, active)
                if active == 1:
                    entered.set()
                else:
                    second_entered.set()
            if not release.wait(timeout=2):
                raise AssertionError("first cleanup was not released")
            with active_lock:
                active -= 1
            return ["simulated-kill"]

        monkeypatch.setattr(tree, "_kill_all_locked", terminate_boundary)
        first = threading.Thread(target=tree.kill_all)
        second = threading.Thread(target=tree.kill_all)
        first.start()
        assert entered.wait(timeout=1)
        second.start()
        try:
            assert not second_entered.wait(timeout=0.05), "concurrent cleanup entered shared state"
        finally:
            release.set()
            first.join(timeout=2)
            second.join(timeout=2)
        assert not first.is_alive() and not second.is_alive()
        assert max_active == 1

    def test_close_waits_for_active_command_worker(self, tmp_path, monkeypatch):
        import operator_core.runners.native as native_module
        from operator_core.tools.command import CmdResult

        runner = NativeRunner()
        command_started = threading.Event()
        release_command = threading.Event()
        close_finished = threading.Event()
        close_result = []

        def blocked_command(**kwargs):
            command_started.set()
            assert kwargs["cancellation_event"].wait(timeout=1)
            assert release_command.wait(timeout=2)
            return CmdResult(success=False, error_code="CANCELLED")

        monkeypatch.setattr(native_module, "run_cmd", blocked_command)
        command = threading.Thread(
            target=lambda: runner.run_cmd(["true"], tmp_path, timeout_s=5)
        )
        command.start()
        assert command_started.wait(timeout=1)

        def close_runner():
            close_result.append(runner.close())
            close_finished.set()

        closer = threading.Thread(target=close_runner)
        closer.start()
        try:
            assert not close_finished.wait(timeout=0.05), "close returned before command cleanup"
        finally:
            release_command.set()
            command.join(timeout=2)
            closer.join(timeout=2)
        assert not command.is_alive() and not closer.is_alive()
        assert close_result == [True]
        rejected = runner.run_cmd(["true"], tmp_path)
        assert rejected.error_code == "CANCELLED"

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
