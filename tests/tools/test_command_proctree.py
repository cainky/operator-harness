"""No process outlives the command that started it (regressions from the runner review)."""

from __future__ import annotations

import sys
import textwrap
import time
from pathlib import Path

import pytest

from operator_core.tools.command import TIMEOUT, run_cmd
from tests.process_utils import wait_dead


def _spawner(ws: Path, *, detach: bool, hold_stderr: bool, then_sleep: float) -> Path:
    """Write p.py: start a 60 s grandchild, record its pid, optionally sleep."""
    flags = ""
    if detach:
        flags = ("creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW"
                 if sys.platform == "win32" else "start_new_session=False")
    stderr = "" if hold_stderr else "stderr=subprocess.DEVNULL,"
    script = textwrap.dedent(f"""
        import subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 stdout=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                                 {stderr} {flags})
        open("child.pid", "w").write(str(child.pid))
        time.sleep({then_sleep})
    """)
    (ws / "p.py").write_text(script, encoding="utf-8")
    return ws / "child.pid"


def test_background_child_holding_pipe_does_not_hang(tmp_path):
    pid_file = _spawner(tmp_path, detach=False, hold_stderr=True, then_sleep=0)
    start = time.monotonic()
    result = run_cmd([sys.executable, "p.py"], tmp_path, timeout_s=10)
    elapsed = time.monotonic() - start
    assert elapsed < 8, f"run_cmd blocked {elapsed:.1f}s on a grandchild holding stderr"
    assert result.exit_code == 0
    assert wait_dead(int(pid_file.read_text()))


def test_timeout_kills_detached_grandchild(tmp_path):
    pid_file = _spawner(tmp_path, detach=True, hold_stderr=False, then_sleep=100)
    start = time.monotonic()
    result = run_cmd([sys.executable, "p.py"], tmp_path, timeout_s=3)
    assert time.monotonic() - start < 10
    assert result.error_code == TIMEOUT
    assert wait_dead(int(pid_file.read_text())), "grandchild survived the timeout"


def test_normal_exit_kills_leftover_background_process(tmp_path):
    pid_file = _spawner(tmp_path, detach=True, hold_stderr=False, then_sleep=0)
    result = run_cmd([sys.executable, "p.py"], tmp_path, timeout_s=10)
    assert result.success
    assert wait_dead(int(pid_file.read_text())), "background process outlived its command"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group escape")
def test_escaped_descendant_holding_output_pipe_reports_cleanup_failure(tmp_path):
    import os
    import signal

    script = tmp_path / "escape_group.py"
    script.write_text(textwrap.dedent("""
        import pathlib, subprocess, sys
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        pathlib.Path("escaped-child.pid").write_text(str(child.pid))
    """), encoding="utf-8")

    try:
        result = run_cmd([sys.executable, str(script)], tmp_path, timeout_s=10)
        assert not result.success
        assert result.error_code == "KILL_FAILED"
        assert "output cleanup" in result.error_message
    finally:
        pid_file = tmp_path / "escaped-child.pid"
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_startup_abort_does_not_confirm_cleanup_with_live_output_reader():
    from operator_core.tools.command import _abort_started_process

    class Tree:
        cleanup_confirmed = True

        def kill_all(self):
            return []

    class Reader:
        ident = 1

        def join(self, timeout):
            assert timeout == 2

        def is_alive(self):
            return True

    class Stream:
        def close(self):
            raise AssertionError("must not close a stream with a live reader")

    class Process:
        stdin = stdout = stderr = Stream()

        def poll(self):
            return 0

    process_alive, cleanup_confirmed, methods = _abort_started_process(
        Process(), Tree(), [Reader()]
    )
    assert not process_alive
    assert not cleanup_confirmed
    assert methods == []


def test_output_still_captured(tmp_path):
    result = run_cmd([sys.executable, "-c", "print('hi'); import sys; print('err', file=sys.stderr)"],
                     tmp_path, timeout_s=10)
    assert result.success
    assert result.stdout.strip() == "hi"
    assert result.stderr.strip() == "err"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")
def test_child_runs_after_suspended_start(tmp_path):
    # The child is created suspended; it must be resumed or this would time out.
    result = run_cmd([sys.executable, "-c", "print(6*7)"], tmp_path, timeout_s=10)
    assert result.stdout.strip() == "42"
