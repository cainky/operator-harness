from __future__ import annotations

import io
import subprocess
import threading
import time

import pytest

from operator_core.runners import wsl as wsl_module
from operator_core.runners.wsl import WSLRunner


class _BlockedStdin:
    def __init__(self, released: threading.Event) -> None:
        self.released = released
        self.started = threading.Event()
        self.finished = threading.Event()

    def write(self, _payload: bytes) -> int:
        self.started.set()
        self.released.wait()
        self.finished.set()
        return 1

    def close(self) -> None:
        pass


class _Process:
    pid = 123

    def __init__(self) -> None:
        self.released = threading.Event()
        self.stdin = _BlockedStdin(self.released)
        self.stdout = io.BytesIO()
        self.stderr = io.BytesIO()
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        if self.released.wait(timeout):
            self.returncode = 1
            return self.returncode
        raise subprocess.TimeoutExpired("wsl.exe", timeout)


class _ProcessTree:
    contained = True
    cleanup_confirmed = True

    def __init__(self, proc):
        self.proc = proc

    def kill_all(self):
        self.proc.released.set()
        return ["test-kill"]


@pytest.fixture
def wsl_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(wsl_module, "windows_abs_to_wsl", lambda *_: "/mnt/c/work")
    monkeypatch.setattr(wsl_module, "wsl_available", lambda: True)
    monkeypatch.setattr(wsl_module, "_get_safe_env", lambda: {})
    monkeypatch.setattr(wsl_module, "popen_flags", lambda: (0, False))
    monkeypatch.setattr(wsl_module, "ProcessTree", _ProcessTree)
    proc = _Process()
    monkeypatch.setattr(wsl_module.subprocess, "Popen", lambda *_a, **_kw: proc)
    return WSLRunner(distro="test"), proc, tmp_path


def test_blocked_wsl_stdin_write_obeys_command_timeout(wsl_runner):
    runner, proc, workspace = wsl_runner

    result = runner.run_cmd(["true"], workspace, timeout_s=0.1)

    assert proc.stdin.started.is_set()
    assert proc.stdin.finished.wait(timeout=1)
    assert result.error_code == "KILL_FAILED"


def test_blocked_wsl_stdin_write_obeys_cancellation(wsl_runner):
    runner, proc, workspace = wsl_runner
    results = []
    worker = threading.Thread(target=lambda: results.append(
        runner.run_cmd(["true"], workspace, timeout_s=5)
    ))
    worker.start()
    assert proc.stdin.started.wait(timeout=1)
    runner._cancel_event.set()
    worker.join(timeout=3)
    assert not worker.is_alive()
    assert proc.stdin.finished.wait(timeout=1)
    assert results[0].error_code == "KILL_FAILED"


def test_pre_cancelled_wsl_does_not_send_payload(wsl_runner):
    runner, proc, workspace = wsl_runner
    runner._cancel_event.set()
    result = runner.run_cmd(["true"], workspace, timeout_s=5)
    assert not proc.stdin.started.is_set()
    assert result.error_code == "CANCELLED"


def test_wsl_expired_path_setup_does_not_start_process(wsl_runner, monkeypatch):
    runner, _proc, workspace = wsl_runner
    started = []

    def slow_translate(*_args):
        time.sleep(0.03)
        return "/mnt/c/work"

    monkeypatch.setattr(wsl_module, "windows_abs_to_wsl", slow_translate)
    monkeypatch.setattr(wsl_module.subprocess, "Popen", lambda *a, **kw: started.append(True))
    result = runner.run_cmd(["true"], workspace, timeout_s=0.01)
    assert result.error_code == "TIMEOUT"
    assert started == []


def test_wsl_expired_process_setup_does_not_send_payload(wsl_runner, monkeypatch):
    runner, proc, workspace = wsl_runner

    def slow_start(*_args, **_kwargs):
        time.sleep(0.04)
        return proc

    monkeypatch.setattr(wsl_module.subprocess, "Popen", slow_start)
    monkeypatch.setattr(wsl_module._subproc, "run", lambda *_a, **_kw: None)
    result = runner.run_cmd(["true"], workspace, timeout_s=0.01)
    assert result.error_code == "TIMEOUT"
    assert not proc.stdin.started.is_set()


def test_wsl_unconfirmed_cleanup_after_payload_written_but_flush_blocked(wsl_runner, monkeypatch):
    runner, proc, workspace = wsl_runner

    class FlushBlocked(_BlockedStdin):
        def write(self, payload):
            self.started.set()
            return len(payload)

        def flush(self):
            self.released.wait()
            self.finished.set()

    proc.stdin = FlushBlocked(proc.released)
    monkeypatch.setattr(wsl_module._subproc, "run", lambda *_a, **_kw: None)
    result = runner.run_cmd(["true"], workspace, timeout_s=0.1)
    assert proc.stdin.started.is_set()
    assert proc.stdin.finished.wait(timeout=1)
    assert result.error_code == "KILL_FAILED"


@pytest.mark.parametrize("cancelled", [False, True])
def test_wsl_expired_or_cancelled_payload_is_not_sent(cancelled):
    proc = _Process()
    event = threading.Event()
    if cancelled:
        event.set()
    outcome, writer = wsl_module._write_payload_with_deadline(
        proc, b"payload", time.monotonic() - 1 if not cancelled else time.monotonic() + 1, event
    )
    try:
        assert outcome == ("cancelled" if cancelled else "timeout")
        assert not proc.stdin.started.is_set()
    finally:
        proc.released.set()
        if writer is not None:
            writer.join(timeout=1)
