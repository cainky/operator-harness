from __future__ import annotations

import io
import subprocess

import pytest

from operator_core.runners import wsl as wsl_module
from operator_core.runners.wsl import WSLRunner


@pytest.mark.parametrize("outcome", ["child", "cwd", "not_found", "execution"])
def test_wsl_receipt_extracts_helper_outcome(outcome):
    receipt = f"output\x1eOH_RESULT:secret:1:{outcome}\x1f\n".encode()
    assert wsl_module._extract_helper_receipt(receipt, "secret") == (b"output", True, outcome)


def test_wsl_receipt_rejects_unknown_outcome():
    output = b"output\x1eOH_RESULT:secret:1:unexpected\x1f\n"
    assert wsl_module._extract_helper_receipt(output, "secret") == (output, False, None)


def test_wsl_reader_start_failure_after_payload_cannot_claim_cleanup(tmp_path, monkeypatch):
    class Process:
        pid = 123
        returncode = 0
        stdin = io.BytesIO()
        stdout = io.BytesIO()
        stderr = io.BytesIO()

        def poll(self):
            return self.returncode

    class Tree:
        def __init__(self, _proc):
            pass

    def fail_thread_start(_thread):
        raise RuntimeError("reader unavailable")

    monkeypatch.setattr(wsl_module, "windows_abs_to_wsl", lambda *_: "/mnt/c/work")
    monkeypatch.setattr(wsl_module, "wsl_available", lambda: True)
    monkeypatch.setattr(wsl_module, "_get_safe_env", lambda: {})
    monkeypatch.setattr(wsl_module, "popen_flags", lambda: (0, False))
    monkeypatch.setattr(wsl_module.subprocess, "Popen", lambda *_a, **_kw: Process())
    monkeypatch.setattr(wsl_module, "ProcessTree", Tree)
    monkeypatch.setattr(wsl_module, "_write_payload_with_deadline", lambda *_: ("sent", None))
    monkeypatch.setattr(wsl_module.threading.Thread, "start", fail_thread_start)
    monkeypatch.setattr(wsl_module, "_abort_started_process", lambda *_: (False, True, []))

    result = WSLRunner(distro="test").run_cmd(["true"], tmp_path)
    assert result.error_code == "KILL_FAILED"


def test_wsl_runner_fails_when_job_cleanup_is_unconfirmed(tmp_path, monkeypatch):
    class Process:
        pid = 123
        returncode = 0
        stdin = io.BytesIO()
        stdout = io.BytesIO(b"ok")
        stderr = io.BytesIO()

        def poll(self):
            return self.returncode

    class UnconfirmedTree:
        contained = True
        cleanup_confirmed = False

        def __init__(self, _proc):
            pass

        def kill_all(self):
            return []

    monkeypatch.setattr(wsl_module, "windows_abs_to_wsl", lambda *_: "/mnt/c/work")
    monkeypatch.setattr(wsl_module, "wsl_available", lambda: True)
    monkeypatch.setattr(wsl_module, "_get_safe_env", lambda: {})
    monkeypatch.setattr(wsl_module, "popen_flags", lambda: (0, False))
    monkeypatch.setattr(wsl_module.subprocess, "Popen", lambda *_args, **_kwargs: Process())
    monkeypatch.setattr(wsl_module, "ProcessTree", UnconfirmedTree)
    monkeypatch.setattr(wsl_module, "_wait_for_process", lambda *_: "exited")

    result = WSLRunner(distro="test").run_cmd(
        cmd=["true"], workspace_root=tmp_path, timeout_s=1
    )

    assert not result.success
    assert result.error_code == "KILL_FAILED"
    assert "cleanup receipt" in result.error_message
    assert result.exit_code == 0


def test_wsl_runner_fails_closed_when_timeout_falls_back_to_windows_kill(tmp_path, monkeypatch):
    class Process:
        pid = 123

        def __init__(self):
            self.returncode = None
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO()
            self.stderr = io.BytesIO()

        def poll(self):
            return self.returncode

        def wait(self, timeout):
            if self.returncode is None:
                raise subprocess.TimeoutExpired("wsl.exe", timeout)
            return self.returncode

    proc = Process()

    class Tree:
        contained = True
        cleanup_confirmed = True

        def __init__(self, _proc):
            pass

        def kill_all(self):
            proc.returncode = 1
            return ["job_terminate"]

    monkeypatch.setattr(wsl_module, "windows_abs_to_wsl", lambda *_: "/mnt/c/work")
    monkeypatch.setattr(wsl_module, "wsl_available", lambda: True)
    monkeypatch.setattr(wsl_module, "_get_safe_env", lambda: {})
    monkeypatch.setattr(wsl_module, "popen_flags", lambda: (0, False))
    monkeypatch.setattr(wsl_module.subprocess, "Popen", lambda *_args, **_kwargs: proc)
    monkeypatch.setattr(wsl_module, "ProcessTree", Tree)
    monkeypatch.setattr(wsl_module, "_write_payload_with_deadline", lambda *_: ("sent", None))
    monkeypatch.setattr(wsl_module, "_wait_for_process", lambda *_: "timeout")
    monkeypatch.setattr(
        wsl_module._subproc,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0),
    )

    result = WSLRunner(distro="test").run_cmd(
        cmd=["sleep", "30"], workspace_root=tmp_path, timeout_s=1
    )

    assert not result.success
    assert result.error_code == "KILL_FAILED"
    assert "cleanup receipt" in result.error_message
