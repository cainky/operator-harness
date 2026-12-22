from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.process_utils import process_alive, wait_dead


def test_process_probe_distinguishes_live_and_exited_processes():
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        assert process_alive(proc.pid)
        proc.kill()
        proc.wait(timeout=5)
        assert wait_dead(proc.pid, within=3)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux procfs")
def test_linux_probe_handles_process_exit_during_stat_read(monkeypatch):
    import os

    monkeypatch.setattr(os, "kill", lambda *_args: None)
    monkeypatch.setattr(Path, "exists", lambda _path: True)
    monkeypatch.setattr(Path, "read_text", Mock(side_effect=ProcessLookupError()))
    assert not process_alive(12345)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process handles")
def test_windows_probe_does_not_mistake_access_denied_for_exit(monkeypatch):
    import ctypes

    kernel = Mock()

    def denied(*_args):
        ctypes.set_last_error(5)  # ERROR_ACCESS_DENIED
        return None

    kernel.OpenProcess.side_effect = denied
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_args, **_kwargs: kernel)
    with pytest.raises(OSError) as exc:
        process_alive(12345)
    assert exc.value.winerror == 5


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process handles")
def test_windows_probe_does_not_mistake_failed_wait_for_exit(monkeypatch):
    import ctypes

    kernel = Mock()
    kernel.OpenProcess.return_value = 42

    def failed_wait(*_args):
        ctypes.set_last_error(6)  # ERROR_INVALID_HANDLE
        return 0xFFFFFFFF

    kernel.WaitForSingleObject.side_effect = failed_wait
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_args, **_kwargs: kernel)
    with pytest.raises(OSError) as exc:
        process_alive(12345)
    assert exc.value.winerror == 6
    kernel.CloseHandle.assert_called_once_with(42)
