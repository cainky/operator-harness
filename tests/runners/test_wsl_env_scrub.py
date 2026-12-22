"""The WSL runner must not forward the operator's environment into Linux."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from operator_core.runners.detect import default_distro, wsl_available

pytestmark = pytest.mark.skipif(
    os.name != "nt" or not wsl_available() or not default_distro(),
    reason="needs Windows + a WSL distro",
)


@pytest.fixture
def ws():
    # Under the repo (a C: path) so /mnt/c resolves inside WSL.
    d = Path(tempfile.mkdtemp(dir=Path(__file__).resolve().parents[2]))
    yield d
    import shutil

    shutil.rmtree(d, ignore_errors=True)


def test_wslenv_forwarded_secret_does_not_leak(ws, monkeypatch):
    from operator_core.runners.wsl import WSLRunner

    monkeypatch.setenv("FAKE_SECRET_TOKEN", "sk-leakme123")
    monkeypatch.setenv("WSLENV", "FAKE_SECRET_TOKEN")
    r = WSLRunner(default_distro()).run_cmd(["printenv", "FAKE_SECRET_TOKEN"], ws, timeout_s=60)
    assert "sk-leakme123" not in r.stdout


def test_wsl_command_still_runs_and_times_out(ws):
    from operator_core.runners.wsl import WSLRunner

    distro = default_distro()
    runner = WSLRunner(distro)
    ok = runner.run_cmd(["echo", "hello"], ws, timeout_s=60)
    assert ok.stdout.strip() == "hello"
    start = time.monotonic()
    pid_file = ws / "timeout.pid"
    try:
        slow = runner.run_cmd(
            ["python3", "-c", "import os,pathlib,time; pathlib.Path('timeout.pid').write_text(str(os.getpid())); time.sleep(30)"],
            ws,
            timeout_s=3,
        )
        assert slow.error_code == "TIMEOUT"
        assert time.monotonic() - start < 15
    finally:
        if pid_file.exists():
            subprocess.run(
                ["wsl.exe", "-d", distro, "--", "kill", "-9", pid_file.read_text()],
                capture_output=True,
                timeout=5,
            )
