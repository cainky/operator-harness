"""Trusted helper launches must not resolve from an untrusted current directory."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from operator_core import _subproc


@pytest.mark.skipif(sys.platform != "win32", reason="Windows CreateProcess search order")
def test_bare_executable_does_not_resolve_from_current_directory(tmp_path, monkeypatch):
    system_directory = Path(os.environ["SystemRoot"]) / "System32"
    source = system_directory / "whoami.exe"
    if not source.is_file():
        pytest.skip("whoami.exe is unavailable")
    # A name no system directory can supply; some hosts have docker.exe in System32.
    name = "operator-harness-search-probe"
    shutil.copy2(source, tmp_path / f"{name}.exe")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(system_directory))
    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)

    with pytest.raises(FileNotFoundError):
        _subproc.run([name, "/user"], capture_output=True, timeout=5)

    assert os.environ.get("NoDefaultCurrentDirectoryInExePath") == "1"
