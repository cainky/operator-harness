"""WSL path translation preserves valid output and rejects relative paths."""

from subprocess import CompletedProcess

import pytest

from operator_core.runners import wslpath


@pytest.mark.parametrize("output", [
    "C:\\path with space \\item \n",
    "\\\\wsl.localhost\\Ubuntu\\home\\user\\item \n",
])
def test_wsl_to_windows_preserves_absolute_paths_and_trailing_space(monkeypatch, output):
    monkeypatch.setattr(wslpath._subproc, "run", lambda *args, **kwargs: CompletedProcess([], 0, output, ""))
    assert wslpath.wsl_to_windows_abs("/any/path") == output.removesuffix("\n")


def test_wsl_to_windows_rejects_drive_relative_output(monkeypatch):
    monkeypatch.setattr(wslpath._subproc, "run", lambda *args, **kwargs: CompletedProcess([], 0, "C:relative\n", ""))
    with pytest.raises(wslpath.WSLPathError, match="Unexpected"):
        wslpath.wsl_to_windows_abs("/any/path")


def test_windows_to_wsl_preserves_trailing_space(monkeypatch):
    wslpath.clear_cache()
    monkeypatch.setattr(wslpath._subproc, "run", lambda *args, **kwargs: CompletedProcess([], 0, "/mnt/c/item \n", ""))
    try:
        assert wslpath.windows_abs_to_wsl("C:\\item ") == "/mnt/c/item "
    finally:
        wslpath.clear_cache()


@pytest.mark.parametrize("path", ["relative", "C:relative", "\\rooted-without-drive"])
def test_windows_to_wsl_rejects_relative_input_without_invoking_wsl(monkeypatch, path):
    wslpath.clear_cache()
    monkeypatch.setattr(wslpath._subproc, "run", lambda *args, **kwargs: pytest.fail("wsl must not run"))
    with pytest.raises(wslpath.WSLPathError, match="absolute"):
        wslpath.windows_abs_to_wsl(path)


def test_wsl_to_windows_rejects_relative_input_without_invoking_wsl(monkeypatch):
    monkeypatch.setattr(wslpath._subproc, "run", lambda *args, **kwargs: pytest.fail("wsl must not run"))
    with pytest.raises(wslpath.WSLPathError, match="absolute"):
        wslpath.wsl_to_windows_abs("relative/path")
