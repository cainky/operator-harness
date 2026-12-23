"""Windows-to-WSL path translation preserves valid output and rejects relative paths."""

from subprocess import CompletedProcess

import pytest

from operator_core.runners import wslpath


def test_windows_to_wsl_preserves_trailing_space(monkeypatch):
    wslpath.windows_abs_to_wsl.cache_clear()
    monkeypatch.setattr(wslpath._subproc, "run", lambda *args, **kwargs: CompletedProcess([], 0, "/mnt/c/item \n", ""))
    try:
        assert wslpath.windows_abs_to_wsl("C:\\item ") == "/mnt/c/item "
    finally:
        wslpath.windows_abs_to_wsl.cache_clear()


@pytest.mark.parametrize("path", ["relative", "C:relative", "\\rooted-without-drive"])
def test_windows_to_wsl_rejects_relative_input_without_invoking_wsl(monkeypatch, path):
    wslpath.windows_abs_to_wsl.cache_clear()
    monkeypatch.setattr(wslpath._subproc, "run", lambda *args, **kwargs: pytest.fail("wsl must not run"))
    with pytest.raises(wslpath.WSLPathError, match="absolute"):
        wslpath.windows_abs_to_wsl(path)
