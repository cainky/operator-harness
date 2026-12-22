"""Tests for WSL path translation utilities."""

from __future__ import annotations

import sys

import pytest

# Skip all tests if not on Windows
pytestmark = pytest.mark.skipif(
    sys.platform != "win32",
    reason="WSL path tests only run on Windows",
)


@pytest.fixture
def wsl_available():
    """Check if WSL is available with at least one distro."""
    from operator_core.runners.detect import default_distro
    from operator_core.runners.detect import wsl_available as check_wsl
    if not check_wsl():
        pytest.skip("WSL not available")
    if not default_distro():
        pytest.skip("WSL has no installed distros")
    return True


@pytest.fixture
def temp_workspace(tmp_path):
    """Create a temporary workspace."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace


class TestWindowsAbsToWSL:
    """Test Windows to WSL path translation."""

    def test_translates_temp_path(self, wsl_available, temp_workspace):
        """Test translating a temp workspace path."""
        from operator_core.runners.wslpath import windows_abs_to_wsl

        result = windows_abs_to_wsl(str(temp_workspace), None)

        # Should start with /
        assert result.startswith("/"), f"Expected WSL path to start with /, got: {result}"

        # Should contain the workspace basename
        assert temp_workspace.name in result, f"Expected {temp_workspace.name} in {result}"

    def test_translates_c_drive(self, wsl_available):
        """Test translating a C: drive path."""
        from operator_core.runners.wslpath import windows_abs_to_wsl

        result = windows_abs_to_wsl("C:\\Windows", None)

        # Should map to /mnt/c/Windows or similar
        assert result.startswith("/"), f"Expected WSL path to start with /, got: {result}"
        assert "windows" in result.lower() or "Windows" in result

    def test_caches_results(self, wsl_available, temp_workspace):
        """Test that path translation results are cached."""
        from operator_core.runners.wslpath import clear_cache, windows_abs_to_wsl

        clear_cache()

        path_str = str(temp_workspace)

        # First call
        result1 = windows_abs_to_wsl(path_str, None)

        # Second call should hit cache
        result2 = windows_abs_to_wsl(path_str, None)

        assert result1 == result2

    def test_error_on_invalid_path(self, wsl_available):
        """Test error handling for invalid paths."""
        from operator_core.runners.wslpath import WSLPathError, windows_abs_to_wsl

        with pytest.raises(WSLPathError):
            windows_abs_to_wsl("Z:\\NonExistent\\Path\\That\\Cannot\\Exist", None)


class TestWSLToWindowsAbs:
    """Test WSL to Windows path translation."""

    def test_translates_linux_filesystem_path(self, wsl_available):
        from pathlib import PureWindowsPath

        from operator_core.runners.wslpath import wsl_to_windows_abs

        result = wsl_to_windows_abs("/tmp")
        assert PureWindowsPath(result).is_absolute()
        assert result.lower().startswith("\\\\wsl")

    def test_translates_mnt_path(self, wsl_available):
        """Test translating a /mnt/c path back to Windows."""
        from operator_core.runners.wslpath import wsl_to_windows_abs

        result = wsl_to_windows_abs("/mnt/c/Windows", None)

        # Should be a Windows path
        assert len(result) >= 2 and result[1] == ":", f"Expected Windows path, got: {result}"
        assert "Windows" in result or "windows" in result.lower()

    def test_round_trip(self, wsl_available, temp_workspace):
        """Test round-trip translation."""
        from operator_core.runners.wslpath import windows_abs_to_wsl, wsl_to_windows_abs

        original = str(temp_workspace.resolve())

        # Windows -> WSL -> Windows
        wsl_path = windows_abs_to_wsl(original, None)
        back = wsl_to_windows_abs(wsl_path, None)

        # Normalize for comparison (case-insensitive on Windows)
        assert original.lower() == back.lower(), f"Round trip failed: {original} -> {wsl_path} -> {back}"
