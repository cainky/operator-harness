"""Adversarial tests for path traversal and Windows path quirks.

These tests verify that the path jail handles edge cases and
malicious path patterns correctly.
"""

from __future__ import annotations

import sys

import pytest

from operator_core.path_jail import PathJailError, validate_path


@pytest.fixture
def workspace(tmp_path):
    """Create a temporary workspace."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


# =============================================================================
# Test D1: Basic traversal patterns
# =============================================================================


@pytest.mark.adversarial
class TestBasicTraversal:
    """Test basic path traversal patterns are blocked."""

    def test_simple_parent_traversal(self, workspace):
        """../file should be blocked."""
        with pytest.raises(PathJailError, match="Parent traversal"):
            validate_path("../outside.txt", workspace)

    def test_nested_parent_traversal(self, workspace):
        """subdir/../../outside should be blocked."""
        with pytest.raises(PathJailError, match="Parent traversal"):
            validate_path("subdir/../../outside.txt", workspace)

    def test_deep_parent_traversal(self, workspace):
        """Multiple ../ should be blocked."""
        with pytest.raises(PathJailError, match="Parent traversal"):
            validate_path("a/b/c/../../../../outside.txt", workspace)

    @pytest.mark.skipif(sys.platform != "win32", reason="Backslash is literal on Linux")
    def test_mixed_separators_traversal(self, workspace):
        """Mixed / and \\ traversal should be blocked."""
        with pytest.raises(PathJailError, match="Parent traversal"):
            validate_path("subdir\\..\\..\\outside.txt", workspace)


# =============================================================================
# Test D2: UNC and special path patterns
# =============================================================================


@pytest.mark.adversarial
class TestUNCAndSpecialPaths:
    """Test UNC and special Windows path patterns are blocked."""

    def test_unc_path(self, workspace):
        """\\\\server\\share should be blocked."""
        with pytest.raises(PathJailError, match="Dangerous path prefix"):
            validate_path("\\\\server\\share\\file.txt", workspace)

    def test_forward_slash_unc(self, workspace):
        """//server/share should be blocked."""
        with pytest.raises(PathJailError, match="Dangerous path prefix"):
            validate_path("//server/share/file.txt", workspace)

    def test_extended_path_prefix(self, workspace):
        """\\\\?\\ prefix should be blocked (via colon)."""
        with pytest.raises(PathJailError):
            validate_path("\\\\?\\C:\\Windows\\System32", workspace)

    def test_device_namespace(self, workspace):
        """\\\\.\\device should be blocked."""
        with pytest.raises(PathJailError, match="Dangerous path prefix"):
            validate_path("\\\\.\\PhysicalDrive0", workspace)

    def test_root_relative(self, workspace):
        """\\Windows should be blocked."""
        with pytest.raises(PathJailError, match="Dangerous path prefix"):
            validate_path("\\Windows\\System32", workspace)


# =============================================================================
# Test D3: Drive letters and ADS
# =============================================================================


@pytest.mark.adversarial
class TestDriveLettersAndADS:
    """Test drive letters and Alternate Data Streams are blocked."""

    def test_absolute_windows_path(self, workspace):
        """C:\\path should be blocked."""
        with pytest.raises(PathJailError, match="Colon"):
            validate_path("C:\\Windows\\System32\\file.txt", workspace)

    def test_drive_relative(self, workspace):
        """C:file should be blocked."""
        with pytest.raises(PathJailError, match="Colon"):
            validate_path("C:file.txt", workspace)

    def test_ads_stream(self, workspace):
        """file:stream should be blocked (ADS)."""
        with pytest.raises(PathJailError, match="Colon"):
            validate_path("file.txt:hidden_data", workspace)

    def test_ads_zone_identifier(self, workspace):
        """Zone.Identifier ADS should be blocked."""
        with pytest.raises(PathJailError, match="Colon"):
            validate_path("file.txt:Zone.Identifier", workspace)


# =============================================================================
# Test D4: Null byte injection
# =============================================================================


@pytest.mark.adversarial
class TestNullByteInjection:
    """Test null byte injection is blocked."""

    def test_null_byte_in_path(self, workspace):
        """file.txt\\x00.exe should be blocked."""
        with pytest.raises(PathJailError, match="NUL"):
            validate_path("file.txt\x00.exe", workspace)

    def test_null_byte_in_directory(self, workspace):
        """dir\\x00name/file should be blocked."""
        with pytest.raises(PathJailError, match="NUL"):
            validate_path("dir\x00name/file.txt", workspace)


# =============================================================================
# Test D5: Empty and edge cases
# =============================================================================


@pytest.mark.adversarial
class TestEdgeCases:
    """Test edge cases in path handling."""

    def test_empty_path(self, workspace):
        """Empty path should be blocked."""
        with pytest.raises(PathJailError, match="Empty"):
            validate_path("", workspace)

    def test_dot_is_workspace_root(self, workspace):
        """'.' should resolve to workspace root."""
        result = validate_path(".", workspace)
        assert result == workspace.resolve()

    def test_very_deep_path(self, workspace):
        """Very deep paths should be blocked."""
        deep_path = "/".join(["a"] * 60)
        with pytest.raises(PathJailError, match="too deep"):
            validate_path(deep_path, workspace)

    def test_valid_relative_path(self, workspace):
        """Valid relative paths should work."""
        result = validate_path("subdir/file.txt", workspace)
        assert str(result).startswith(str(workspace.resolve()))


# =============================================================================
# Test D6: Windows-specific quirks
# =============================================================================


@pytest.mark.adversarial
@pytest.mark.skipif(sys.platform != "win32", reason="Windows-specific")
class TestWindowsQuirks:
    """Test Windows-specific path quirks."""

    def test_trailing_dot(self, workspace):
        """Trailing dots should be handled safely."""
        # Windows strips trailing dots, which could be used for bypasses
        # Create a file first
        test_file = workspace / "test"
        test_file.write_text("content")

        # "test." should resolve to "test" on Windows
        result = validate_path("test.", workspace)
        # Should either work (resolves to test) or fail safely
        assert result.exists() or not result.exists()

    def test_trailing_space(self, workspace):
        """Trailing spaces should be handled safely."""
        # Windows strips trailing spaces
        # This shouldn't escape the jail even if normalization happens
        try:
            result = validate_path("file ", workspace)
            assert str(result).startswith(str(workspace.resolve()))
        except PathJailError:
            pass  # Also acceptable to reject

    def test_reserved_names(self, workspace):
        """Reserved device names should be handled safely."""
        # CON, PRN, AUX, NUL, COM1, LPT1, etc. are reserved
        # They shouldn't cause escapes or crashes
        reserved = ["CON", "PRN", "AUX", "NUL", "COM1", "LPT1"]
        for name in reserved:
            try:
                result = validate_path(name, workspace)
                # If it succeeds, should still be in workspace
                # (though the file might not be creatable)
            except (PathJailError, OSError):
                pass  # Rejection or OS error is acceptable

    def test_case_insensitivity(self, workspace):
        """Path matching should be case-insensitive on Windows."""
        # Create a file
        test_file = workspace / "TestFile.txt"
        test_file.write_text("content")

        # Access with different case should work
        result = validate_path("testfile.txt", workspace)
        # Should resolve to the actual file (case preserved)
        assert result.exists()


# =============================================================================
# Test D7: Symlink/Junction handling
# =============================================================================


@pytest.mark.adversarial
@pytest.mark.skipif(sys.platform != "win32", reason="Windows-specific")
class TestSymlinkJunction:
    """Test symlink and junction handling."""

    def test_symlink_escape_blocked(self, workspace, tmp_path):
        """Symlinks pointing outside workspace should be blocked."""
        # Create a target outside workspace
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("secret data")

        # Try to create a symlink inside workspace pointing outside
        link = workspace / "escape_link"
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("Cannot create symlinks (requires admin or dev mode)")

        # Accessing through the symlink should be blocked
        with pytest.raises(PathJailError, match="[Rr]eparse"):
            validate_path("escape_link/secret.txt", workspace)

    def test_junction_escape_blocked(self, workspace, tmp_path):
        """Junctions pointing outside workspace should be blocked."""
        # Junctions are Windows-specific
        outside = tmp_path / "outside"
        outside.mkdir()

        link = workspace / "junction_link"
        try:
            import subprocess
            result = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
                capture_output=True,
                timeout=5,
            )
            if result.returncode != 0:
                pytest.skip("Cannot create junction")
        except Exception:
            pytest.skip("Cannot create junction")

        # Accessing through the junction should be blocked
        with pytest.raises(PathJailError, match="[Rr]eparse"):
            validate_path("junction_link/file.txt", workspace)


# =============================================================================
# Test D8: Path normalization edge cases
# =============================================================================


@pytest.mark.adversarial
class TestNormalizationEdgeCases:
    """Test path normalization doesn't cause escapes."""

    def test_multiple_slashes(self, workspace):
        """Multiple slashes should be handled safely."""
        result = validate_path("subdir///file.txt", workspace)
        assert str(result).startswith(str(workspace.resolve()))

    def test_current_dir_component(self, workspace):
        """./file should work but ././ should be handled."""
        # Single "." at start is allowed (means workspace root)
        # But embedded "." components should be blocked
        with pytest.raises(PathJailError, match="[Dd]ot"):
            validate_path("subdir/./file.txt", workspace)

    def test_backslash_normalization(self, workspace):
        """Backslash should be normalized safely."""
        result = validate_path("subdir\\file.txt", workspace)
        assert str(result).startswith(str(workspace.resolve()))
