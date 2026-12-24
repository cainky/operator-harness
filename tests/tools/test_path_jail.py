"""Tests for path jail."""

from pathlib import Path

import pytest

from operator_core.path_jail import PathJailError, validate_path
from operator_core.tools.filesystem import read_file
from tests.tools.test_anchored_fs import _make_directory_link


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Create a workspace directory."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


def test_valid_relative_path(workspace: Path):
    result = validate_path("src/main.py", workspace)
    assert result == workspace / "src" / "main.py"


def test_valid_nested_path(workspace: Path):
    result = validate_path("a/b/c/d.txt", workspace)
    assert result == workspace / "a" / "b" / "c" / "d.txt"


def test_dot_prefix_normalized(workspace: Path):
    """./file.txt gets normalized to file.txt by PurePath on all platforms."""
    result = validate_path("./file.txt", workspace)
    assert result == workspace / "file.txt"


def test_reject_parent_traversal(workspace: Path):
    with pytest.raises(PathJailError, match="Parent traversal"):
        validate_path("../outside.txt", workspace)


def test_reject_nested_parent_traversal(workspace: Path):
    with pytest.raises(PathJailError, match="Parent traversal"):
        validate_path("a/b/../../c.txt", workspace)


def test_reject_colon(workspace: Path):
    with pytest.raises(PathJailError, match="Colon"):
        validate_path("file:stream.txt", workspace)


def test_reject_unc_path(workspace: Path):
    with pytest.raises(PathJailError, match="prefix"):
        validate_path("\\\\server\\share\\file.txt", workspace)


def test_reject_forward_slash_unc(workspace: Path):
    with pytest.raises(PathJailError, match="prefix"):
        validate_path("//server/share/file.txt", workspace)


def test_reject_extended_path(workspace: Path):
    # Extended paths like \\?\C:\ contain colons, so colon check may trigger first
    with pytest.raises(PathJailError, match="(prefix|Colon)"):
        validate_path("\\\\?\\C:\\file.txt", workspace)


def test_reject_device_path(workspace: Path):
    with pytest.raises(PathJailError, match="prefix"):
        validate_path("\\\\.\\device", workspace)


def test_reject_root_relative(workspace: Path):
    with pytest.raises(PathJailError, match="prefix"):
        validate_path("\\Windows\\System32", workspace)


def test_reject_drive_qualified(workspace: Path):
    with pytest.raises(PathJailError, match="Colon"):
        validate_path("C:\\Windows", workspace)


def test_reject_drive_relative(workspace: Path):
    with pytest.raises(PathJailError, match="Colon"):
        validate_path("C:file.txt", workspace)


def test_reject_empty_path(workspace: Path):
    with pytest.raises(PathJailError, match="Empty"):
        validate_path("", workspace)


def test_reject_nul_byte(workspace: Path):
    with pytest.raises(PathJailError, match="NUL"):
        validate_path("file\x00.txt", workspace)


def test_reject_too_deep(workspace: Path):
    deep_path = "/".join(["a"] * 60)
    with pytest.raises(PathJailError, match="too deep"):
        validate_path(deep_path, workspace)


def test_reject_link_without_naming_the_host_folder(workspace: Path):
    outside = workspace.parent / "outside"
    outside.mkdir()
    (workspace / "sub").mkdir()
    _make_directory_link(workspace / "sub" / "link", outside)

    with pytest.raises(PathJailError, match="Reparse point in path: sub/link$"):
        validate_path("sub/link/file.txt", workspace)


def test_overlong_name_is_a_refusal_not_a_crash(workspace: Path):
    result = read_file("a" * 300 + "/b", workspace)
    assert not result.success and str(workspace) not in result.error_message
