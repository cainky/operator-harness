"""Filesystem tools must re-check paths through anchored directory handles."""

from __future__ import annotations

import os
import subprocess

import pytest

from operator_core.path_jail import validate_path as real_validate_path
from operator_core.tools import filesystem
from operator_core.tools._anchored_fs import AnchoredPath, anchored_path


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_atomic_write_preserves_existing_mode_and_uses_normal_creation_mode(tmp_path):
    from operator_core.tools.filesystem import write_file

    reference = tmp_path / "reference"
    reference.write_text("reference")
    expected_mode = reference.stat().st_mode & 0o777
    assert write_file("new", "content", tmp_path).success
    assert (tmp_path / "new").stat().st_mode & 0o777 == expected_mode

    existing = tmp_path / "existing"
    existing.write_text("before")
    existing.chmod(0o751)
    assert write_file("existing", "after", tmp_path).success
    assert existing.stat().st_mode & 0o777 == 0o751
    assert existing.read_text() == "after"

def _replace_with_outside_link(workspace, outside):
    source = workspace / "sub"
    source.rename(workspace / "sub_before_race")
    _make_directory_link(source, outside)


def _make_directory_link(source, outside):
    if os.name == "nt":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(source), str(outside)],
            capture_output=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            pytest.skip("Cannot create Windows junction")
    else:
        source.symlink_to(outside, target_is_directory=True)


@pytest.mark.parametrize("operation", ["read", "write", "list", "patch", "delete"])
def test_filesystem_operations_reject_directory_swap_after_validation(
    tmp_path, monkeypatch, operation
):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    (workspace / "sub").mkdir(parents=True)
    outside.mkdir()
    (workspace / "sub" / "file.txt").write_text("inside")
    (outside / "file.txt").write_text("outside secret")

    def validate_then_swap(path, root, sensitive_checker=None):
        validated = real_validate_path(path, root, sensitive_checker)
        _replace_with_outside_link(workspace, outside)
        return validated

    monkeypatch.setattr(filesystem, "validate_path", validate_then_swap)
    calls = {
        "read": lambda: filesystem.read_file("sub/file.txt", workspace),
        "write": lambda: filesystem.write_file("sub/file.txt", "overwritten", workspace),
        "list": lambda: filesystem.list_dir("sub", workspace),
        "patch": lambda: filesystem.apply_patch(
            "sub/file.txt", "@@ -1 +1 @@\n-inside\n+changed", workspace
        ),
        "delete": lambda: filesystem.delete_file("sub/file.txt", workspace),
    }

    result = calls[operation]()
    assert not result.success
    assert (outside / "file.txt").read_text() == "outside secret"


@pytest.mark.parametrize("location", ["root", "ancestor"])
@pytest.mark.parametrize("operation", ["read", "write", "list", "patch", "delete"])
def test_workspace_root_swap_is_not_accepted(tmp_path, operation, location):
    parent = tmp_path / "project_parent"
    workspace = parent / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir(parents=True)
    outside.mkdir()
    (workspace / "file.txt").write_text("workspace data")
    (outside / "file.txt").write_text("outside secret")

    if location == "root":
        workspace.rename(parent / "workspace_before_race")
        _make_directory_link(workspace, outside)
    else:
        outside_parent = tmp_path / "outside_parent"
        (outside_parent / "workspace").mkdir(parents=True)
        (outside_parent / "workspace" / "file.txt").write_text("outside secret")
        parent.rename(tmp_path / "project_parent_before_race")
        _make_directory_link(parent, outside_parent)

    calls = {
        "read": lambda: filesystem.read_file("file.txt", workspace),
        "write": lambda: filesystem.write_file("file.txt", "overwritten", workspace),
        "list": lambda: filesystem.list_dir(".", workspace),
        "patch": lambda: filesystem.apply_patch(
            "file.txt", "@@ -1 +1 @@\n-workspace data\n+changed", workspace
        ),
        "delete": lambda: filesystem.delete_file("file.txt", workspace),
    }

    result = calls[operation]()
    assert not result.success
    if location == "root":
        assert (outside / "file.txt").read_text() == "outside secret"
    else:
        assert (outside_parent / "workspace" / "file.txt").read_text() == "outside secret"


def test_read_rejects_workspace_hardlink_to_outside_file(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside-secret.txt"
    outside.write_text("outside secret")
    try:
        os.link(outside, workspace / "notes.txt")
    except OSError as exc:
        pytest.skip(f"Cannot create hard link: {exc}")

    result = filesystem.read_file("notes.txt", workspace)

    assert not result.success
    assert "outside secret" not in (result.content or "")


@pytest.mark.parametrize("operation", ["read", "write", "list", "delete"])
def test_handle_relative_operations_survive_swap_after_open(
    tmp_path, monkeypatch, operation
):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    (workspace / "sub").mkdir(parents=True)
    outside.mkdir()
    (workspace / "sub" / "file.txt").write_text("inside")
    (outside / "file.txt").write_text("outside secret")
    target = workspace / "sub" if operation == "list" else workspace / "sub" / "file.txt"
    safe = anchored_path(workspace, target)

    if operation == "list":
        original = AnchoredPath._entries_windows

        def swap_after_open(handle):
            if os.name == "nt":
                with pytest.raises(OSError):
                    (workspace / "sub").rename(workspace / "sub_before_race")
            else:
                _replace_with_outside_link(workspace, outside)
            return original(handle)

        if os.name == "nt":
            monkeypatch.setattr(AnchoredPath, "_entries_windows", staticmethod(swap_after_open))
        else:
            original_scandir = os.scandir

            def swap_before_scan(directory):
                _replace_with_outside_link(workspace, outside)
                return original_scandir(directory)

            monkeypatch.setattr(os, "scandir", swap_before_scan)
        with safe:
            entries = [entry.name for entry in safe.entries()]
        assert entries == ["file.txt"]
    else:
        with safe:
            if os.name == "nt":
                with pytest.raises(OSError):
                    (workspace / "sub").rename(workspace / "sub_before_race")
            else:
                _replace_with_outside_link(workspace, outside)
            if operation == "read":
                assert safe.read(1024) == b"inside"
            elif operation == "write":
                safe.write(b"still inside")
                destination = "sub" if os.name == "nt" else "sub_before_race"
                assert (workspace / destination / "file.txt").read_text() == "still inside"
            else:
                safe.unlink()
                destination = "sub" if os.name == "nt" else "sub_before_race"
                assert not (workspace / destination / "file.txt").exists()

    assert (outside / "file.txt").read_text() == "outside secret"


@pytest.mark.skipif(os.name != "nt", reason="Windows-specific anchored delete race")
def test_delete_file_does_not_remove_directory_swapped_in_after_validation(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "report.txt"
    target.write_text("file")
    original_anchor = filesystem.anchored_path

    def swap_before_open(root, path, **kwargs):
        path.unlink()
        path.mkdir()
        return original_anchor(root, path, **kwargs)

    monkeypatch.setattr(filesystem, "anchored_path", swap_before_open)

    result = filesystem.delete_file("report.txt", workspace)

    assert not result.success
    assert target.is_dir()


@pytest.mark.skipif(os.name != "nt", reason="Windows-specific anchored write race")
def test_write_file_does_not_replace_directory_swapped_in_after_validation(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "report.txt"
    target.write_text("file")
    original_anchor = filesystem.anchored_path

    def swap_before_open(root, path, **kwargs):
        path.unlink()
        path.mkdir()
        return original_anchor(root, path, **kwargs)

    monkeypatch.setattr(filesystem, "anchored_path", swap_before_open)

    result = filesystem.write_file("report.txt", "replacement", workspace)

    assert not result.success
    assert target.is_dir()


def test_directory_entries_are_streamed(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "one.txt").write_text("1")
    (workspace / "two.txt").write_text("2")

    with anchored_path(workspace, workspace) as safe:
        entries = safe.entries()
        assert iter(entries) is entries
        assert next(entries).name in {"one.txt", "two.txt"}


def test_anchored_path_rejects_parent_components_without_validate_path(tmp_path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("outside secret")

    with pytest.raises(OSError, match="traversal component"):
        anchored_path(workspace, workspace / ".." / "outside" / "secret.txt")

    assert secret.read_text() == "outside secret"


def test_anchored_path_bounds_direct_caller_component_count(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace.joinpath(*(["part"] * 51), "file.txt")

    with pytest.raises(OSError, match="exceeds 50 components"):
        anchored_path(workspace, target)


@pytest.mark.skipif(os.name == "nt", reason="POSIX anchoring flags are not used on Windows")
def test_anchored_path_fails_closed_without_no_follow_flag(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.delattr(os, "O_NOFOLLOW")

    with pytest.raises(OSError, match="no-follow traversal is unavailable"):
        anchored_path(workspace, workspace / "file.txt")


@pytest.mark.skipif(os.name != "nt", reason="Windows FILE_RENAME_INFORMATION path handling")
def test_windows_atomic_rename_preserves_astral_unicode_filename(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "report-\U0001f600.txt"

    with anchored_path(workspace, target) as safe:
        safe.write(b"unicode filename")

    with anchored_path(workspace, target) as safe:
        assert safe.read(100) == b"unicode filename"
