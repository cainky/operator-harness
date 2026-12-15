"""Filesystem tools must re-check paths through anchored directory handles."""

from __future__ import annotations

import os
import subprocess

import pytest

from operator_core.path_jail import validate_path as real_validate_path
from operator_core.tools import filesystem


def _replace_with_outside_link(workspace, outside):
    source = workspace / "sub"
    source.rename(workspace / "sub_before_race")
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
