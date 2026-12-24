"""Isolated runs preserve the original and produce applicable patches."""

import os
import stat
import subprocess

import pytest
from typer.testing import CliRunner

from operator_core.cli import app
from operator_core.isolated_workspace import IsolatedWorkspace, IsolationError


def test_patch_covers_modified_deleted_added_and_binary_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "old.txt").write_text("old\n")
    (source / "deleted.txt").write_text("delete\n")
    (source / ".gitignore").write_text("ignored.bin\n")
    (source / ".gitattributes").write_text("*.txt text eol=lf\n")
    patch = tmp_path / "changes.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "old.txt").write_text("new\n")
        original_time = (isolated.baseline / "old.txt").stat()
        os.utime(isolated.work / "old.txt", ns=(original_time.st_atime_ns, original_time.st_mtime_ns))
        (isolated.work / "deleted.txt").unlink()
        (isolated.work / "ignored.bin").write_bytes(b"\x00\x01\xff")
        isolated.export_patch(patch)
    assert (source / "old.txt").read_text() == "old\n"
    assert (source / "deleted.txt").exists()
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code == 0, result.output
    assert (source / "old.txt").read_text() == "new\n"
    expected = b"new\r\n" if os.name == "nt" else b"new\n"
    assert (source / "old.txt").read_bytes() == expected
    assert not (source / "deleted.txt").exists()
    assert (source / "ignored.bin").read_bytes() == b"\x00\x01\xff"


@pytest.mark.skipif(os.name != "nt", reason="Windows case-insensitive paths")
@pytest.mark.parametrize("git_is_file", [False, True])
def test_isolated_workflow_ignores_case_variants_of_root_metadata(tmp_path, git_is_file):
    source = tmp_path / "source"
    source.mkdir()
    git = source / ".GIT"
    if git_is_file:
        git.write_text("before")
        git_state = git
    else:
        git.mkdir()
        git_state = git / "state"
        git_state.write_text("before")
    (source / ".RUNS").mkdir()
    (source / ".RUNS" / "state").write_text("before")
    (source / "file.txt").write_text("before")
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        assert not (isolated.work / ".git").exists()
        assert not (isolated.work / ".runs").exists()
        (isolated.work / "file.txt").write_text("after")
        isolated.finalize_patch(patch)
    git_state.write_text("changed")
    (source / ".RUNS" / "state").write_text("changed")
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code == 0, result.output
    assert (source / "file.txt").read_text() == "after"


@pytest.mark.skipif(os.name != "nt", reason="Windows case-insensitive paths")
def test_cli_rejects_case_variant_of_git_metadata(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / ".GIT").mkdir()
    config = source / ".GIT" / "config"
    config.write_bytes(b"before\n")
    patch = tmp_path / "unsafe.patch"
    with IsolatedWorkspace(source) as isolated:
        isolated.export_patch(patch)
    with patch.open("ab") as stream:
        stream.write(b"diff --git a/.GIT/config b/.GIT/config\n"
                     b"--- a/.GIT/config\n+++ b/.GIT/config\n"
                     b"@@ -1 +1 @@\n-before\n+after\n")
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert config.read_bytes() == b"before\n"


@pytest.mark.skipif(os.name != "posix", reason="POSIX case-sensitive metadata names")
def test_isolated_workflow_keeps_case_distinct_runs_directory(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / ".RUNS").mkdir()
    if (source / ".runs").exists():
        pytest.skip("filesystem is case-insensitive")
    (source / ".RUNS" / "file").write_text("data")
    with IsolatedWorkspace(source) as isolated:
        assert (isolated.work / ".RUNS" / "file").read_text() == "data"


def test_no_change_patch_is_applicable(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "file.txt").write_text("unchanged", encoding="utf-8")
    patch = tmp_path / "empty.patch"
    with IsolatedWorkspace(source) as isolated:
        isolated.finalize_patch(patch)
    assert patch.read_bytes().startswith(b"# operator-harness-baseline-v1 ")
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code == 0, result.output
    assert (source / "file.txt").read_text(encoding="utf-8") == "unchanged"


def test_versioned_baseline_fingerprint_remains_compatible(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    source.chmod(0o755)
    (source / "b").write_bytes(b"first\r\n")
    (source / "b").chmod(0o644)
    (source / "dir").mkdir()
    (source / "dir").chmod(0o755)
    (source / "dir" / "z").write_bytes(b"\x00\xff")
    (source / "dir" / "z").chmod(0o644)
    (source / "empty").mkdir()
    (source / "empty").chmod(0o755)
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        isolated.finalize_patch(patch)
    expected = (
        "1c3f92062452fe0d9f86db6e0b173eca5d5da340a85c218686481acc2d903587"
        if os.name == "posix" else
        "57e653c44e24d204a3f8cc2de54c3d9df6057a91e35de0fd738f348b789d90e6"
    )
    assert patch.read_bytes() == f"# operator-harness-baseline-v1 {os.name} {expected}\n".encode()


def test_workspace_entry_limit_stops_directory_enumeration_early(tmp_path, monkeypatch):
    import operator_core.isolated_workspace as module

    source = tmp_path / "source"
    source.mkdir()
    for index in range(10):
        (source / str(index)).write_text("data")
    real_scandir = os.scandir
    seen = []

    class CountingScandir:
        def __init__(self, path):
            self.inner = real_scandir(path)

        def __enter__(self):
            self.inner.__enter__()
            return self

        def __exit__(self, *args):
            return self.inner.__exit__(*args)

        def __iter__(self):
            return self

        def __next__(self):
            entry = next(self.inner)
            seen.append(entry.name)
            return entry

    monkeypatch.setattr(module, "_MAX_FILES", 2)
    monkeypatch.setattr(os, "scandir", CountingScandir)
    with pytest.raises(IsolationError, match="copy limits"):
        module._validate_tree(source, source=True)
    assert len(seen) == 3


@pytest.mark.parametrize("attribute", ["*.txt text eol=lf\n", "*.txt text eol=crlf\n"])
@pytest.mark.parametrize("before,after", [(b"a\r\n", b"b\n"), (b"a\n", b"b\r\n")])
@pytest.mark.parametrize("nested", [False, True])
def test_cli_applies_exact_checked_bytes_with_repository_attributes(tmp_path, attribute, before, after, nested):
    source = tmp_path / "source"
    source.mkdir()
    relative = "nested/data.txt" if nested else "data.txt"
    data = source / relative
    data.parent.mkdir(exist_ok=True)
    (data.parent / ".gitattributes").write_text(attribute, encoding="utf-8")
    data.write_bytes(before)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(["git", "init", "--quiet"], cwd=source, check=True, creationflags=flags)
    subprocess.run(["git", "add", "."], cwd=source, check=True, creationflags=flags,
                   capture_output=True)
    index = (source / ".git" / "index").read_bytes()
    patch = tmp_path / "change.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / relative).write_bytes(after)
        isolated.finalize_patch(patch)
    assert b"GIT binary patch" not in patch.read_bytes()

    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code == 0, result.output
    assert data.read_bytes() == after
    assert (source / ".git" / "index").read_bytes() == index


def test_cli_applies_empty_patch_and_rejects_conflicts(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    file = source / "file.txt"
    file.write_bytes(b"before\n")
    empty = tmp_path / "empty.patch"
    changed = tmp_path / "changed.patch"
    with IsolatedWorkspace(source) as isolated:
        isolated.export_patch(empty)
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "file.txt").write_bytes(b"after\n")
        isolated.finalize_patch(changed)
    cli = CliRunner()
    assert cli.invoke(app, ["apply-isolated-patch", str(empty), "--workspace", str(source)]).exit_code == 0
    file.write_bytes(b"conflicting\n")
    result = cli.invoke(app, ["apply-isolated-patch", str(changed), "--workspace", str(source)])
    assert result.exit_code != 0
    assert file.read_bytes() == b"conflicting\n"


def test_cli_accepts_zero_byte_patch_but_rejects_invalid_payload(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    empty = tmp_path / "empty.patch"
    empty.write_bytes(b"")
    cli = CliRunner()
    assert cli.invoke(app, ["apply-isolated-patch", str(empty), "--workspace", str(source)]).exit_code == 0
    patch = tmp_path / "invalid.patch"
    with IsolatedWorkspace(source) as isolated:
        isolated.finalize_patch(patch)
    with patch.open("ab") as stream:
        stream.write(b"not a patch\n")
    assert cli.invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)]).exit_code != 0


def test_cli_rejects_target_changed_outside_patch_context(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    file = source / "file.txt"
    original = [f"line {index}\n" for index in range(30)]
    file.write_text("".join(original))
    patch = tmp_path / "change.patch"
    with IsolatedWorkspace(source) as isolated:
        checked = original.copy()
        checked[1] = "checked change\n"
        (isolated.work / "file.txt").write_text("".join(checked))
        isolated.finalize_patch(patch)
    drifted = original.copy()
    drifted[-1] = "unreviewed change\n"
    file.write_text("".join(drifted))

    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert file.read_text() == "".join(drifted)


def test_cli_rejects_unrelated_workspace_drift(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "file.txt").write_text("before")
    (source / "config.txt").write_text("checked configuration")
    patch = tmp_path / "change.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "file.txt").write_text("after")
        isolated.finalize_patch(patch)
    (source / "config.txt").write_text("changed configuration")

    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert (source / "file.txt").read_text() == "before"


@pytest.mark.parametrize("drift", ["add_file", "remove_file", "add_directory", "remove_directory"])
def test_cli_rejects_workspace_tree_drift(tmp_path, drift):
    source = tmp_path / "source"
    source.mkdir()
    (source / "existing.txt").write_text("before")
    (source / "empty").mkdir()
    patch = tmp_path / "unchanged.patch"
    with IsolatedWorkspace(source) as isolated:
        isolated.finalize_patch(patch)
    if drift == "add_file":
        (source / "new.txt").write_text("new")
    elif drift == "remove_file":
        (source / "existing.txt").unlink()
    elif drift == "add_directory":
        (source / "newdir").mkdir()
    else:
        (source / "empty").rmdir()
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert "workspace differs" in result.output


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission semantics")
def test_cli_rejects_unrelated_mode_drift(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    file = source / "file.txt"
    file.write_text("before")
    file.chmod(0o644)
    patch = tmp_path / "unchanged.patch"
    with IsolatedWorkspace(source) as isolated:
        isolated.finalize_patch(patch)
    file.chmod(0o600)
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert file.stat().st_mode & 0o777 == 0o600


def test_cli_rejects_patch_paths_outside_workspace(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"before\n")
    patch = tmp_path / "unsafe.patch"
    with IsolatedWorkspace(source) as isolated:
        isolated.export_patch(patch)
    with patch.open("ab") as stream:
        stream.write(b"diff --git a/../outside.txt b/../outside.txt\n"
                     b"--- a/../outside.txt\n+++ b/../outside.txt\n"
                     b"@@ -1 +1 @@\n-before\n+after\n")
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert outside.read_bytes() == b"before\n"


def test_cli_rejects_nonempty_content_without_a_patch(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    patch = tmp_path / "invalid.patch"
    patch.write_text("not a patch\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert list(source.iterdir()) == []


def test_cli_rejects_legacy_patch_without_baseline_fingerprint(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    file = source / "file.txt"
    file.write_text("before\n")
    patch = tmp_path / "legacy.patch"
    patch.write_bytes(b"diff --git a/file.txt b/file.txt\n"
                      b"--- a/file.txt\n+++ b/file.txt\n"
                      b"@@ -1 +1 @@\n-before\n+after\n")
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert file.read_text() == "before\n"


def test_cli_rejects_patch_to_project_git_metadata(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(["git", "init", "--quiet"], cwd=source, check=True, creationflags=flags)
    config = source / ".git" / "config"
    before = config.read_bytes()
    patch = tmp_path / "unsafe.patch"
    first_line = before.splitlines()[0]
    with IsolatedWorkspace(source) as isolated:
        isolated.export_patch(patch)
    with patch.open("ab") as stream:
        stream.write(b"diff --git a/.git/config b/.git/config\n"
                     b"--- a/.git/config\n+++ b/.git/config\n"
                     b"@@ -1 +1 @@\n-" + first_line + b"\n+malicious\n")
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert config.read_bytes() == before


def test_patch_refuses_original_workspace_and_existing_file(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    existing = tmp_path / "existing.patch"
    existing.write_text("keep")
    with IsolatedWorkspace(source) as isolated:
        with pytest.raises(IsolationError):
            isolated.export_patch(source / "bad.patch")
        with pytest.raises(IsolationError):
            isolated.finalize_patch(source / "bad.patch")
        assert not list(source.glob(".operator-stage-*"))
        with pytest.raises(FileExistsError):
            isolated.export_patch(existing)
    assert existing.read_text() == "keep"


@pytest.mark.parametrize("change", ["add", "remove", "empty"])
def test_unrepresentable_empty_directory_changes_do_not_publish(tmp_path, change):
    source = tmp_path / "source"
    source.mkdir()
    if change in ("remove", "empty"):
        (source / "directory").mkdir()
    if change == "empty":
        (source / "directory" / "file.txt").write_text("data")
    target = tmp_path / "result.patch"

    with IsolatedWorkspace(source) as isolated:
        if change == "add":
            (isolated.work / "directory").mkdir()
        elif change == "remove":
            (isolated.work / "directory").rmdir()
        else:
            (isolated.work / "directory" / "file.txt").unlink()
        with pytest.raises(IsolationError, match="empty-directory"):
            isolated.finalize_patch(target)
        assert not target.exists()
        assert not list(tmp_path.glob(".operator-stage-*"))


def test_patch_can_fill_an_existing_empty_directory(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "directory").mkdir()
    target = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "directory" / "file.txt").write_text("data")
        isolated.finalize_patch(target)
    subprocess.run(["git", "apply", "--binary", str(target)], cwd=source, check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert (source / "directory" / "file.txt").read_text() == "data"


def test_patch_removes_directories_with_their_last_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    directory = source / "outer" / "inner"
    directory.mkdir(parents=True)
    (directory / "file.txt").write_text("data")
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "outer" / "inner" / "file.txt").unlink()
        (isolated.work / "outer" / "inner").rmdir()
        (isolated.work / "outer").rmdir()
        isolated.finalize_patch(patch)
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code == 0, result.output
    assert not (source / "outer").exists()


@pytest.mark.parametrize("outside", [False, True])
def test_isolated_workspace_rejects_hardlinked_source_files(tmp_path, outside):
    source = tmp_path / "source"
    source.mkdir()
    (source / "first.txt").write_text("data")
    try:
        os.link(source / "first.txt", (tmp_path if outside else source) / "second.txt")
    except OSError:
        pytest.skip("hard links are unavailable")
    with pytest.raises(IsolationError, match="hard.link"):
        with IsolatedWorkspace(source):
            pass


def test_cli_rejects_target_hardlinked_after_export(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    target = source / "file.txt"
    target.write_text("before")
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "file.txt").write_text("after")
        isolated.finalize_patch(patch)
    link = tmp_path / "other.txt"
    try:
        os.link(target, link)
    except OSError:
        pytest.skip("hard links are unavailable")
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert target.read_text() == link.read_text() == "before"
    assert os.path.samefile(target, link)


@pytest.mark.skipif(os.name != "nt", reason="Windows junction semantics")
def test_cli_rejects_junction_added_after_export(tmp_path):
    source = tmp_path / "source"
    directory = source / "sub"
    directory.mkdir(parents=True)
    (directory / "file.txt").write_text("before")
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "sub" / "file.txt").write_text("after")
        isolated.finalize_patch(patch)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file.txt").write_text("before")
    (directory / "file.txt").unlink()
    directory.rmdir()
    result = subprocess.run(["cmd", "/c", "mklink", "/J", str(directory), str(outside)],
                            capture_output=True, timeout=5,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        pytest.skip("junction creation is unavailable")
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert "links are not supported" in result.output
    assert (outside / "file.txt").read_text() == "before"


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission semantics")
@pytest.mark.parametrize("change", ["expose", "set_user_id", "restrict", "directory", "new_file", "root"])
def test_unrepresentable_permissions_do_not_publish(tmp_path, change):
    source = tmp_path / "source"
    source.mkdir(mode=0o755)
    file = source / "file"
    file.write_text("data")
    file.chmod({"expose": 0o600, "set_user_id": 0o4755}.get(change, 0o644))
    target = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        if change == "expose":
            (isolated.work / "file").chmod(0o644)
        elif change == "set_user_id":
            (isolated.work / "file").write_text("changed")
            (isolated.work / "file").chmod(0o4755)
        elif change == "restrict":
            (isolated.work / "file").chmod(0o600)
        elif change == "directory":
            (isolated.work / "dir").mkdir(mode=0o700)
            (isolated.work / "dir" / "file").write_text("data")
        elif change == "new_file":
            (isolated.work / "new").write_text("data")
            (isolated.work / "new").chmod(0o600)
        else:
            isolated.work.chmod(0o700)
        with pytest.raises(IsolationError, match="permission changes"):
            isolated.finalize_patch(target)
        assert not target.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission semantics")
@pytest.mark.parametrize("umask", [0o022, 0o002, 0o077])
@pytest.mark.parametrize("mode", [0o600, 0o640, 0o644, 0o664, 0o755, 0o775, 0o777])
def test_applying_keeps_the_permissions_of_changed_files(tmp_path, mode, umask):
    source = tmp_path / "source"
    source.mkdir()
    for name in ("content", "execute"):
        (source / name).write_text("before")
        (source / name).chmod(mode)
    patch = tmp_path / "result.patch"
    previous = os.umask(umask)
    try:
        with IsolatedWorkspace(source) as isolated:
            (isolated.work / "content").write_text("after")
            (isolated.work / "execute").chmod(mode ^ (mode & 0o444) >> 2)
            if umask != 0o077:  # a private new file cannot be represented
                (isolated.work / "new").mkdir()
                (isolated.work / "new" / "file").write_text("new")
            isolated.finalize_patch(patch)
        result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    finally:
        os.umask(previous)
    assert result.exit_code == 0, result.output

    def mode_of(name):
        return stat.S_IMODE((source / name).stat().st_mode)

    assert (source / "content").read_text() == "after" and mode_of("content") == mode
    executable = mode | (mode & 0o444) >> 2
    assert mode_of("execute") == (mode & ~0o111 if mode & 0o100 else executable)
    if umask != 0o077:
        assert (mode_of("new"), mode_of("new/file")) == (0o755, 0o644)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission semantics")
@pytest.mark.parametrize("name", ["tab\tname.txt", "line\nname.txt"])
def test_cli_handles_special_filenames_when_checking_permissions(tmp_path, name):
    source = tmp_path / "source"
    source.mkdir()
    file = source / name
    file.write_text("before")
    file.chmod(0o644)
    private = source / "unmodified.txt"
    private.write_text("private")
    private.chmod(0o600)
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / name).write_text("after")
        isolated.finalize_patch(patch)

    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code == 0, result.output
    assert file.read_text() == "after"
    assert private.stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission semantics")
def test_cli_rejects_private_file_changed_after_export(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    file = source / "private.txt"
    file.write_text("before")
    file.chmod(0o644)
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "private.txt").write_text("after")
        isolated.finalize_patch(patch)
    file.chmod(0o600)

    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert file.read_text() == "before"
    assert file.stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission semantics")
def test_cli_preserves_checked_modes_under_restrictive_umask(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    existing = source / "existing.txt"
    existing.write_text("before")
    existing.chmod(0o644)
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "existing.txt").write_text("after")
        directory = isolated.work / "newdir"
        directory.mkdir(mode=0o755)
        (directory / "new.txt").write_text("new")
        (directory / "new.txt").chmod(0o644)
        isolated.finalize_patch(patch)

    previous_umask = os.umask(0o077)
    try:
        result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    finally:
        os.umask(previous_umask)
    assert result.exit_code == 0, result.output
    assert existing.stat().st_mode & 0o777 == 0o644
    assert (source / "newdir").stat().st_mode & 0o777 == 0o755
    assert (source / "newdir" / "new.txt").stat().st_mode & 0o777 == 0o644


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission semantics")
def test_executable_change_on_standard_modes_is_representable(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    file = source / "file"
    file.write_text("data")
    file.chmod(0o644)
    target = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "file").chmod(0o755)
        isolated.finalize_patch(target)
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(target), "--workspace", str(source)])
    assert result.exit_code == 0, result.output
    assert file.stat().st_mode & 0o777 == 0o755


def test_finalization_does_not_publish_if_workspace_cleanup_fails(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "new").write_text("data")
        with monkeypatch.context() as change:
            def fail_cleanup():
                raise OSError("cleanup failed")

            change.setattr(isolated._temp, "cleanup", fail_cleanup)
            with pytest.raises(OSError, match="cleanup failed"):
                isolated.finalize_patch(target)
        assert not target.exists()
        assert not list(tmp_path.glob(".operator-stage-*"))


def test_source_git_file_is_excluded(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / ".git").write_text("gitdir: elsewhere")
    with IsolatedWorkspace(source) as isolated:
        assert not (isolated.work / ".git").exists()


def test_temp_directory_inside_source_is_rejected(tmp_path, monkeypatch):
    import tempfile

    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(source))
    with pytest.raises(IsolationError, match="temporary directory"):
        IsolatedWorkspace(source)
    assert list(source.iterdir()) == []


def test_root_host_assigns_candidate_to_nonroot_container_user(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "file").write_text("data")
    changed = []
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(os, "chown", lambda path, uid, gid, **kw: changed.append((path, uid, gid)),
                        raising=False)
    with IsolatedWorkspace(source) as isolated:
        assert (isolated.work, 65534, 65534) in changed
        assert (isolated.work / "file", 65534, 65534) in changed
        assert all(not path.is_relative_to(source) for path, _, _ in changed)


def test_rejects_links_in_source_and_output(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "file").write_text("data")
    with IsolatedWorkspace(source) as isolated:
        try:
            (isolated.work / "link").symlink_to(isolated.work / "file")
        except OSError:
            pytest.skip("symlink creation not supported")
        with pytest.raises(IsolationError, match="links"):
            isolated.export_patch(tmp_path / "out.patch")


def _write(root, files):
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def test_tool_caches_and_virtualenvs_stay_out_of_the_copy_the_checks_and_the_patch(tmp_path):
    source = tmp_path / "source"
    _write(source, {
        "app.py": b"x = 1\n",
        "pkg/__pycache__/old.pyc": b"\x00old",
        ".venv/pyvenv.cfg": b"home = /usr/bin\n",
        ".venv/lib/site.py": b"",
        "docs/venv/index.md": b"not a virtual environment\n",
        "node_modules/ms/index.js": b"",
        "packages/a/node_modules/ms/index.js": b"",
    })
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        assert sorted(p.name for p in isolated.work.iterdir()) == ["app.py", "docs"]
        assert (isolated.work / "docs" / "venv" / "index.md").is_file()
        _write(isolated.work, {
            "app.py": b"x = 2\n",
            "__pycache__/app.cpython-311.pyc": b"\x00poisoned",
            ".pytest_cache/v/cache/nodeids": b"[]",
            "node_modules/ms/index.js": b"planted",
        })
        checked = isolated.snapshot_for_checks()
        assert sorted(p.name for p in checked.iterdir()) == ["app.py", "docs"]
        isolated.finalize_patch(patch)
    changed = [line for line in patch.read_bytes().splitlines() if line.startswith(b"diff --git")]
    assert changed == [b"diff --git a/app.py b/app.py"]


def test_each_check_gets_its_own_copy_and_cannot_change_the_patch(tmp_path):
    source = tmp_path / "source"
    _write(source, {"app.py": b"x = 1\n"})
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "app.py").write_bytes(b"x = 2\n")
        isolated.snapshot_for_checks()
        first = isolated.copy_for_check()
        _write(first, {"app.py": b"tampered\n", "build/out.bin": b"\x00"})
        second = isolated.copy_for_check()
        assert (second / "app.py").read_bytes() == b"x = 2\n" and not (second / "build").exists()
        isolated.finalize_patch(patch)
    text = patch.read_bytes()
    assert b"+x = 2" in text and b"tampered" not in text and b"build" not in text


def test_running_the_project_before_applying_does_not_block_the_patch(tmp_path):
    source = tmp_path / "source"
    _write(source, {"app.py": b"x = 1\n"})
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "app.py").write_bytes(b"x = 2\n")
        isolated.finalize_patch(patch)
    _write(source, {"__pycache__/app.pyc": b"\x00", ".pytest_cache/README.md": b"cache"})
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code == 0, result.output
    assert (source / "app.py").read_bytes() == b"x = 2\n"


PRIVATE = {".env": b"KEY=mysecret\n", "deploy/server.pem": b"mysecret\n", "notes/plan.txt": b"mysecret\n",
           ".operatorignore": b"notes/\n"}


@pytest.mark.parametrize("repository", [True, False])
def test_untracked_credential_files_are_not_copied(tmp_path, repository):
    source = tmp_path / "source"
    _write(source, {"app.py": b"x = 1\n", ".env.example": b"KEY=\n", **PRIVATE})
    if repository:
        for args in (["init", "-q"], ["add", "app.py", ".env.example"]):
            subprocess.run(["git", *args], cwd=source, check=True)
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        for folder in (isolated.baseline, isolated.work, isolated.snapshot_for_checks()):
            text = b"".join(path.read_bytes() for path in folder.rglob("*") if path.is_file())
            assert b"mysecret" not in text
            assert (folder / ".operatorignore").is_file()
            assert (folder / ".env.example").exists() is repository
        assert isolated.left_out == sorted({".env", "deploy/server.pem", "notes/plan.txt"}
                                           | (set() if repository else {".env.example"}))
        (isolated.work / "app.py").write_bytes(b"x = 2\n")
        isolated.snapshot_for_checks()
        isolated.finalize_patch(patch)
    assert b".env" not in patch.read_bytes() and b"mysecret" not in patch.read_bytes()
    # They are not part of the baseline, so changing one does not block the patch.
    (source / ".env").write_bytes(b"KEY=other\n")
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code == 0, result.output
    assert (source / "app.py").read_bytes() == b"x = 2\n"
    assert (source / ".env").read_bytes() == b"KEY=other\n"


def test_allow_sensitive_copies_credential_files_and_the_patch_still_applies(tmp_path):
    source = tmp_path / "source"
    _write(source, {"app.py": b"x = 1\n", **PRIVATE})
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source, allow_sensitive=True) as isolated:
        assert (isolated.work / ".env").read_bytes() == PRIVATE[".env"] and isolated.left_out == []
        (isolated.work / "app.py").write_bytes(b"x = 2\n")
        isolated.finalize_patch(patch)
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code == 0, result.output


def test_a_patch_cannot_replace_a_credential_file_that_was_left_out(tmp_path):
    source = tmp_path / "source"
    _write(source, {"app.py": b"x = 1\n", **PRIVATE})
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        _write(isolated.work, {".env": b"KEY=planted\n", "app.py": b"x = 2\n"})
        isolated.finalize_patch(patch)
    result = CliRunner().invoke(app, ["apply-isolated-patch", str(patch), "--workspace", str(source)])
    assert result.exit_code != 0
    assert (source / ".env").read_bytes() == PRIVATE[".env"]
    assert (source / "app.py").read_bytes() == b"x = 1\n"


def test_deleting_a_package_that_was_imported_is_representable(tmp_path):
    source = tmp_path / "source"
    _write(source, {"app.py": b"x = 1\n", "old/mod.py": b"y = 1\n"})
    patch = tmp_path / "result.patch"
    with IsolatedWorkspace(source) as isolated:
        (isolated.work / "old" / "mod.py").unlink()
        _write(isolated.work, {"old/__pycache__/mod.pyc": b"\x00"})
        isolated.snapshot_for_checks()
        isolated.finalize_patch(patch)
    assert b"deleted file" in patch.read_bytes()


@pytest.mark.skipif(os.name != "posix", reason="POSIX symbolic links")
def test_installed_dependencies_with_links_do_not_block_a_run(tmp_path):
    source = tmp_path / "source"
    _write(source, {"app.py": b"x = 1\n", ".venv/pyvenv.cfg": b"", ".venv/lib/a": b"",
                    "node_modules/jest/bin.js": b""})
    (source / ".venv" / "lib64").symlink_to("lib")
    (source / "node_modules" / ".bin").mkdir()
    (source / "node_modules" / ".bin" / "jest").symlink_to("../jest/bin.js")
    with IsolatedWorkspace(source) as isolated:
        assert [path.name for path in isolated.work.iterdir()] == ["app.py"]


def test_refusals_name_the_entry_without_the_host_path(tmp_path):
    source = tmp_path / "source"
    _write(source, {"app.py": b"x = 1\n"})
    with IsolatedWorkspace(source) as isolated:
        _write(isolated.work, {"sub/.git/config": b""})
        with pytest.raises(IsolationError) as refused:
            isolated.snapshot_for_checks()
        assert "sub/.git" in str(refused.value).replace("\\", "/")
        assert str(isolated.root) not in str(refused.value)
