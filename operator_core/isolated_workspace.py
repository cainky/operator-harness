"""Disposable project copies and patch export for isolated runs."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from operator_core.workspace_guard import dangerous_workspace_reason

_MAX_FILES = 100_000
_MAX_BYTES = 1024 * 1024 * 1024
_RAW_GIT_ATTRIBUTES = "* -text !filter !working-tree-encoding -ident\n"
_BASELINE_HEADER = re.compile(rb"# operator-harness-baseline-v1 (nt|posix) ([0-9a-f]{64})\n\Z")


class IsolationError(ValueError):
    """A workspace cannot safely be copied or exported."""


class UnrepresentableDirectoryError(IsolationError):
    """A Git patch cannot reproduce the candidate's empty directories."""


class UnrepresentablePermissionsError(IsolationError):
    """A Git patch cannot reproduce the candidate's POSIX permissions."""


def _is_link(info: os.stat_result) -> bool:
    return bool(stat.S_ISLNK(info.st_mode) or
                getattr(info, "st_file_attributes", 0) &
                getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _excluded_root_entry(root: Path, name: str) -> bool:
    canonical = name.casefold()
    if canonical not in (".git", ".runs"):
        return False
    if name == canonical:
        return True
    try:
        return os.path.samefile(root / name, root / canonical)
    except OSError:
        return False


def _git_environment(home: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_TERMINAL_PROMPT="0", HOME=str(home))
    return env


def _git_executable(*excluded_roots: Path) -> Path:
    executable = shutil.which("git")
    if not executable:
        raise IsolationError("Git is required for isolated patches")
    path = Path(executable).resolve()
    if any(path.is_relative_to(root) for root in excluded_roots):
        raise IsolationError("Git executable must be outside the workspaces")
    return path


def apply_isolated_patch(workspace: Path, patch: Path) -> None:
    """Apply an exported patch without project Git configuration changing its bytes."""
    workspace = Path(workspace).resolve(strict=True)
    patch = Path(patch).resolve(strict=True)
    if not workspace.is_dir() or dangerous_workspace_reason(workspace):
        raise IsolationError("workspace must be a safe existing project directory")
    if not patch.is_file():
        raise IsolationError("patch must be an existing file")

    with tempfile.TemporaryDirectory(prefix="operator-apply-") as directory:
        root = Path(directory).resolve()
        if root.is_relative_to(workspace):
            raise IsolationError("temporary directory must be outside the workspace")
        executable = _git_executable(workspace, root)
        env = _git_environment(root)
        gitdir = root / "apply.git"
        staged_patch = root / "reviewed.patch"
        shutil.copyfile(patch, staged_patch)
        with staged_patch.open("rb") as stream:
            header = stream.readline(128)
            if header:
                match = _BASELINE_HEADER.fullmatch(header)
                if match is None:
                    raise IsolationError("patch lacks a valid isolated baseline fingerprint")
                if match.group(1).decode("ascii") != os.name:
                    raise IsolationError("patch baseline was created on a different operating system")
                if match.group(2).decode("ascii") != _workspace_fingerprint(workspace, source=True):
                    raise IsolationError("workspace differs from the isolated run baseline")
                has_changes = bool(stream.read(1))
            else:
                has_changes = False

        def git(*args: str) -> bytes:
            # The exporter admits new files/directories only in Git's standard
            # modes. Reproduce those modes even if the caller's umask is stricter.
            options = {"umask": 0o022} if os.name == "posix" else {}
            result = subprocess.run([str(executable), *args], cwd=workspace, env=env,
                                    capture_output=True, timeout=120,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                    **options)
            if result.returncode:
                detail = result.stderr.decode(errors="replace")[-1000:].strip()
                raise IsolationError("could not apply patch: " + detail)
            return result.stdout

        git("init", "--bare", "--quiet", str(gitdir))
        (gitdir / "info" / "attributes").write_text(_RAW_GIT_ATTRIBUTES, encoding="utf-8")
        flags = ["-c", "core.autocrlf=false", "-c", "core.attributesFile=" + os.devnull,
                 "--git-dir", str(gitdir), "--work-tree", str(workspace)]
        apply_args = ["apply", "--binary"]
        if not has_changes:
            apply_args.append("--allow-empty")
        else:
            changes = git(*flags, "apply", "--numstat", "-z", "--", str(staged_patch))
            _validate_apply_targets(workspace, changes)
        git(*flags, *apply_args, "--", str(staged_patch))


def _validate_apply_targets(workspace: Path, changes: bytes) -> None:
    """Reject target links and modes Git cannot faithfully reproduce."""
    for entry in changes.split(b"\0"):
        if not entry:
            continue
        fields = entry.split(b"\t", 2)
        if len(fields) != 3 or not fields[2]:
            raise IsolationError("patch contains unsupported file changes")
        relative = Path(os.fsdecode(fields[2]))
        if (not relative.parts or relative.is_absolute() or
                any(part in (".", "..") or part.casefold() == ".git" for part in relative.parts)):
            raise IsolationError("patch contains an unsafe path")
        path = workspace
        for part in relative.parts:
            path /= part
            try:
                info = path.lstat()
            except (FileNotFoundError, NotADirectoryError):
                break
            if _is_link(info):
                raise IsolationError("patch targets a link")
        else:
            if stat.S_ISREG(info.st_mode):
                if info.st_nlink > 1:
                    raise IsolationError("patch targets a hard-linked file")
                if os.name == "posix" and stat.S_IMODE(info.st_mode) not in (0o644, 0o755):
                    raise IsolationError("patch targets a file with nonstandard permissions")


def _fail_walk(error: OSError) -> None:
    raise error


def _workspace_fingerprint(root: Path, *, source: bool) -> str:
    """Fingerprint the complete representable baseline, excluding root Git metadata."""
    digest = hashlib.sha256()

    def field(value: bytes) -> None:
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)

    for base, files in _validated_tree(root, source=source):
        for path, info in [(base, base.lstat()), *files]:
            field(path.relative_to(root).as_posix().encode("utf-8", "surrogateescape"))
            field(b"directory" if stat.S_ISDIR(info.st_mode) else b"file")
            if os.name == "posix":
                field(str(stat.S_IMODE(info.st_mode)).encode("ascii"))
            if stat.S_ISREG(info.st_mode):
                field(str(info.st_size).encode("ascii"))
                with path.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        digest.update(chunk)
    return digest.hexdigest()


def _validated_tree(root: Path, *, source: bool) -> Iterator[tuple[Path, list[tuple[Path, os.stat_result]]]]:
    """Walk a bounded tree once, validating each entry and returning its files."""
    count = size = 0
    pending = [root]
    while pending:
        base = pending.pop()
        dirs: list[Path] = []
        validated_files: list[tuple[Path, os.stat_result]] = []
        with os.scandir(base) as entries:
            for entry in entries:
                name = entry.name
                if source and base == root and _excluded_root_entry(root, name):
                    continue
                count += 1
                if count > _MAX_FILES:
                    raise IsolationError("workspace exceeds the isolated copy limits")
                path = base / name
                # Windows DirEntry metadata can report st_nlink as zero; lstat
                # obtains the actual link count needed to reject hard links.
                st = path.lstat() if os.name == "nt" else entry.stat(follow_symlinks=False)
                if _is_link(st):
                    raise IsolationError(f"links are not supported in isolated workspaces: {path}")
                if name.casefold() == ".git":
                    raise IsolationError(f"nested Git metadata is not supported: {path}")
                if stat.S_ISDIR(st.st_mode):
                    dirs.append(path)
                elif stat.S_ISREG(st.st_mode):
                    if st.st_nlink > 1:
                        raise IsolationError(f"hard-linked files are not supported: {path}")
                    size += st.st_size
                    if size > _MAX_BYTES:
                        raise IsolationError("workspace exceeds the isolated copy limits")
                    validated_files.append((path, st))
                else:
                    raise IsolationError(f"unsupported workspace entry: {path}")
        dirs.sort(key=lambda path: path.name, reverse=True)
        validated_files.sort(key=lambda item: item[0].name)
        yield base, validated_files
        pending.extend(dirs)


def _validate_tree(root: Path, *, source: bool) -> None:
    for _ in _validated_tree(root, source=source):
        pass


def _empty_directories(root: Path) -> set[Path]:
    """Find empty leaf directories, which Git patches cannot represent."""
    return {
        Path(current).relative_to(root)
        for current, dirs, files in os.walk(root, followlinks=False, onerror=_fail_walk)
        if Path(current) != root and not dirs and not files
    }


def _assign_nonroot_owner(root: Path) -> None:
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return
    for current, dirs, files in os.walk(root, followlinks=False, onerror=_fail_walk):
        for name in dirs + files:
            os.chown(Path(current) / name, 65534, 65534, follow_symlinks=False)
    os.chown(root, 65534, 65534, follow_symlinks=False)


def _same_file_bytes(left: Path, right: Path) -> bool:
    with left.open("rb") as first, right.open("rb") as second:
        while chunk := first.read(1024 * 1024):
            if chunk != second.read(len(chunk)):
                return False
        return not second.read(1)


def _validate_patch_permissions(baseline: Path, work: Path) -> None:
    """Reject POSIX modes that Git's regular-file mode cannot reproduce."""
    if os.name != "posix":
        return
    if stat.S_IMODE(baseline.stat().st_mode) != stat.S_IMODE(work.stat().st_mode):
        raise UnrepresentablePermissionsError(
            "Git patches cannot represent these permission changes. "
            "Use standard permissions or apply the changes separately."
        )
    for current, dirs, files in os.walk(work, followlinks=False, onerror=_fail_walk):
        for name in dirs + files:
            candidate = Path(current) / name
            original = baseline / candidate.relative_to(work)
            candidate_stat = candidate.lstat()
            mode = stat.S_IMODE(candidate_stat.st_mode)
            try:
                original_stat = original.lstat()
            except (FileNotFoundError, NotADirectoryError):
                original_stat = None
            if stat.S_ISDIR(candidate_stat.st_mode):
                valid = (mode == stat.S_IMODE(original_stat.st_mode)
                         if original_stat and stat.S_ISDIR(original_stat.st_mode)
                         else mode == 0o755)
            elif original_stat and stat.S_ISREG(original_stat.st_mode):
                old_mode = stat.S_IMODE(original_stat.st_mode)
                valid = mode == old_mode or {old_mode, mode} == {0o644, 0o755}
                if valid and mode not in (0o644, 0o755):
                    # Git stores only the executable bit. Applying a content
                    # patch recreates a regular file with standard permissions.
                    valid = _same_file_bytes(original, candidate)
            else:
                valid = mode in (0o644, 0o755)
            if not valid:
                raise UnrepresentablePermissionsError(
                    "Git patches cannot represent these permission changes. "
                    "Use standard permissions or apply the changes separately."
                )


class IsolatedWorkspace:
    """Keep a baseline and candidate outside the original project."""

    def __init__(self, source: Path):
        self.source = source.resolve(strict=True)
        if not self.source.is_dir():
            raise IsolationError("isolated workspace must be an existing directory")
        self._temp = tempfile.TemporaryDirectory(prefix="operator-isolated-")
        self.root = Path(self._temp.name)
        if self.root.resolve().is_relative_to(self.source):
            self._temp.cleanup()
            raise IsolationError("temporary directory must be outside the source workspace")
        self.baseline = self.root / "baseline"
        self.work = self.root / "work"
        self.checked = self.root / "checked"
        self._has_checked_snapshot = False

    def __enter__(self) -> IsolatedWorkspace:
        try:
            _validate_tree(self.source, source=True)
            shutil.copytree(self.source, self.baseline, symlinks=True,
                            ignore=lambda d, names: {n for n in names if Path(d) == self.source
                                                      and _excluded_root_entry(self.source, n)})
            _validate_tree(self.baseline, source=False)
            shutil.copytree(self.baseline, self.work, symlinks=True)
            # Docker drops root; the copied files must remain accessible to it.
            _assign_nonroot_owner(self.work)
            return self
        except BaseException:
            self._temp.cleanup()
            raise

    def __exit__(self, *args: object) -> None:
        self._temp.cleanup()

    def snapshot_for_checks(self) -> Path:
        """Copy the candidate once per check round and retain it for publication."""
        self._has_checked_snapshot = False
        if self.checked.exists():
            shutil.rmtree(self.checked)
        _validate_tree(self.work, source=False)
        shutil.copytree(self.work, self.checked, symlinks=True)
        _validate_tree(self.checked, source=False)
        _assign_nonroot_owner(self.checked)
        self._has_checked_snapshot = True
        return self.checked

    def _patch_target(self, target: Path) -> Path:
        target = target.absolute()
        resolved = target.resolve()
        if resolved.is_relative_to(self.source) or resolved.is_relative_to(self.root):
            raise IsolationError("patch output must be outside both the source and isolated workspace")
        if not target.parent.is_dir():
            raise IsolationError("patch output directory does not exist")
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"patch output already exists: {target}")
        return target

    def finalize_patch(self, target: Path) -> None:
        """Remove the private workspace before publishing a completed patch."""
        target = self._patch_target(target)
        fd, name = tempfile.mkstemp(prefix=".operator-stage-", dir=target.parent)
        os.close(fd)
        stage = Path(name)
        stage.unlink()
        try:
            candidate = self.checked if self._has_checked_snapshot else self.work
            self.export_patch(stage, candidate=candidate)
            self._temp.cleanup()
            os.link(stage, target)
        finally:
            stage.unlink(missing_ok=True)

    def export_patch(self, target: Path, *, candidate: Path | None = None) -> None:
        """Export a Git binary patch, including additions and deletions, without overwriting."""
        candidate = self.work if candidate is None else candidate
        _validate_tree(candidate, source=False)
        baseline_empty = _empty_directories(self.baseline)
        candidate_empty = _empty_directories(candidate)
        if candidate_empty - baseline_empty or any(
            not (candidate / path).is_dir() for path in baseline_empty
        ):
            raise UnrepresentableDirectoryError(
                "Git patches cannot represent empty-directory changes. "
                "Leave empty directories unchanged, then make those changes separately."
            )
        _validate_patch_permissions(self.baseline, candidate)
        target = self._patch_target(target)

        env = _git_environment(self.root)
        executable_path = _git_executable(self.source, self.root)
        gitdir = self.root / "patch.git"
        flags = ["-c", "core.hooksPath=" + str(self.root / "no-hooks"),
                 "-c", "core.fsmonitor=false", "-c", "core.autocrlf=false",
                 "-c", "core.attributesFile=" + os.devnull]

        def git(*args: str, work: Path | None = None, output: BinaryIO | None = None) -> bytes:
            command = [str(executable_path), *flags]
            if work is not None:
                command += ["--git-dir", str(gitdir), "--work-tree", str(work)]
            result = subprocess.run(command + list(args), cwd=work or self.root, env=env,
                                    stdout=output or subprocess.PIPE, stderr=subprocess.PIPE, timeout=120,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode:
                raise IsolationError("could not create patch: " + result.stderr.decode(errors="replace")[-1000:])
            return result.stdout or b""

        git("init", "--bare", "--quiet", str(gitdir))
        # Project attributes must not transform bytes or select filters while
        # constructing a patch to apply to the original working tree.
        (gitdir / "info" / "attributes").write_text(
            _RAW_GIT_ATTRIBUTES, encoding="utf-8"
        )
        git("add", "--all", "--force", "--", ".", work=self.baseline)
        baseline_tree = git("write-tree", work=self.baseline).decode("ascii").strip()
        # A separate index avoids Git's stat-cache shortcut when a copied file
        # has the same size and timestamp but different contents.
        (gitdir / "index").unlink()
        git("add", "--all", "--force", "--", ".", work=candidate)
        candidate_tree = git("write-tree", work=candidate).decode("ascii").strip()
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".operator-patch-",
                                             delete=False) as stream:
                temporary = stream.name
                fingerprint = _workspace_fingerprint(self.baseline, source=False)
                stream.write(f"# operator-harness-baseline-v1 {os.name} {fingerprint}\n".encode("ascii"))
                stream.flush()
                git("diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-renames",
                    baseline_tree, candidate_tree, "--", work=candidate, output=stream)
            # Linking publishes a complete file atomically and fails if target exists.
            os.link(temporary, target)
        finally:
            if temporary is not None:
                os.unlink(temporary)
