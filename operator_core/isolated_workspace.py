"""Disposable project copies and patch export for isolated runs."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO

from operator_core.sensitive import SensitivePathChecker
from operator_core.workspace_guard import dangerous_workspace_reason

_MAX_FILES = 100_000
_MAX_BYTES = 1024 * 1024 * 1024
_RAW_GIT_ATTRIBUTES = "* -text !filter !working-tree-encoding -ident\n"
# Tool caches are rebuilt on demand, and installed dependencies only work where they were
# installed. In a patch they are unreviewable noise, and a planted .pyc or dependency could
# replace what a reviewer reads. They are never copied, checked, exported or fingerprinted.
_GENERATED_DIRS = frozenset({
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules",
})
_VENV_DIRS = frozenset({".venv", "venv"})
_MAX_GENERATED_DEPTH = 64
# Write access for others depends on the umask of whoever made the file, and Git ignores it.
_SHARED_WRITE = 0o022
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


def _is_generated(entry: os.DirEntry[str], depth: int = 0) -> bool:
    """Whether an entry is a tool cache, installed dependencies, or a folder of only those."""
    if entry.name in _GENERATED_DIRS:
        return True
    if entry.name in _VENV_DIRS and os.path.isfile(os.path.join(entry.path, "pyvenv.cfg")):
        return True
    if (depth > _MAX_GENERATED_DEPTH or not entry.is_dir(follow_symlinks=False)
            or _is_link(entry.stat(follow_symlinks=False))):
        return False
    # Python leaves __pycache__ behind when a package is deleted; Git cannot
    # represent the otherwise empty folder.
    found = False
    with os.scandir(entry.path) as children:
        for child in children:
            if not _is_generated(child, depth + 1):
                return False
            found = True
    return found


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


class _PrivateFiles:
    """Credential files of a source project that Git does not track, such as ``.env``.

    A command in the copy could print them and the model would see them, so they stay out.
    Tracked ones (``.env.example``, a test certificate) are already shared with the repository.
    """

    def __init__(self, root: Path):
        self.root = root
        self.found: list[str] = []
        self._checker = SensitivePathChecker(root)
        self._tracked: frozenset[str] | None = None

    def excludes(self, path: Path) -> bool:
        relative = path.relative_to(self.root).as_posix()
        # The deny rules themselves are needed in the copy, and hold no secrets.
        if relative == ".operatorignore" or not self._checker.is_sensitive(relative):
            return False
        if self._tracked is None:
            self._tracked = self._tracked_files()
        if relative in self._tracked:
            return False
        self.found.append(relative)
        return True

    def _tracked_files(self) -> frozenset[str]:
        with tempfile.TemporaryDirectory(prefix="operator-git-") as home:
            # Without a repository, or when Git fails, nothing counts as tracked.
            result = subprocess.run(
                [str(_git_executable(self.root)), "-c", "core.fsmonitor=false", "-c", "safe.directory=*",
                 "ls-files", "-z"],
                cwd=self.root, env=_git_environment(Path(home)), capture_output=True, timeout=120,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        return frozenset(os.fsdecode(name) for name in result.stdout.split(b"\0")) if not result.returncode else frozenset()


def _matches_baseline(workspace: Path, expected: str) -> bool:
    """Whether the project is what the run copied, without or (--allow-sensitive) with private files."""
    return any(_workspace_fingerprint(workspace, source=True, private=private) == expected
               for private in (_PrivateFiles(workspace), None))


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
                if not _matches_baseline(workspace, match.group(2).decode("ascii")):
                    raise IsolationError("workspace differs from the isolated run baseline")
                has_changes = bool(stream.read(1))
            else:
                has_changes = False

        def git(*args: str) -> bytes:
            # Git rewrites changed files. Keep them private until their own modes are back.
            options = {"umask": 0o077} if os.name == "posix" else {}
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
        modes: dict[Path, int | None] = {}
        if not has_changes:
            apply_args.append("--allow-empty")
        else:
            changes = git(*flags, "apply", "--numstat", "-z", "--", str(staged_patch))
            modes = _validate_apply_targets(workspace, changes)
        try:
            git(*flags, *apply_args, "--", str(staged_patch))
        finally:
            _restore_modes(modes)


def _with_execute(mode: int, executable: bool) -> int:
    """``mode`` after the one permission change Git records."""
    if executable == bool(mode & 0o100):
        return mode
    return mode | (mode & 0o444) >> 2 if executable else mode & ~0o111


def _restore_modes(modes: dict[Path, int | None]) -> None:
    """Give applied files their earlier permissions, and new entries the usual ones."""
    if os.name != "posix":
        return
    for path, before in modes.items():
        try:
            info = path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        mode = stat.S_IMODE(info.st_mode)
        if stat.S_ISDIR(info.st_mode):
            wanted = 0o755
        elif stat.S_ISREG(info.st_mode):
            wanted = _with_execute(0o644 if before is None else before, bool(mode & 0o100))
        else:
            continue
        if mode != wanted:
            path.chmod(wanted)


def _validate_apply_targets(workspace: Path, changes: bytes) -> dict[Path, int | None]:
    """Reject target links. Return the modes of the files to change; None marks a new entry."""
    modes: dict[Path, int | None] = {}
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
                modes.setdefault(path, None)
                continue
            if _is_link(info):
                raise IsolationError("patch targets a link")
            if stat.S_ISREG(info.st_mode):
                if info.st_nlink > 1:
                    raise IsolationError("patch targets a hard-linked file")
                modes[path] = stat.S_IMODE(info.st_mode)
    return modes


def _fail_walk(error: OSError) -> None:
    raise error


def _workspace_fingerprint(root: Path, *, source: bool, private: _PrivateFiles | None = None) -> str:
    """Fingerprint the complete representable baseline, excluding root Git metadata."""
    digest = hashlib.sha256()

    def field(value: bytes) -> None:
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)

    for base, files in _validated_tree(root, source=source, private=private):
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


def _validated_tree(
    root: Path, *, source: bool, private: _PrivateFiles | None = None
) -> Iterator[tuple[Path, list[tuple[Path, os.stat_result]]]]:
    """Walk the project's own entries once, parents first, validating each one.

    Yields each folder with its files. Root Git metadata and run logs of a source
    project, tool caches and installed dependencies are not part of the project.
    Neither are the files ``private`` excludes.
    """
    count = size = 0
    pending = [root]
    while pending:
        base = pending.pop()
        dirs: list[Path] = []
        validated_files: list[tuple[Path, os.stat_result]] = []
        with os.scandir(base) as entries:
            for entry in entries:
                if source and base == root and _excluded_root_entry(root, entry.name):
                    continue
                if _is_generated(entry):
                    continue
                path = base / entry.name
                if private is not None and not entry.is_dir(follow_symlinks=False) and private.excludes(path):
                    continue
                count += 1
                # Windows DirEntry metadata can report st_nlink as zero; lstat
                # obtains the actual link count needed to reject hard links.
                st = path.lstat() if os.name == "nt" else entry.stat(follow_symlinks=False)
                problem = None
                if _is_link(st):
                    problem = "links are not supported in isolated workspaces"
                elif entry.name.casefold() == ".git":
                    problem = "nested Git metadata is not supported"
                elif stat.S_ISDIR(st.st_mode):
                    dirs.append(path)
                elif not stat.S_ISREG(st.st_mode):
                    problem = "unsupported workspace entry"
                elif st.st_nlink > 1:
                    problem = "hard-linked files are not supported"
                else:
                    size += st.st_size
                    validated_files.append((path, st))
                if count > _MAX_FILES or size > _MAX_BYTES:
                    raise IsolationError("workspace exceeds the isolated copy limits")
                if problem is not None:
                    # The model sees this text: no host path, and always valid Unicode.
                    shown = str(path.relative_to(root)).encode("utf-8", "backslashreplace").decode("utf-8")
                    raise IsolationError(f"{problem}: {shown}")
        dirs.sort(key=lambda path: path.name, reverse=True)
        validated_files.sort(key=lambda item: item[0].name)
        yield base, validated_files
        pending.extend(dirs)


def _copy_project(root: Path, target: Path, *, source: bool, private: _PrivateFiles | None = None) -> None:
    """Copy a project's own entries to a new folder and validate the result."""
    folders: list[tuple[Path, Path]] = []
    for base, files in _validated_tree(root, source=source, private=private):
        destination = target / base.relative_to(root)
        destination.mkdir()
        folders.append((base, destination))
        for path, _ in files:
            shutil.copy2(path, destination / path.name, follow_symlinks=False)
    # Last, because a read-only folder cannot be filled.
    for base, destination in reversed(folders):
        shutil.copystat(base, destination, follow_symlinks=False)
    _validate_tree(target, source=False)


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
    """Reject permission changes that applying the patch would not reproduce."""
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
                         else mode & ~_SHARED_WRITE == 0o755)
            elif original_stat and stat.S_ISREG(original_stat.st_mode):
                old_mode = stat.S_IMODE(original_stat.st_mode)
                if old_mode & 0o7000:  # set-user-ID and similar do not survive a rewrite
                    valid = mode == old_mode and _same_file_bytes(original, candidate)
                else:
                    kept = _with_execute(old_mode, bool(mode & 0o100))
                    valid = mode & ~_SHARED_WRITE == kept & ~_SHARED_WRITE
            else:
                valid = mode & ~_SHARED_WRITE in (0o644, 0o755)
            if not valid:
                raise UnrepresentablePermissionsError(
                    "Git patches cannot represent these permission changes. "
                    "Use standard permissions or apply the changes separately."
                )


class IsolatedWorkspace:
    """Keep a baseline and candidate outside the original project."""

    def __init__(self, source: Path, *, allow_sensitive: bool = False):
        self.source = source.resolve(strict=True)
        self._private = None if allow_sensitive else _PrivateFiles(self.source)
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
        self._check_copies = 0
        self.summary = ""  # changed files and line counts of the exported patch

    def __enter__(self) -> IsolatedWorkspace:
        try:
            _copy_project(self.source, self.baseline, source=True, private=self._private)
            _copy_project(self.baseline, self.work, source=False)
            # Docker drops root; the copied files must remain accessible to it.
            _assign_nonroot_owner(self.work)
            return self
        except BaseException:
            self._temp.cleanup()
            raise

    def __exit__(self, *args: object) -> None:
        self._temp.cleanup()

    @property
    def left_out(self) -> list[str]:
        """Private files of the project that are not in the copy."""
        return sorted(self._private.found) if self._private else []

    def snapshot_for_checks(self) -> Path:
        """Copy the candidate once per check round. No check touches this copy; it becomes the patch."""
        self._has_checked_snapshot = False
        if self.checked.exists():
            shutil.rmtree(self.checked)
        _copy_project(self.work, self.checked, source=False)
        _assign_nonroot_owner(self.checked)
        self._has_checked_snapshot = True
        return self.checked

    def copy_for_check(self) -> Path:
        """A fresh copy of the snapshot for one check, which may write to it freely."""
        copy = self._next_check_folder()
        _copy_project(self.checked, copy, source=False)
        _assign_nonroot_owner(copy)
        return copy

    def copy_without_fix(self, is_test: Callable[[str], bool]) -> Path:
        """A fresh copy of the original project with only the snapshot's test files put in."""
        copy = self._next_check_folder()
        _copy_project(self.baseline, copy, source=False)
        for _, files in _validated_tree(self.checked, source=False):
            for path, _ in files:
                relative = path.relative_to(self.checked)
                if is_test(relative.as_posix()):
                    (copy / relative).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, copy / relative, follow_symlinks=False)
        _assign_nonroot_owner(copy)
        return copy

    def _next_check_folder(self) -> Path:
        shutil.rmtree(self.root / f"check-{self._check_copies}", ignore_errors=True)
        self._check_copies += 1
        return self.root / f"check-{self._check_copies}"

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
            self.export_patch(stage)
            self._temp.cleanup()
            os.link(stage, target)
        finally:
            stage.unlink(missing_ok=True)

    def export_patch(self, target: Path) -> None:
        """Export the last checked snapshot as a Git binary patch, without overwriting."""
        candidate = self.checked if self._has_checked_snapshot else self.snapshot_for_checks()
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
                changes = (baseline_tree, candidate_tree, "--")
                git("diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-renames",
                    *changes, work=candidate, output=stream)
            self.summary = git("diff", "--stat=100", "--no-ext-diff", "--no-textconv", "--no-renames",
                               *changes, work=candidate).decode("utf-8", errors="replace").strip()
            # Linking publishes a complete file atomically and fails if target exists.
            os.link(temporary, target)
        finally:
            if temporary is not None:
                os.unlink(temporary)
