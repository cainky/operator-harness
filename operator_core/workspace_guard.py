"""Refuse workspace roots that would hand the agent far more than a project.

The workspace is the path jail's root and, with the Docker runner or the MCP
sandbox, the directory mounted into the container, where commands see every
file regardless of the sensitive-path denylist (which guards the host-side file
tools only). A workspace of your home folder, or any folder above it, therefore
exposes ~/.ssh, cloud credentials and browser profiles to the model.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from operator_core.path_jail import is_reparse_point

_POSIX_SYSTEM = frozenset(
    {"/root", "/home", "/Users", "/etc", "/var", "/tmp", "/usr", "/bin", "/sbin",
     "/lib", "/opt", "/boot", "/dev", "/proc", "/sys", "/private", "/System",
     "/Library", "/Applications", "/Volumes", "/mnt", "/media", "/srv",
     "/private/var", "/private/tmp", "/private/etc"}
)


def _norm(p: Path | str) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def _windows_system_dirs() -> set[str]:
    env = os.environ
    dirs = [
        env.get("SYSTEMROOT", r"C:\Windows"),
        env.get("PROGRAMFILES", r"C:\Program Files"),
        env.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
        env.get("PROGRAMDATA", r"C:\ProgramData"),
    ]
    return {_norm(d) for d in dirs if d}


def dangerous_workspace_reason(path: Path) -> str | None:
    """Why `path` must not be a workspace, or None if it is acceptable."""
    lexical = Path(os.path.abspath(path))
    current = Path(lexical.anchor)
    for component in lexical.parts[1:]:
        current /= component
        if is_reparse_point(current):
            return "it contains a symbolic link or reparse point"

    p = Path(path).resolve()
    if p.parent == p:
        return "it is a filesystem root"

    target = _norm(p)
    try:
        home = Path.home().resolve()
    except (RuntimeError, KeyError, OSError):
        home = None
    if home is not None:
        if target == _norm(home):
            return "it is your home folder"
        if any(target == _norm(a) for a in home.parents):
            return "it contains your home folder"

    if sys.platform == "win32":
        if target in _windows_system_dirs():
            return "it is a system folder"
    elif str(p) in _POSIX_SYSTEM:
        return "it is a system folder"
    return None


def check_workspace(path: Path) -> None:
    """Raise ValueError if `path` is not an acceptable workspace root."""
    reason = dangerous_workspace_reason(path)
    if reason:
        raise ValueError(
            f"Refusing workspace {Path(path).resolve()}: {reason}. "
            "Use a project folder instead."
        )
