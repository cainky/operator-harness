"""Workspace path jail for safe file operations."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path, PurePath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from operator_core.sensitive import SensitivePathChecker


class PathJailError(Exception):
    """Raised when path validation fails."""


class SensitivePathError(PathJailError):
    """The resolved path matches the sensitive-path denylist."""


# Dangerous path prefixes (Windows-focused)
DANGEROUS_PREFIX = re.compile(
    r"^("
    r"\\\\\?\\|"     # \\?\
    r"\\\\\.\\|"     # \\.\
    r"\\\\|"         # UNC \\
    r"//|"           # Forward-slash UNC
    r"\\|"           # Root-relative \
    r"[A-Za-z]:"     # Drive letter
    r")",
    re.IGNORECASE,
)

MAX_PATH_DEPTH = 50


def is_reparse_point(path: Path) -> bool:
    """Check if path is a symlink, junction, or other reparse point."""
    if sys.platform != "win32":
        return path.is_symlink()

    try:
        attrs = os.lstat(path).st_file_attributes  # type: ignore[attr-defined]
        FILE_ATTRIBUTE_REPARSE_POINT = 0x400
        return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)
    except (OSError, AttributeError):
        return path.is_symlink()


_WINDOWS_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul", "conin$", "conout$", "clock$"}
    | {f"{p}{n}" for p in ("com", "lpt") for n in "0123456789\u00b9\u00b2\u00b3"}
)


def is_windows_device_name(part: str) -> bool:
    """True if Windows maps this path component to a device (Windows 10 rules: the
    name before the first dot, ignoring trailing dots/spaces, e.g. "nul.txt", "COM1 ")."""
    stem = part.rstrip(" .").split(".", 1)[0].rstrip(" ").lower()
    return stem in _WINDOWS_DEVICE_NAMES


def validate_path(
    requested: str, workspace_root: Path, sensitive_checker: SensitivePathChecker | None = None
) -> Path:
    """
    Validate that requested path is safely within workspace.

    Returns the validated absolute path.
    Raises PathJailError if path escapes workspace or uses dangerous patterns.
    """
    # Step 0: Reject dangerous inputs
    if not requested:
        raise PathJailError("Empty path not allowed")

    if "\x00" in requested:
        raise PathJailError("NUL byte not allowed in path")

    if ":" in requested:
        raise PathJailError("Colon not allowed (blocks ADS and drive paths)")

    if DANGEROUS_PREFIX.match(requested):
        raise PathJailError("Dangerous path prefix not allowed")

    # Check for embedded "." components before PurePath normalizes them away
    # This catches patterns like "subdir/./file" or "subdir\.\file"
    # Note: We allow "." alone (handled separately below) and ".foo" files
    if re.search(r"[/\\]\.[/\\]|[/\\]\.$", requested):
        raise PathJailError("Embedded dot component (.) not allowed in path")

    # Step 1: Parse as pure relative path
    # Special case: "." means workspace root
    if requested == ".":
        rel = PurePath()  # Empty path = workspace root
    else:
        rel = PurePath(requested)

        if rel.is_absolute():
            raise PathJailError("Absolute paths not allowed")

        # Reject .. and . components (but "." alone was handled above)
        for part in rel.parts:
            if part == "..":
                raise PathJailError("Parent traversal (..) not allowed")
            if part == ".":
                raise PathJailError("Dot component (.) not allowed in path")

    # Windows device names (CON, NUL, COM1, CONOUT$, ...): opening "ws\\CON" reaches
    # the device, not a file, so a write "succeeds" with the data gone (or sent to a
    # serial/printer port) and a read can block on the console.
    if sys.platform == "win32":
        for part in rel.parts:
            if is_windows_device_name(part):
                raise PathJailError(f"Windows device name not allowed in path: {part}")

    # Cap depth
    if len(rel.parts) > MAX_PATH_DEPTH:
        raise PathJailError(f"Path too deep (max {MAX_PATH_DEPTH} components)")

    # Refuse a reparse point anywhere in the configured root chain before
    # resolve() can turn a swapped root/ancestor into the new apparent jail.
    # File operations repeat this protection while opening the root by handles.
    workspace_absolute = Path(os.path.abspath(workspace_root))
    current_root = Path(workspace_absolute.anchor)
    for component in workspace_absolute.parts[1:]:
        current_root /= component
        if is_reparse_point(current_root):
            raise PathJailError(f"Reparse point in workspace root: {current_root}")

    # Step 2: Resolve workspace root
    workspace_resolved = workspace_root.resolve()

    if is_reparse_point(workspace_resolved):
        raise PathJailError("Workspace root is a reparse point")

    # Step 3: Incremental traversal - check reparse points
    cur = workspace_resolved
    for component in rel.parts:
        cur = cur / component
        try:
            linked = cur.exists() and is_reparse_point(cur)
        except OSError as exc:
            raise PathJailError(f"Unusable path: {exc.strerror}") from exc
        if linked:
            # The model sees this text, so it must not name the host's folders.
            raise PathJailError(f"Reparse point in path: {cur.relative_to(workspace_resolved).as_posix()}")

    # Step 4: Resolve final path and check containment
    # Use strict=False to allow paths that don't exist yet (new file creation)
    candidate = workspace_resolved / rel
    final = candidate.resolve(strict=False)

    # Case-insensitive containment check (important on Windows)
    final_norm = os.path.normcase(os.path.normpath(str(final)))
    workspace_norm = os.path.normcase(os.path.normpath(str(workspace_resolved)))

    try:
        common = os.path.commonpath([final_norm, workspace_norm])
    except ValueError:
        # Different drives on Windows
        raise PathJailError("Path escapes workspace (different drive)")

    if common != workspace_norm:
        raise PathJailError("Path escapes workspace")

    # Sensitive-path check on the RESOLVED path, so aliases (8.3 names, trailing
    # dots/spaces, different case) cannot dodge the denylist.
    if sensitive_checker is not None and sensitive_checker.is_sensitive_resolved(final):
        raise SensitivePathError(f"Access denied: {requested} matches sensitive path pattern")

    return final
