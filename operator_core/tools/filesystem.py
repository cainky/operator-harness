"""Filesystem tools with path jail security."""

from __future__ import annotations

import hashlib
import re
import stat as stat_module
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from operator_core.path_jail import PathJailError, SensitivePathError, validate_path
from operator_core.sensitive import SENSITIVE_PATH_DENIED, SensitivePathChecker
from operator_core.tools._anchored_fs import anchored_path
from operator_core.tools._safe_read import FileTooLargeError
from operator_core.tools.base import ToolResult

# Largest file apply_patch will load (it holds the old and new text in memory).
MAX_PATCH_FILE_BYTES = 4 * 1024 * 1024
MAX_LIST_ENTRIES = 500
MAX_LIST_SCAN_ENTRIES = 10_000

# Error codes
INVALID_ARGS = "INVALID_ARGS"
NOT_FOUND = "NOT_FOUND"
FILE_NOT_FOUND = "FILE_NOT_FOUND"
PATH_ESCAPE = "PATH_ESCAPE"
IS_DIRECTORY = "IS_DIRECTORY"
NOT_A_DIRECTORY = "NOT_A_DIRECTORY"
TOO_LARGE = "TOO_LARGE"
WRITE_ERROR = "WRITE_ERROR"
DELETE_ERROR = "DELETE_ERROR"
HASH_MISMATCH = "HASH_MISMATCH"
PATCH_FAILED = "PATCH_FAILED"
UNSUPPORTED_ENCODING = "UNSUPPORTED_ENCODING"
IO_ERROR = "IO_ERROR"


class DirEntry(BaseModel):
    """Directory entry metadata."""

    name: str
    is_dir: bool
    size: int


class ReadResult(ToolResult):
    """Result of read_file operation."""

    is_binary: bool = False
    content: str | None = None
    content_hash: str | None = None
    total_bytes: int = 0
    total_lines: int = 0
    lines_in_excerpt: int = 0
    start_line: int = 0
    end_line: int = 0
    line_endings: str = "none"
    truncated: bool = False


class WriteResult(ToolResult):
    """Result of write_file operation."""

    bytes_written: int = 0
    new_hash: str | None = None


class ListDirResult(ToolResult):
    """Result of list_dir operation."""

    entries: list[DirEntry] = []
    total_count: int = 0
    truncated: bool = False
    count_is_lower_bound: bool = False


class DeleteResult(ToolResult):
    """Result of delete_file operation."""



class ApplyPatchResult(ToolResult):
    """Result of apply_patch operation."""

    old_hash: str | None = None
    new_hash: str | None = None
    lines_added: int = 0
    lines_removed: int = 0


def _compute_hash(data: bytes) -> str:
    """Compute SHA-256 hash, returning first 12 hex characters."""
    return hashlib.sha256(data).hexdigest()[:12]


def _detect_line_endings(data: bytes) -> str:
    """Detect line endings in data.

    Returns:
        "CRLF" - Windows style (\\r\\n)
        "LF" - Unix style (\\n)
        "mixed" - Both present
        "none" - No line endings
    """
    has_crlf = b"\r\n" in data
    # Check for standalone LF (not part of CRLF)
    has_lf = False
    i = 0
    while i < len(data):
        if data[i : i + 1] == b"\n":
            # Check if preceded by CR
            if i == 0 or data[i - 1 : i] != b"\r":
                has_lf = True
                break
        i += 1

    if has_crlf and has_lf:
        return "mixed"
    if has_crlf:
        return "CRLF"
    if has_lf:
        return "LF"
    return "none"


def read_file(
    path: str,
    workspace_root: Path,
    start_line: int = 1,
    max_lines: int = 200,
    max_bytes: int = 256 * 1024,
    sensitive_checker: SensitivePathChecker | None = None,
) -> ReadResult:
    """Read a file with path jail validation.

    Args:
        path: Relative path to read
        workspace_root: Workspace root directory
        start_line: Line to start reading from (1-indexed)
        max_lines: Maximum lines to return
        max_bytes: Maximum bytes to read
        sensitive_checker: If set, deny access to sensitive paths

    Returns:
        ReadResult with file content and metadata
    """
    for name, value, minimum in (("start_line", start_line, 1), ("max_lines", max_lines, 0), ("max_bytes", max_bytes, 0)):
        if type(value) is not int or value < minimum:
            return ReadResult(
                success=False,
                error_code=INVALID_ARGS,
                error_message=f"{name} must be an integer greater than or equal to {minimum}",
            )

    # Sensitive path check (before path jail — cheap string match)
    if sensitive_checker and sensitive_checker.is_sensitive(path):
        return ReadResult(
            success=False,
            error_code=SENSITIVE_PATH_DENIED,
            error_message=f"Access denied: {path} matches sensitive path pattern",
        )

    # Validate path
    try:
        validated_path = validate_path(path, workspace_root, sensitive_checker)
    except PathJailError as e:
        return ReadResult(
            success=False,
            error_code=SENSITIVE_PATH_DENIED if isinstance(e, SensitivePathError) else PATH_ESCAPE,
            error_message=str(e),
        )

    # Check file exists
    if not validated_path.exists():
        return ReadResult(
            success=False,
            error_code=NOT_FOUND,
            error_message=f"File not found: {path}",
        )

    # Check it's not a directory
    if validated_path.is_dir():
        return ReadResult(
            success=False,
            error_code=IS_DIRECTORY,
            error_message=f"Path is a directory: {path}",
        )

    try:
        # Regular files only (a FIFO the model made would block forever), size checked
        # on the open handle, never more than max_bytes + 1 read.
        try:
            with anchored_path(workspace_root, validated_path) as safe_path:
                data = safe_path.read(max_bytes)
        except FileTooLargeError as e:
            return ReadResult(
                success=False,
                error_code=TOO_LARGE,
                error_message=str(e),
                total_bytes=e.size,
            )
        total_bytes = len(data)

        # Compute hash of full file
        content_hash = _compute_hash(data)

        # Detect binary (NUL in first 8KB)
        sample = data[:8192]
        if b"\x00" in sample:
            return ReadResult(
                success=True,
                is_binary=True,
                content_hash=content_hash,
                total_bytes=total_bytes,
            )

        # Detect line endings
        line_endings = _detect_line_endings(data)

        # Decode and split into lines
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            # Try latin-1 as fallback
            text = data.decode("latin-1")

        # Match patch line numbering: only LF and CRLF are line separators.
        lines = _split_lines(text)
        total_lines = len(lines)

        # Apply line range
        start_idx = start_line - 1
        end_idx = min(total_lines, start_idx + max_lines)
        selected_lines = lines[start_idx:end_idx]

        content = "\n".join(selected_lines)
        truncated = end_idx < total_lines

        return ReadResult(
            success=True,
            is_binary=False,
            content=content,
            content_hash=content_hash,
            total_bytes=total_bytes,
            total_lines=total_lines,
            lines_in_excerpt=len(selected_lines),
            start_line=start_idx + 1,
            end_line=end_idx,
            line_endings=line_endings,
            truncated=truncated,
        )

    except FileNotFoundError as e:
        return ReadResult(
            success=False,
            error_code=NOT_FOUND,
            error_message=str(e),
        )
    except OSError as e:
        # Exists but can't be read (permission, FIFO/device, ...): not "not found".
        return ReadResult(
            success=False,
            error_code=IO_ERROR,
            error_message=str(e),
        )


def write_file(
    path: str,
    content: str,
    workspace_root: Path,
    max_bytes: int = 500 * 1024,
    sensitive_checker: SensitivePathChecker | None = None,
) -> WriteResult:
    """Write content to a file atomically.

    Uses atomic write: writes to temp file then Path.replace().

    Args:
        path: Relative path to write
        content: Content to write
        workspace_root: Workspace root directory
        max_bytes: Maximum bytes to write
        sensitive_checker: If set, deny access to sensitive paths

    Returns:
        WriteResult with bytes written and hash
    """
    if type(max_bytes) is not int or max_bytes < 0:
        return WriteResult(
            success=False,
            error_code=INVALID_ARGS,
            error_message="max_bytes must be an integer greater than or equal to 0",
        )

    # Sensitive path check
    if sensitive_checker and sensitive_checker.is_sensitive(path):
        return WriteResult(
            success=False,
            error_code=SENSITIVE_PATH_DENIED,
            error_message=f"Access denied: {path} matches sensitive path pattern",
        )

    # Validate path
    try:
        validated_path = validate_path(path, workspace_root, sensitive_checker)
    except PathJailError as e:
        return WriteResult(
            success=False,
            error_code=SENSITIVE_PATH_DENIED if isinstance(e, SensitivePathError) else PATH_ESCAPE,
            error_message=str(e),
        )

    # Encode content (a lone surrogate, e.g. from a JSON surrogate escape, is not UTF-8)
    try:
        data = content.encode("utf-8")
    except UnicodeEncodeError:
        return WriteResult(
            success=False,
            error_code=UNSUPPORTED_ENCODING,
            error_message="Content is not valid Unicode text (lone surrogate)",
        )

    # Check size
    if len(data) > max_bytes:
        return WriteResult(
            success=False,
            error_code=TOO_LARGE,
            error_message=f"Content too large: {len(data)} bytes (max {max_bytes})",
        )

    try:
        with anchored_path(workspace_root, validated_path, create_parents=True) as safe_path:
            safe_path.write(data)

        new_hash = _compute_hash(data)

        return WriteResult(
            success=True,
            bytes_written=len(data),
            new_hash=new_hash,
        )

    except OSError as e:
        return WriteResult(
            success=False,
            error_code=WRITE_ERROR,
            error_message=str(e),
        )


def list_dir(
    path: str,
    workspace_root: Path,
    max_entries: int = 50,
    sensitive_checker: SensitivePathChecker | None = None,
) -> ListDirResult:
    """List directory contents.

    Args:
        path: Relative path to directory, "." for workspace root
        workspace_root: Workspace root directory
        max_entries: Maximum entries to return
        sensitive_checker: If set, filter out sensitive entries

    Returns:
        ListDirResult with directory entries
    """
    if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 0:
        return ListDirResult(
            success=False,
            error_code="INVALID_ARGUMENT",
            error_message="max_entries must be a non-negative integer",
        )
    max_entries = min(max_entries, MAX_LIST_ENTRIES)

    try:
        validated_path = validate_path(path, workspace_root, sensitive_checker)
    except PathJailError as e:
        return ListDirResult(
            success=False,
            error_code=SENSITIVE_PATH_DENIED if isinstance(e, SensitivePathError) else PATH_ESCAPE,
            error_message=str(e),
        )

    # Check exists
    if not validated_path.exists():
        return ListDirResult(
            success=False,
            error_code=NOT_FOUND,
            error_message=f"Directory not found: {path}",
        )

    # Check is directory
    if not validated_path.is_dir():
        return ListDirResult(
            success=False,
            error_code=NOT_A_DIRECTORY,
            error_message=f"Not a directory: {path}",
        )

    try:
        # Get entries
        all_entries: list[DirEntry] = []
        parent_rel = "" if path == "." else path.replace("\\", "/")
        scanned = 0
        scan_limited = False
        with anchored_path(workspace_root, validated_path) as safe_path:
            for entry in safe_path.entries():
                if scanned >= MAX_LIST_SCAN_ENTRIES:
                    scan_limited = True
                    break
                scanned += 1
                try:
                    entry_stat = entry.stat(follow_symlinks=False) if hasattr(entry, "stat") else entry.lstat()
                    is_dir = stat_module.S_ISDIR(entry_stat.st_mode)
                    if sensitive_checker and (
                        sensitive_checker.is_sensitive(f"{parent_rel}/{entry.name}" if parent_rel else entry.name)
                        or sensitive_checker.is_sensitive_resolved(validated_path / entry.name)
                    ):
                        continue
                    all_entries.append(
                        DirEntry(
                            name=entry.name,
                            is_dir=is_dir,
                            size=entry_stat.st_size if not is_dir else 0,
                        )
                    )
                except OSError:
                    # Skip entries we can't stat
                    continue

        # Sort by name
        all_entries.sort(key=lambda e: e.name.lower())

        total_count = len(all_entries)
        truncated = scan_limited or total_count > max_entries
        entries = all_entries[:max_entries]

        return ListDirResult(
            success=True,
            entries=entries,
            total_count=total_count,
            truncated=truncated,
            count_is_lower_bound=scan_limited,
        )

    except OSError as e:
        return ListDirResult(
            success=False,
            error_code=NOT_FOUND,
            error_message=str(e),
        )


def delete_file(
    path: str,
    workspace_root: Path,
    sensitive_checker: SensitivePathChecker | None = None,
) -> DeleteResult:
    """Delete a file.

    Args:
        path: Relative path to delete
        workspace_root: Workspace root directory
        sensitive_checker: If set, deny access to sensitive paths

    Returns:
        DeleteResult indicating success/failure
    """
    # Sensitive path check
    if sensitive_checker and sensitive_checker.is_sensitive(path):
        return DeleteResult(
            success=False,
            error_code=SENSITIVE_PATH_DENIED,
            error_message=f"Access denied: {path} matches sensitive path pattern",
        )

    # Validate path
    try:
        validated_path = validate_path(path, workspace_root, sensitive_checker)
    except PathJailError as e:
        return DeleteResult(
            success=False,
            error_code=SENSITIVE_PATH_DENIED if isinstance(e, SensitivePathError) else PATH_ESCAPE,
            error_message=str(e),
        )

    # Check exists
    if not validated_path.exists():
        return DeleteResult(
            success=False,
            error_code=NOT_FOUND,
            error_message=f"File not found: {path}",
        )

    # Check it's not a directory
    if validated_path.is_dir():
        return DeleteResult(
            success=False,
            error_code=IS_DIRECTORY,
            error_message=f"Cannot delete directory: {path}",
        )

    try:
        with anchored_path(workspace_root, validated_path) as safe_path:
            safe_path.unlink()
        return DeleteResult(success=True)
    except OSError as e:
        return DeleteResult(
            success=False,
            error_code=DELETE_ERROR,
            error_message=str(e),
        )


def _split_lines(text: str) -> list[str]:
    """Split on LF / CRLF only. str.splitlines() also splits on form feed, vertical tab,
    U+001C-1E, U+0085 and U+2028/9, which would silently rewrite those bytes as newlines."""
    lines = re.split(r"\r\n|\n", text)
    if lines and lines[-1] == "":
        lines.pop()  # text ended with a newline
    return lines


def _parse_unified_diff(patch: str) -> list[dict]:
    """Parse unified diff into hunks.

    Returns a list of hunks, each containing:
        - old_start: starting line number in original file (1-indexed)
        - old_count: number of lines in original
        - new_start: starting line number in new file (1-indexed)
        - new_count: number of lines in new file
        - lines: list of (action, content) tuples where action is ' ', '+', or '-'
    """
    hunks = []
    lines = _split_lines(patch)
    i = 0
    file_headers = 0
    line_offset = 0

    while i < len(lines):
        line = lines[i]

        if line.startswith("--- "):
            if i + 1 >= len(lines) or not lines[i + 1].startswith("+++ "):
                raise ValueError("incomplete file header")
            file_headers += 1
            if file_headers > 1 or hunks:
                raise ValueError("patch must contain only one file")
            i += 2
            continue

        # Look for hunk header: @@ -old_start,old_count +new_start,new_count @@
        if line.startswith("@@"):
            # Parse hunk header
            # Format: @@ -start,count +start,count @@ optional context
            match = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if not match:
                raise ValueError("invalid hunk header")

            old_start = int(match.group(1))
            old_count = int(match.group(2)) if match.group(2) else 1
            new_start = int(match.group(3))
            new_count = int(match.group(4)) if match.group(4) else 1

            if (old_count and old_start == 0) or (new_count and new_start == 0):
                raise ValueError("nonempty hunk ranges must start at line 1 or later")
            start = old_start if old_count == 0 else old_start - 1
            new_position = new_start if new_count == 0 else new_start - 1
            if new_position != start + line_offset:
                raise ValueError("hunk line positions are inconsistent")
            if hunks:
                previous = hunks[-1]
                previous_start = (previous["old_start"] if previous["old_count"] == 0
                                  else previous["old_start"] - 1)
                if start < previous_start + previous["old_count"] or start == previous_start:
                    raise ValueError("hunks overlap or are out of order")

            hunk = {
                "old_start": old_start,
                "old_count": old_count,
                "new_start": new_start,
                "new_count": new_count,
                "lines": [],
                "old_no_newline": False,
                "new_no_newline": False,
            }

            i += 1
            # Parse hunk lines. The header's counts say how many old/new lines the hunk
            # holds, so a removed line like "-- x" (diff text "--- x") or an added "++ x"
            # is content, not a file header.
            remaining_old, remaining_new = old_count, new_count
            while i < len(lines) and (
                remaining_old > 0 or remaining_new > 0 or lines[i].startswith("\\")
            ):
                line_i = lines[i]
                if line_i.startswith("\\"):
                    if line_i != "\\ No newline at end of file" or not hunk["lines"]:
                        raise ValueError("invalid no-newline marker")
                    previous_action = hunk["lines"][-1][0]
                    if previous_action in (" ", "-"):
                        if hunk["old_no_newline"]:
                            raise ValueError("duplicate no-newline marker")
                        hunk["old_no_newline"] = True
                    if previous_action in (" ", "+"):
                        if hunk["new_no_newline"]:
                            raise ValueError("duplicate no-newline marker")
                        hunk["new_no_newline"] = True
                    i += 1
                    continue
                if len(line_i) == 0:
                    # Empty line in diff = context line with empty content
                    action, content = " ", ""
                elif line_i[0] in " +-":
                    action, content = line_i[0], line_i[1:]
                else:
                    raise ValueError("invalid or incomplete hunk")
                if action in (" ", "-"):
                    if hunk["old_no_newline"]:
                        raise ValueError("old lines follow a no-newline marker")
                    remaining_old -= 1
                if action in (" ", "+"):
                    if hunk["new_no_newline"]:
                        raise ValueError("new lines follow a no-newline marker")
                    remaining_new -= 1
                if remaining_old < 0 or remaining_new < 0:
                    raise ValueError("hunk exceeds its declared line counts")
                hunk["lines"].append((action, content))
                i += 1

            if remaining_old or remaining_new:
                raise ValueError("incomplete hunk")
            hunks.append(hunk)
            line_offset += new_count - old_count
        else:
            if hunks:
                raise ValueError("unexpected content after hunk")
            i += 1

    return hunks


def _patch_text(text: str, hunks: list[dict], line_sep: str) -> tuple[str, int, int]:
    """Apply parsed hunks; return (new text, lines added, lines removed).

    Raises:
        ValueError: If a hunk does not match the text exactly.
    """
    # Keep each original line ending so unrelated mixed endings are not rewritten.
    original = _split_lines(text)
    endings = re.findall(r"\r\n|\n", text)
    if original and not text.endswith("\n"):
        endings.append("")
    _check_newline_markers(text, len(original), hunks)

    lines = original.copy()
    # Work from bottom to top so earlier hunks keep their line numbers.
    for hunk in sorted(hunks, key=lambda h: h["old_start"], reverse=True):
        start = _hunk_index(hunk)
        old = [content for action, content in hunk["lines"] if action in " -"]
        new = [content for action, content in hunk["lines"] if action in " +"]
        end = start + len(old)
        _check_hunk_context(hunk["old_start"], start, lines, old)
        endings[start:end] = _hunk_endings(hunk["lines"], start, endings, line_sep)
        lines[start:end] = new

    if endings:
        endings[:-1] = [ending or line_sep for ending in endings[:-1]]
        ends_with_newline = _ends_with_newline(text, original, lines, hunks[-1])
        endings[-1] = (endings[-1] or line_sep) if ends_with_newline else ""
    actions = [action for hunk in hunks for action, _ in hunk["lines"]]
    patched = "".join(line + ending for line, ending in zip(lines, endings))
    return patched, actions.count("+"), actions.count("-")


def _hunk_index(hunk: dict) -> int:
    """0-based start; a zero-length old range ("-N,0") inserts AFTER line N."""
    return hunk["old_start"] if hunk["old_count"] == 0 else hunk["old_start"] - 1


def _check_newline_markers(text: str, line_count: int, hunks: list[dict]) -> None:
    for hunk in hunks:
        at_end = hunk is hunks[-1] and _hunk_index(hunk) + hunk["old_count"] == line_count
        if (hunk["old_no_newline"] or hunk["new_no_newline"]) and not at_end:
            raise ValueError("No-newline marker must refer to end of file")
        if hunk["old_no_newline"] and text.endswith("\n"):
            raise ValueError("Old file has a trailing newline")


def _check_hunk_context(old_start: int, start: int, lines: list[str], expected: list[str]) -> None:
    """Require an exact match; there is no fuzzy matching."""
    if start > len(lines):
        raise ValueError(
            f"Hunk at line {old_start} is past end of file (file has {len(lines)} lines)"
        )
    actual = lines[start:start + len(expected)]
    if len(actual) != len(expected):
        raise ValueError(
            f"Hunk at line {old_start}: expected {len(expected)} lines, found {len(actual)}"
        )
    for offset, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(
                f"Hunk at line {old_start}: line {old_start + offset} does not match "
                f"(expected: {want!r}, got: {got!r})"
            )


def _hunk_endings(
    hunk_lines: list[tuple[str, str]], start: int, endings: list[str], line_sep: str
) -> list[str]:
    """Preserve context line endings and use nearby endings for inserted lines."""
    result: list[str] = []
    removed: list[str] = []
    cursor = start
    added_since_removal = 0
    for action, _ in hunk_lines:
        if action == " ":
            result.append(endings[cursor])
            cursor += 1
            removed.clear()
            added_since_removal = 0
        elif action == "-":
            removed.append(endings[cursor])
            cursor += 1
        else:
            if removed:
                nearby = removed[min(added_since_removal, len(removed) - 1)]
            elif cursor < len(endings):
                nearby = endings[cursor]
            else:
                nearby = endings[cursor - 1] if cursor > 0 else line_sep
            result.append(nearby or line_sep)
            added_since_removal += 1
    return result


def _ends_with_newline(text: str, original: list[str], patched: list[str], last_hunk: dict) -> bool:
    """Decide whether the patched file ends with a newline."""
    if last_hunk["new_no_newline"]:
        return False
    if last_hunk["old_no_newline"] or text.endswith("\n") or (not original and patched):
        return True
    if not last_hunk["old_count"] or _hunk_index(last_hunk) + last_hunk["old_count"] != len(original):
        return False
    # The final unterminated line was removed, so the patch supplies the new ending.
    actions = [action for action, _ in last_hunk["lines"]]
    last_old = next((action for action in reversed(actions) if action in " -"), None)
    last_new = next((action for action in reversed(actions) if action in " +"), None)
    return last_old == "-" and last_new != "+"


def _change_text(
    path: str,
    workspace_root: Path,
    expected_hash: str | None,
    sensitive_checker: SensitivePathChecker | None,
    change: Callable[[str, bytes], tuple[str, int, int]],
) -> ApplyPatchResult:
    """Rewrite one UTF-8 file. ``change`` returns the new text and the lines added and removed,
    or raises ValueError to leave the file alone."""
    # Sensitive path check
    if sensitive_checker and sensitive_checker.is_sensitive(path):
        return ApplyPatchResult(
            success=False,
            error_code=SENSITIVE_PATH_DENIED,
            error_message=f"Access denied: {path} matches sensitive path pattern",
        )

    # Validate path
    try:
        validated_path = validate_path(path, workspace_root, sensitive_checker)
    except PathJailError as e:
        return ApplyPatchResult(
            success=False,
            error_code=SENSITIVE_PATH_DENIED if isinstance(e, SensitivePathError) else PATH_ESCAPE,
            error_message=str(e),
        )

    # Check file exists
    if not validated_path.exists():
        return ApplyPatchResult(
            success=False,
            error_code=FILE_NOT_FOUND,
            error_message=f"File not found: {path}",
        )

    # Check it's not a directory
    if validated_path.is_dir():
        return ApplyPatchResult(
            success=False,
            error_code=IS_DIRECTORY,
            error_message=f"Path is a directory: {path}",
        )

    try:
        with anchored_path(workspace_root, validated_path) as safe_path:
            data = safe_path.read(MAX_PATCH_FILE_BYTES)
    except FileTooLargeError as e:
        return ApplyPatchResult(
            success=False,
            error_code=TOO_LARGE,
            error_message=str(e),
        )
    except OSError as e:
        return ApplyPatchResult(
            success=False,
            error_code=IO_ERROR,
            error_message=str(e),
        )

    # Check for binary content (NUL in first 8KB)
    sample = data[:8192]
    if b"\x00" in sample:
        return ApplyPatchResult(
            success=False,
            error_code=UNSUPPORTED_ENCODING,
            error_message="Cannot patch binary files",
        )

    # Compute old hash
    old_hash = _compute_hash(data)

    # Validate expected hash if provided
    if expected_hash is not None and expected_hash != old_hash:
        return ApplyPatchResult(
            success=False,
            error_code=HASH_MISMATCH,
            error_message=f"Hash mismatch: expected {expected_hash}, got {old_hash}",
            old_hash=old_hash,
        )

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return ApplyPatchResult(
            success=False,
            error_code=UNSUPPORTED_ENCODING,
            error_message="File is not valid UTF-8",
            old_hash=old_hash,
        )

    try:
        patched_text, lines_added, lines_removed = change(text, data)
    except ValueError as exc:
        return ApplyPatchResult(
            success=False, error_code=PATCH_FAILED, error_message=str(exc), old_hash=old_hash
        )

    patched_data = patched_text.encode("utf-8")
    new_hash = _compute_hash(patched_data)

    # Atomic write
    try:
        with anchored_path(workspace_root, validated_path, create_parents=True) as safe_path:
            safe_path.write(patched_data)

        return ApplyPatchResult(
            success=True,
            old_hash=old_hash,
            new_hash=new_hash,
            lines_added=lines_added,
            lines_removed=lines_removed,
        )

    except OSError as e:
        return ApplyPatchResult(
            success=False,
            error_code=IO_ERROR,
            error_message=str(e),
            old_hash=old_hash,
        )


def apply_patch(
    path: str,
    patch: str,
    workspace_root: Path,
    expected_hash: str | None = None,
    sensitive_checker: SensitivePathChecker | None = None,
) -> ApplyPatchResult:
    """Apply a single-file unified diff with exact context matching.

    Existing line endings are preserved; inserted lines use nearby endings, or
    LF when the file has no line-ending convention. Explicit no-newline markers
    control the final newline.

    Args:
        path: Relative path to patch
        patch: Unified diff format patch
        workspace_root: Workspace root directory
        expected_hash: If provided, verify file hash before applying
        sensitive_checker: If set, deny access to sensitive paths

    Returns:
        ApplyPatchResult with operation status and statistics
    """
    def change(text: str, data: bytes) -> tuple[str, int, int]:
        try:
            hunks = _parse_unified_diff(patch)
        except ValueError as exc:
            raise ValueError(f"Invalid patch: {exc}") from exc
        if not hunks:
            raise ValueError("No valid hunks found in patch")
        return _patch_text(text, hunks, "\r\n" if _detect_line_endings(data) == "CRLF" else "\n")

    return _change_text(path, workspace_root, expected_hash, sensitive_checker, change)


def edit_file(
    path: str,
    old_text: str,
    new_text: str,
    workspace_root: Path,
    sensitive_checker: SensitivePathChecker | None = None,
) -> ApplyPatchResult:
    """Replace text that occurs exactly once in a file."""

    def change(text: str, data: bytes) -> tuple[str, int, int]:
        old, new = old_text, new_text
        if _detect_line_endings(data) == "CRLF":
            # The model sees plain line breaks.
            old, new = (re.sub(r"\r?\n", "\r\n", value) for value in (old, new))
        if not old:
            raise ValueError("old_text is empty; use write_file to create or replace a whole file")
        if old == new:
            raise ValueError("old_text and new_text are the same")
        found = text.count(old)
        if found == 0:
            raise ValueError("old_text was not found. Copy it exactly from read_file, including indentation")
        if found > 1:
            raise ValueError(f"old_text was found {found} times. Include more of the lines around it")
        return text.replace(old, new), len(_split_lines(new)), len(_split_lines(old))

    return _change_text(path, workspace_root, None, sensitive_checker, change)
