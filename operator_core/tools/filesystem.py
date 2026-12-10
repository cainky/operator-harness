"""Filesystem tools with path jail security."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

from pydantic import BaseModel

from operator_core.path_jail import PathJailError, SensitivePathError, validate_path
from operator_core.sensitive import SENSITIVE_PATH_DENIED, SensitivePathChecker
from operator_core.tools._safe_read import FileTooLargeError, read_regular_file
from operator_core.tools.base import ToolResult

# Largest file apply_patch will load (it holds the old and new text in memory).
MAX_PATCH_FILE_BYTES = 4 * 1024 * 1024

# Error codes
NOT_FOUND = "NOT_FOUND"
FILE_NOT_FOUND = "FILE_NOT_FOUND"
PATH_ESCAPE = "PATH_ESCAPE"
IS_BINARY = "IS_BINARY"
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


class DeleteResult(ToolResult):
    """Result of delete_file operation."""

    pass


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
    elif has_crlf:
        return "CRLF"
    elif has_lf:
        return "LF"
    else:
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
            data = read_regular_file(validated_path, max_bytes)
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

        # Split lines preserving line endings for counting
        lines = text.splitlines()
        total_lines = len(lines)

        # Apply line range
        start_idx = max(0, start_line - 1)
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
        # Create parent directories
        validated_path.parent.mkdir(parents=True, exist_ok=True)

        # Atomic write: write to temp file then replace
        # Use same directory for temp file to ensure same filesystem
        fd, tmp_path = tempfile.mkstemp(
            dir=validated_path.parent,
            prefix=".tmp_",
            suffix=".partial",
        )
        try:
            os.write(fd, data)
            os.close(fd)
            fd = -1  # Mark as closed to avoid double-close in except block
            # Atomic replace
            Path(tmp_path).replace(validated_path)
        except Exception:
            # Clean up temp file on error
            if fd >= 0:
                os.close(fd)
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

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
    # Handle "." as workspace root
    if path == ".":
        validated_path = workspace_root.resolve()
    else:
        try:
            validated_path = validate_path(path, workspace_root)
        except PathJailError as e:
            return ListDirResult(
                success=False,
                error_code=PATH_ESCAPE,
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
        for entry in validated_path.iterdir():
            try:
                stat = entry.stat()
                all_entries.append(
                    DirEntry(
                        name=entry.name,
                        is_dir=entry.is_dir(),
                        size=stat.st_size if not entry.is_dir() else 0,
                    )
                )
            except OSError:
                # Skip entries we can't stat
                continue

        # Filter out sensitive entries
        if sensitive_checker:
            parent_rel = "" if path == "." else path.replace("\\", "/")
            all_entries = [
                e for e in all_entries
                if not sensitive_checker.is_sensitive(
                    f"{parent_rel}/{e.name}" if parent_rel else e.name
                )
            ]

        # Sort by name
        all_entries.sort(key=lambda e: e.name.lower())

        total_count = len(all_entries)
        truncated = total_count > max_entries
        entries = all_entries[:max_entries]

        return ListDirResult(
            success=True,
            entries=entries,
            total_count=total_count,
            truncated=truncated,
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
        validated_path.unlink()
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

    while i < len(lines):
        line = lines[i]

        # Look for hunk header: @@ -old_start,old_count +new_start,new_count @@
        if line.startswith("@@"):
            # Parse hunk header
            # Format: @@ -start,count +start,count @@ optional context
            match = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if not match:
                i += 1
                continue

            old_start = int(match.group(1))
            old_count = int(match.group(2)) if match.group(2) else 1
            new_start = int(match.group(3))
            new_count = int(match.group(4)) if match.group(4) else 1

            hunk = {
                "old_start": old_start,
                "old_count": old_count,
                "new_start": new_start,
                "new_count": new_count,
                "lines": [],
            }

            i += 1
            # Parse hunk lines. The header's counts say how many old/new lines the hunk
            # holds, so a removed line like "-- x" (diff text "--- x") or an added "++ x"
            # is content, not a file header.
            remaining_old, remaining_new = old_count, new_count
            while i < len(lines) and (remaining_old > 0 or remaining_new > 0):
                line_i = lines[i]
                if line_i.startswith("\\"):
                    # "\ No newline at end of file" - skip
                    i += 1
                    continue
                if len(line_i) == 0:
                    # Empty line in diff = context line with empty content
                    action, content = " ", ""
                elif line_i[0] in " +-":
                    action, content = line_i[0], line_i[1:]
                else:
                    break  # unknown line format: end of hunk
                if action in (" ", "-"):
                    remaining_old -= 1
                if action in (" ", "+"):
                    remaining_new -= 1
                hunk["lines"].append((action, content))
                i += 1

            hunks.append(hunk)
        else:
            i += 1

    return hunks


def apply_patch(
    path: str,
    patch: str,
    workspace_root: Path,
    expected_hash: str | None = None,
    sensitive_checker: SensitivePathChecker | None = None,
) -> ApplyPatchResult:
    """Apply a unified diff patch to a file.

    Args:
        path: Relative path to patch
        patch: Unified diff format patch
        workspace_root: Workspace root directory
        expected_hash: If provided, verify file hash before applying
        sensitive_checker: If set, deny access to sensitive paths

    Returns:
        ApplyPatchResult with operation status and statistics
    """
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
        data = read_regular_file(validated_path, MAX_PATCH_FILE_BYTES)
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

    # Detect original line endings
    original_line_endings = _detect_line_endings(data)

    # Try to decode as UTF-8
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return ApplyPatchResult(
            success=False,
            error_code=UNSUPPORTED_ENCODING,
            error_message="File is not valid UTF-8",
            old_hash=old_hash,
        )

    # Split into lines (preserving empty lines but not line endings)
    original_lines = _split_lines(text)

    # Parse the patch
    hunks = _parse_unified_diff(patch)

    if not hunks:
        return ApplyPatchResult(
            success=False,
            error_code=PATCH_FAILED,
            error_message="No valid hunks found in patch",
            old_hash=old_hash,
        )

    # Apply hunks - work from bottom to top to avoid offset issues
    # Sort hunks by old_start in descending order
    hunks_sorted = sorted(hunks, key=lambda h: h["old_start"], reverse=True)

    lines_added = 0
    lines_removed = 0
    patched_lines = original_lines.copy()

    for hunk in hunks_sorted:
        old_start = hunk["old_start"]
        # Convert to 0-indexed
        # A zero-length old range ("-N,0") inserts AFTER line N; otherwise N is the first line.
        start_idx = old_start if hunk["old_count"] == 0 else old_start - 1

        # Extract expected context/removed lines from hunk
        expected_old_lines = []
        new_lines = []

        for action, content in hunk["lines"]:
            if action == " ":
                expected_old_lines.append(content)
                new_lines.append(content)
            elif action == "-":
                expected_old_lines.append(content)
                lines_removed += 1
            elif action == "+":
                new_lines.append(content)
                lines_added += 1

        # Verify context matches exactly (no fuzzy matching)
        end_idx = start_idx + len(expected_old_lines)

        # Handle edge case: patch at end of file
        if start_idx > len(patched_lines):
            return ApplyPatchResult(
                success=False,
                error_code=PATCH_FAILED,
                error_message=f"Hunk at line {old_start} is past end of file (file has {len(patched_lines)} lines)",
                old_hash=old_hash,
            )

        # Get actual lines from file
        actual_old_lines = patched_lines[start_idx:end_idx]

        # Exact match required
        if actual_old_lines != expected_old_lines:
            # Generate helpful error message
            if len(actual_old_lines) != len(expected_old_lines):
                msg = f"Hunk at line {old_start}: expected {len(expected_old_lines)} lines, found {len(actual_old_lines)}"
            else:
                # Find first mismatch
                for j, (actual, expected) in enumerate(
                    zip(actual_old_lines, expected_old_lines)
                ):
                    if actual != expected:
                        msg = f"Hunk at line {old_start}: line {old_start + j} does not match (expected: {expected!r}, got: {actual!r})"
                        break
                else:
                    msg = f"Hunk at line {old_start}: context mismatch"

            return ApplyPatchResult(
                success=False,
                error_code=PATCH_FAILED,
                error_message=msg,
                old_hash=old_hash,
            )

        # Apply the hunk by replacing old lines with new lines
        patched_lines[start_idx:end_idx] = new_lines

    # Determine line ending to use
    if original_line_endings == "CRLF":
        line_sep = "\r\n"
    else:
        # Default to LF for "LF", "mixed", or "none"
        line_sep = "\n"

    # Reconstruct content with original line endings
    # Check if original file ended with a newline
    original_ends_with_newline = text.endswith("\n") or text.endswith("\r\n")

    patched_content = line_sep.join(patched_lines)
    if original_ends_with_newline and patched_lines:
        patched_content += line_sep

    # Encode to bytes
    patched_data = patched_content.encode("utf-8")
    new_hash = _compute_hash(patched_data)

    # Atomic write
    try:
        validated_path.parent.mkdir(parents=True, exist_ok=True)

        fd, tmp_path = tempfile.mkstemp(
            dir=validated_path.parent,
            prefix=".tmp_",
            suffix=".partial",
        )
        try:
            os.write(fd, patched_data)
            os.close(fd)
            fd = -1
            Path(tmp_path).replace(validated_path)
        except Exception:
            if fd >= 0:
                os.close(fd)
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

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
