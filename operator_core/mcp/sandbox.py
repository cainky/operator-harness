"""Sandbox tools for MCP server — isolated Docker execution + workspace file ops.

Provides 5 MCP tools:
- sandbox_exec: Run commands inside a Docker container
- sandbox_read: Read files from workspace (host-side, path-jailed)
- sandbox_write: Write files to workspace (host-side, path-jailed)
- sandbox_list: List directory contents (host-side, path-jailed)
- sandbox_patch: Find-replace patch on a file (host-side, path-jailed)
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import threading
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from operator_core._async_cleanup import await_cleanup, run_owned_sync
from operator_core.path_jail import PathJailError, validate_path
from operator_core.policy.engine import Mode, PolicyDecision, PolicyEngine
from operator_core.redaction import Redactor
from operator_core.runners.base import normalize_command_result, redact_command_result
from operator_core.runners.docker.ctl import DEFAULT_IMAGE
from operator_core.runners.docker.runner import DockerRunner
from operator_core.sensitive import SENSITIVE_PATH_DENIED, SensitivePathChecker
from operator_core.tools._anchored_fs import anchored_path
from operator_core.tools._safe_read import FileTooLargeError
from operator_core.tools.command import CmdResult
from operator_core.tools.filesystem import (
    MAX_LIST_ENTRIES,
    MAX_LIST_SCAN_ENTRIES,
    MAX_PATCH_FILE_BYTES,
    list_dir,
    read_file,
)
from operator_core.workspace_guard import dangerous_workspace_reason

logger = logging.getLogger(__name__)

# Caps
MAX_READ_BYTES = 512 * 1024  # 512 KiB
MAX_READ_LINES = 10_000
MAX_WRITE_BYTES = 500 * 1024  # 500 KiB
MAX_PATCH_TEXT_BYTES = 256 * 1024  # 256 KiB per old_text/new_text
MAX_EXEC_TIMEOUT = 300
MAX_CMD_ITEMS = 32
MAX_CMD_ITEM_LEN = 4096

# Dangerous workspace roots (platform-specific)
def _compute_hash(data: bytes) -> str:
    """SHA-256 truncated to 12 hex chars."""
    return hashlib.sha256(data).hexdigest()[:12]


def _mcp_text(text: str, **extra: Any) -> dict:
    """Build MCP success response with text content."""
    result: dict[str, Any] = {
        "content": [{"type": "text", "text": text}],
    }
    if extra:
        result["data"] = extra
    return result


def _mcp_error(text: str, **extra: Any) -> dict:
    """Build MCP error response."""
    result: dict[str, Any] = {
        "isError": True,
        "content": [{"type": "text", "text": text}],
    }
    if extra:
        result["data"] = extra
    return result


class SandboxManager:
    """Owns a DockerRunner + workspace Path for sandboxed MCP tool execution.

    All operations are serialized via asyncio.Lock to prevent interleaved
    writes, patches, and runner reuse race conditions.
    """

    def __init__(
        self,
        workspace: Path,
        image: str = DEFAULT_IMAGE,
        network: str = "none",
        memory: str | None = "512m",
        cpus: str | None = "1",
        pids_limit: int | None = 256,
        allow_sensitive: bool = False,
        redact_artifacts: bool = False,
    ):
        workspace = Path(os.path.abspath(workspace))
        reason = dangerous_workspace_reason(workspace)
        if reason:
            raise ValueError(f"Refusing dangerous workspace root: {workspace} ({reason})")
        self.workspace = workspace.resolve()

        # Safety: the whole workspace is mounted into the container, where the
        # sensitive-path denylist does not apply. Refuse roots, system folders and
        # the home folder (or anything above it).
        reason = dangerous_workspace_reason(self.workspace)
        if reason:
            raise ValueError(f"Refusing dangerous workspace root: {self.workspace} ({reason})")

        self.workspace.mkdir(parents=True, exist_ok=True)

        # Sensitive path checker — active unless explicitly opted out
        self._sensitive: SensitivePathChecker | None = (
            None if allow_sensitive else SensitivePathChecker(self.workspace)
        )
        self._redactor: Redactor | None = Redactor() if redact_artifacts else None

        self._runner = DockerRunner(
            image=image,
            network=network,
            memory=memory,
            cpus=cpus,
            pids_limit=pids_limit,
        )
        self._lock = asyncio.Lock()
        self._cleanup_unknown = False

    def close(self) -> bool:
        """Destroy the Docker container and report whether removal was confirmed."""
        return self._runner.close() is True and not self._cleanup_unknown

    async def _workspace_available(self) -> bool:
        """Require the workspace bind mount to be detached before host-side access."""
        if self._cleanup_unknown:
            return False
        if self._runner._container_id is None:
            return True
        removed, error, cancelled = await await_cleanup(
            asyncio.to_thread(self._runner.cleanup_container)
        )
        if cancelled:
            raise asyncio.CancelledError
        if error is not None:
            logger.warning("Container cleanup failed: %s", type(error).__name__)
            return False
        return removed is True and self._runner._container_id is None

    def _record_command_result(self, value: object) -> CmdResult:
        """Keep unknown cleanup failures quarantined while the manager is alive."""
        result = normalize_command_result(value)
        if getattr(self._runner, "_client_cleanup_failed", False) is True or (
            result.error_code == "INVALID_RUNNER_RESULT"
        ) or (
            result.error_code == "KILL_FAILED" and self._runner._container_id is None
        ):
            self._cleanup_unknown = True
        return result


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------

HandlerFunc = Callable[
    ["SandboxManager", dict],
    Coroutine[Any, Any, dict],
]


async def handle_sandbox_exec(sandbox: SandboxManager, arguments: dict) -> dict:
    """Run a command inside the Docker container.

    Primary interface uses cmd as list[str]. No shell parsing.
    """
    cmd = arguments.get("cmd")
    if not cmd or not isinstance(cmd, list):
        return _mcp_error("'cmd' is required and must be a string array")

    if len(cmd) > MAX_CMD_ITEMS:
        return _mcp_error(f"cmd has too many items (max {MAX_CMD_ITEMS})")

    for i, item in enumerate(cmd):
        if not isinstance(item, str):
            return _mcp_error(f"cmd[{i}] must be a string")
        if "\x00" in item:
            return _mcp_error(f"cmd[{i}] must not contain a NUL byte")
        if len(item) > MAX_CMD_ITEM_LEN:
            return _mcp_error(f"cmd[{i}] exceeds max length ({MAX_CMD_ITEM_LEN})")
        try:
            item.encode("utf-8")
        except UnicodeEncodeError:
            return _mcp_error(f"cmd[{i}] must be valid Unicode text")

    cwd = arguments.get("cwd", ".")
    if not isinstance(cwd, str):
        return _mcp_error("cwd must be a string")
    if "\x00" in cwd:
        return _mcp_error("cwd must not contain a NUL byte")
    try:
        cwd.encode("utf-8")
    except UnicodeEncodeError:
        return _mcp_error("cwd must be valid Unicode text")

    # MCP has no interactive confirmation channel. Reuse the command policy
    # in non-interactive normal mode so dangerous, unknown, and hard-denied
    # commands cannot bypass the policy gate merely by entering through MCP.
    policy = PolicyEngine(mode=Mode.NORMAL, interactive=False)
    decision = policy.check_command(cmd)
    if decision.decision != PolicyDecision.ALLOW:
        reason = ", ".join(decision.reason_codes) or "command_not_allowed"
        logger.warning(
            "MCP sandbox command denied by policy (%s; argc=%d)", reason, len(cmd)
        )
        return _mcp_error(
            f"Command denied by sandbox policy ({reason}). "
            "Run it through an interactive Operator session if it needs confirmation.",
            error_code="POLICY_DENIED",
            reason_codes=decision.reason_codes,
        )

    timeout = arguments.get("timeout", 60)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout < 1:
        return _mcp_error("timeout must be a positive number of seconds")
    if isinstance(timeout, float) and not math.isfinite(timeout):
        return _mcp_error("timeout must be finite")
    timeout = min(int(timeout), MAX_EXEC_TIMEOUT)

    async with sandbox._lock:
        if sandbox._cleanup_unknown:
            return _mcp_error(
                "Container cleanup was not confirmed; workspace access is blocked.",
                error_code="KILL_FAILED",
            )
        cancellation_event = threading.Event()
        worker = asyncio.create_task(
            asyncio.to_thread(
                sandbox._runner.run_cmd,
                cmd=cmd,
                workspace_root=sandbox.workspace,
                cwd=cwd,
                timeout_s=timeout,
                cancellation_event=cancellation_event,
            )
        )
        try:
            # Cancelling an asyncio.to_thread await does not stop its OS thread.
            # Keep the manager lock until the Docker call really exits, or a
            # second MCP request could reuse/replace its container concurrently.
            result = sandbox._record_command_result(await asyncio.shield(worker))
        except asyncio.CancelledError:
            # Ask Docker exec to stop, then keep the lock until it has killed
            # the client and removed its ephemeral container.
            cancellation_event.set()
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            try:
                sandbox._record_command_result(worker.result())
            except BaseException:
                sandbox._cleanup_unknown = True
            raise
        except Exception:
            sandbox._cleanup_unknown = True
            return _mcp_error(
                "Container cleanup was not confirmed; workspace access is blocked.",
                error_code="KILL_FAILED",
            )

    # Apply redaction to command output if enabled
    redaction_info = redact_command_result(result, sandbox._redactor) if sandbox._redactor else None

    data = {
        "exit_code": result.exit_code,
        "duration_ms": result.duration_ms,
        "stdout_truncated": result.stdout_truncated,
        "stderr_truncated": result.stderr_truncated,
    }
    if result.error_code:
        data["error_code"] = result.error_code
    if sandbox._runner._container_id is not None:
        data["container_cleanup_failed"] = True
    if redaction_info is not None:
        data["redaction_applied"] = redaction_info.applied
        data["redaction_counts"] = redaction_info.counts
        if redaction_info.warnings:
            data["redaction_warnings"] = redaction_info.warnings

    # Build human-readable text
    parts = []
    if result.stdout:
        parts.append(result.stdout)
    if result.stderr:
        parts.append(f"[stderr]\n{result.stderr}")
    if result.error_message:
        parts.append(f"[error] {result.error_message}")
    if not parts:
        parts.append(f"(exit code {result.exit_code})")

    text = "\n".join(parts)

    if not result.success:
        return _mcp_error(text, **data)

    return _mcp_text(text, **data)


async def handle_sandbox_read(sandbox: SandboxManager, arguments: dict) -> dict:
    """Read a file from workspace (host-side via path jail)."""
    path = arguments.get("path")
    if not path or not isinstance(path, str):
        return _mcp_error("'path' is required")

    # Sensitive path check
    if sandbox._sensitive and sandbox._sensitive.is_sensitive(path):
        return _mcp_error(
            f"Access denied: {path} matches sensitive path pattern",
            error_code=SENSITIVE_PATH_DENIED,
        )

    offset = arguments.get("offset", 0)  # line offset (0-indexed)
    limit = arguments.get("limit", MAX_READ_LINES)
    if isinstance(offset, bool) or not isinstance(offset, int):
        return _mcp_error("offset must be an integer")
    if isinstance(limit, bool) or not isinstance(limit, int):
        return _mcp_error("limit must be an integer")
    offset = max(offset, 0)
    limit = max(0, min(limit, MAX_READ_LINES))

    async with sandbox._lock:
        if not await sandbox._workspace_available():
            return _mcp_error(
                "Container cleanup was not confirmed; workspace access is blocked.",
                error_code="KILL_FAILED",
            )
        result = await run_owned_sync(
            read_file,
            path, sandbox.workspace, start_line=offset + 1, max_lines=limit,
            max_bytes=MAX_READ_BYTES, sensitive_checker=sandbox._sensitive,
        )

    if not result.success:
        message = result.error_message or "File read failed"
        if result.error_code in ("PATH_ESCAPE", SENSITIVE_PATH_DENIED):
            message = f"Path blocked: {message}"
        elif result.error_code == "IO_ERROR":
            message = f"Read error: {message}"
        if result.error_code == "TOO_LARGE":
            return _mcp_error(message, total_bytes=result.total_bytes)
        return _mcp_error(message)

    if result.is_binary:
        return _mcp_text(
            "(binary file)",
            is_binary=True,
            total_bytes=result.total_bytes,
            content_hash=result.content_hash,
        )

    return _mcp_text(
        result.content or "",
        is_binary=False,
        total_bytes=result.total_bytes,
        total_lines=result.total_lines,
        lines_returned=result.lines_in_excerpt,
        offset=offset,
        truncated=result.truncated,
        content_hash=result.content_hash,
    )


async def handle_sandbox_write(sandbox: SandboxManager, arguments: dict) -> dict:
    """Write a file to workspace (host-side via path jail)."""
    path = arguments.get("path")
    content = arguments.get("content")
    if not path or not isinstance(path, str):
        return _mcp_error("'path' is required")
    if content is None or not isinstance(content, str):
        return _mcp_error("'content' is required and must be a string")

    # Sensitive path check
    if sandbox._sensitive and sandbox._sensitive.is_sensitive(path):
        return _mcp_error(
            f"Access denied: {path} matches sensitive path pattern",
            error_code=SENSITIVE_PATH_DENIED,
        )

    # Encode and check size
    try:
        encoded = content.encode("utf-8")
    except UnicodeEncodeError:
        return _mcp_error("content must be valid Unicode text")
    if len(encoded) > MAX_WRITE_BYTES:
        return _mcp_error(
            f"Content too large: {len(encoded)} bytes (max {MAX_WRITE_BYTES})"
        )

    def write() -> dict:
        try:
            validated = validate_path(path, sandbox.workspace, sandbox._sensitive)
        except PathJailError as e:
            return _mcp_error(f"Path blocked: {e}")

        try:
            with anchored_path(sandbox.workspace, validated, create_parents=True) as safe_path:
                safe_path.write(encoded)
        except OSError as e:
            return _mcp_error(f"Write error: {e}")

        return _mcp_text(
            f"Wrote {len(encoded)} bytes to {path}",
            bytes_written=len(encoded),
            new_hash=_compute_hash(encoded),
        )

    async with sandbox._lock:
        if not await sandbox._workspace_available():
            return _mcp_error(
                "Container cleanup was not confirmed; workspace access is blocked.",
                error_code="KILL_FAILED",
            )
        return await run_owned_sync(write)


async def handle_sandbox_list(sandbox: SandboxManager, arguments: dict) -> dict:
    """List directory contents (host-side via path jail)."""
    path = arguments.get("path", ".")
    if not isinstance(path, str):
        return _mcp_error("path must be a string")
    max_entries = arguments.get("max_entries", 200)
    if (
        isinstance(max_entries, bool)
        or not isinstance(max_entries, int)
        or max_entries < 0
    ):
        return _mcp_error("max_entries must be a non-negative integer")
    async with sandbox._lock:
        if not await sandbox._workspace_available():
            return _mcp_error(
                "Container cleanup was not confirmed; workspace access is blocked.",
                error_code="KILL_FAILED",
            )
        result = await run_owned_sync(
            list_dir, path, sandbox.workspace, max_entries, sandbox._sensitive
        )

    if not result.success:
        message = result.error_message or "Directory listing failed"
        if result.error_code in ("PATH_ESCAPE", SENSITIVE_PATH_DENIED):
            message = f"Path blocked: {message}"
        return _mcp_error(message)

    entries = [entry.model_dump() for entry in result.entries]

    # Format as readable text + structured data
    lines = []
    for e in entries:
        kind = "dir" if e["is_dir"] else "file"
        size = f" ({e['size']} bytes)" if not e["is_dir"] else ""
        lines.append(f"  {kind}  {e['name']}{size}")

    text = "\n".join(lines) if lines else (
        "(no entries shown)" if result.truncated else "(empty directory)"
    )
    if result.count_is_lower_bound:
        text += f"\n  ... scan limit reached after {MAX_LIST_SCAN_ENTRIES} entries; more may exist"
    elif result.truncated:
        text += f"\n  ... and {result.total_count - len(entries)} more"

    return _mcp_text(
        text,
        entries=entries,
        total_count=result.total_count,
        truncated=result.truncated,
        count_is_lower_bound=result.count_is_lower_bound,
    )


async def handle_sandbox_patch(sandbox: SandboxManager, arguments: dict) -> dict:
    """Find-replace patch on a file (host-side via path jail).

    old_text must appear exactly once in the file.
    """
    path = arguments.get("path")
    old_text = arguments.get("old_text")
    new_text = arguments.get("new_text")

    if not path or not isinstance(path, str):
        return _mcp_error("'path' is required")
    if old_text is None or not isinstance(old_text, str):
        return _mcp_error("'old_text' is required")
    if new_text is None or not isinstance(new_text, str):
        return _mcp_error("'new_text' is required")

    # Sensitive path check
    if sandbox._sensitive and sandbox._sensitive.is_sensitive(path):
        return _mcp_error(
            f"Access denied: {path} matches sensitive path pattern",
            error_code=SENSITIVE_PATH_DENIED,
        )

    # Cap sizes
    for name, value in (("old_text", old_text), ("new_text", new_text)):
        try:
            size = len(value.encode("utf-8"))
        except UnicodeEncodeError:
            return _mcp_error(f"{name} must be valid Unicode text")
        if size > MAX_PATCH_TEXT_BYTES:
            return _mcp_error(f"{name} too large (max {MAX_PATCH_TEXT_BYTES} bytes)")

    def patch() -> dict:
        try:
            validated = validate_path(path, sandbox.workspace, sandbox._sensitive)
        except PathJailError as e:
            return _mcp_error(f"Path blocked: {e}")

        if not validated.exists():
            return _mcp_error(f"File not found: {path}")

        if validated.is_dir():
            return _mcp_error(f"Path is a directory: {path}")

        try:
            with anchored_path(sandbox.workspace, validated) as safe_path:
                data = safe_path.read(MAX_PATCH_FILE_BYTES)
        except FileTooLargeError as e:
            return _mcp_error(str(e), total_bytes=e.size)
        except OSError as e:
            return _mcp_error(f"Read error: {e}")

        # Binary check
        if b"\x00" in data[:8192]:
            return _mcp_error("Cannot patch binary files")

        old_hash = _compute_hash(data)

        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return _mcp_error("File is not valid UTF-8")

        # Count occurrences
        count = text.count(old_text)
        if count == 0:
            return _mcp_error(
                "old_text not found in file",
                old_hash=old_hash,
            )
        if count > 1:
            return _mcp_error(
                f"old_text found {count} times (must be unique)",
                old_hash=old_hash,
            )

        # Replace
        new_content = text.replace(old_text, new_text, 1)
        new_data = new_content.encode("utf-8")
        new_hash = _compute_hash(new_data)

        # Atomic write
        try:
            with anchored_path(sandbox.workspace, validated, create_parents=True) as safe_path:
                safe_path.write(new_data)
        except OSError as e:
            return _mcp_error(f"Write error: {e}")

        return _mcp_text(
            f"Patched {path}",
            old_hash=old_hash,
            new_hash=new_hash,
        )

    async with sandbox._lock:
        if not await sandbox._workspace_available():
            return _mcp_error(
                "Container cleanup was not confirmed; workspace access is blocked.",
                error_code="KILL_FAILED",
            )
        return await run_owned_sync(patch)


# ---------------------------------------------------------------------------
# MCP tool schemas
# ---------------------------------------------------------------------------

SANDBOX_TOOL_SCHEMAS: list[dict] = [
    {
        "name": "sandbox_exec",
        "description": (
            "Run a command inside an isolated Docker container. "
            "The command is specified as an array of strings (no shell parsing). "
            "The container has the workspace mounted at /workspace."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "cmd": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": MAX_CMD_ITEM_LEN},
                    "maxItems": MAX_CMD_ITEMS,
                    "description": "Command and arguments as array (e.g. [\"python\", \"script.py\"])",
                },
                "cwd": {
                    "type": "string",
                    "description": "Working directory relative to workspace (default '.')",
                    "default": ".",
                },
                "timeout": {
                    "type": "integer",
                    "description": f"Timeout in seconds (default 60, max {MAX_EXEC_TIMEOUT})",
                    "default": 60,
                    "maximum": MAX_EXEC_TIMEOUT,
                },
            },
            "required": ["cmd"],
        },
    },
    {
        "name": "sandbox_read",
        "description": (
            "Read a text file from the sandbox workspace. "
            "Returns content with line-based pagination. "
            "Binary files are detected and flagged."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to workspace",
                },
                "offset": {
                    "type": "integer",
                    "description": "Line offset to start reading from (0-indexed, default 0)",
                    "default": 0,
                },
                "limit": {
                    "type": "integer",
                    "description": f"Max lines to return (default/max {MAX_READ_LINES})",
                    "default": MAX_READ_LINES,
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "sandbox_write",
        "description": (
            "Write UTF-8 text content to a file in the sandbox workspace. "
            "Creates parent directories as needed. "
            f"Max content size: {MAX_WRITE_BYTES // 1024}KB."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to workspace",
                },
                "content": {
                    "type": "string",
                    "description": "UTF-8 text content to write",
                },
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "sandbox_list",
        "description": (
            "List files and directories in the sandbox workspace. "
            "Returns name, type, and size for each entry."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path relative to workspace (default '.')",
                    "default": ".",
                },
                "max_entries": {
                    "type": "integer",
                    "description": (
                        f"Max entries to return (default 200, max {MAX_LIST_ENTRIES}); "
                        f"directory scan stops after {MAX_LIST_SCAN_ENTRIES} entries"
                    ),
                    "default": 200,
                    "minimum": 0,
                    "maximum": MAX_LIST_ENTRIES,
                },
            },
        },
    },
    {
        "name": "sandbox_patch",
        "description": (
            "Find-replace patch: replace exactly one occurrence of old_text "
            "with new_text in a file. Fails if old_text is not found or "
            "appears more than once. Returns old and new file hashes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to workspace",
                },
                "old_text": {
                    "type": "string",
                    "description": "Text to find (must appear exactly once)",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text",
                },
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
]

SANDBOX_TOOL_HANDLERS: dict[str, HandlerFunc] = {
    "sandbox_exec": handle_sandbox_exec,
    "sandbox_read": handle_sandbox_read,
    "sandbox_write": handle_sandbox_write,
    "sandbox_list": handle_sandbox_list,
    "sandbox_patch": handle_sandbox_patch,
}

__all__ = [
    "SandboxManager",
    "SANDBOX_TOOL_SCHEMAS",
    "SANDBOX_TOOL_HANDLERS",
]
