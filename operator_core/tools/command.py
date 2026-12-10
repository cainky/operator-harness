"""Command execution tool with streaming output capture."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from operator_core import _subproc
from operator_core.path_jail import PathJailError, validate_path
from operator_core.tools._proctree import ProcessTree, popen_flags
from operator_core.tools.base import ToolResult

# Error codes
TIMEOUT = "TIMEOUT"
KILL_FAILED = "KILL_FAILED"
PATH_ESCAPE = "PATH_ESCAPE"
NOT_FOUND = "NOT_FOUND"
NOT_A_DIRECTORY = "NOT_A_DIRECTORY"
EXECUTION_ERROR = "EXECUTION_ERROR"
COMMAND_FAILED = "COMMAND_FAILED"


class CmdResult(ToolResult):
    """Result of command execution."""

    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    duration_ms: int = 0
    # Kill failure metadata (only set when error_code == KILL_FAILED)
    kill_attempted: bool = False
    kill_methods: list[str] | None = None
    pid: int | None = None


class OutputBuffer:
    """Thread-safe ring buffer for capturing streaming output.

    Keeps the last N bytes of output, discarding oldest data on overflow.
    This prevents OOM when commands produce large output.
    """

    def __init__(self, max_bytes: int = 1024 * 1024):
        """Initialize buffer with max capacity.

        Args:
            max_bytes: Maximum bytes to retain (default 1MB)
        """
        self.max_bytes = max_bytes
        self._buffer: deque[bytes] = deque()
        self._total_bytes = 0
        self._discarded_bytes = 0
        self._lock = threading.Lock()

    def write(self, data: bytes) -> None:
        """Write data to buffer, discarding oldest if over capacity.

        Args:
            data: Bytes to write
        """
        if not data:
            return

        with self._lock:
            self._buffer.append(data)
            self._total_bytes += len(data)

            # Discard oldest chunks while over capacity
            # but always keep at least the most recent chunk (or partial)
            while self._total_bytes > self.max_bytes and len(self._buffer) > 1:
                oldest = self._buffer.popleft()
                self._total_bytes -= len(oldest)
                self._discarded_bytes += len(oldest)

            # If single chunk exceeds capacity, trim it from the front
            if self._total_bytes > self.max_bytes and len(self._buffer) == 1:
                chunk = self._buffer[0]
                excess = self._total_bytes - self.max_bytes
                trimmed = chunk[excess:]
                self._buffer[0] = trimmed
                self._discarded_bytes += excess
                self._total_bytes = len(trimmed)

    def get_content(self) -> tuple[str, bool]:
        """Get buffer content as string.

        Returns:
            Tuple of (content_string, was_truncated)
        """
        with self._lock:
            data = b"".join(self._buffer)
            truncated = self._discarded_bytes > 0

            # Decode with replacement for invalid UTF-8
            try:
                content = data.decode("utf-8", errors="replace")
            except Exception:
                content = data.decode("latin-1")

            return content, truncated


def _stream_reader(stream, buffer: OutputBuffer) -> None:
    """Read from stream and write to buffer.

    Runs in a background thread to avoid blocking.
    """
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            buffer.write(chunk)
    except (OSError, ValueError):
        # Stream closed or error - exit gracefully
        pass


def _get_safe_env(env_override: dict[str, str] | None = None) -> dict[str, str]:
    """Build minimal safe environment for command execution.

    Only passes through safe environment variables to reduce
    information leakage and attack surface.

    Args:
        env_override: Additional env vars to add/override

    Returns:
        Safe environment dictionary
    """
    # Safe vars to inherit from parent environment
    safe_vars = {
        # Path essentials
        "PATH",
        "PATHEXT",  # Windows
        "SYSTEMROOT",  # Windows
        "COMSPEC",  # Windows cmd.exe
        # User context
        "HOME",
        "USERPROFILE",  # Windows
        "USER",
        "USERNAME",  # Windows
        # Temp directories
        "TEMP",
        "TMP",
        "TMPDIR",
        # Locale
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        # Terminal
        "TERM",
        # Common tools
        "EDITOR",
        "VISUAL",
    }

    # Build env from safe vars that exist
    env = {}
    for var in safe_vars:
        value = os.environ.get(var)
        if value is not None:
            env[var] = value

    # Apply overrides
    if env_override:
        env.update(env_override)

    return env


def _kill_process_tree(proc: subprocess.Popen) -> list[str]:
    """Kill process and all its children.

    On Windows, uses taskkill /T /F for tree kill.
    On Unix, sends SIGKILL to process group.

    Returns:
        List of kill methods that were attempted.
    """
    methods_used: list[str] = []

    if sys.platform == "win32":
        # Windows: use taskkill for tree kill
        try:
            _subproc.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=5,
            )
            methods_used.append("taskkill")
        except Exception:
            # Fallback to basic kill
            try:
                proc.kill()
                methods_used.append("proc.kill")
            except Exception:
                pass
    else:
        # Unix: kill process group if available
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            methods_used.append("killpg_SIGKILL")
        except Exception:
            # Fallback to basic kill
            try:
                proc.kill()
                methods_used.append("proc.kill")
            except Exception:
                pass

    return methods_used


_NODE_SHIMS = {"npm": "npm-cli.js", "npx": "npx-cli.js"}


def _windows_node_shim(cmd: list[str], path: str | None) -> list[str]:
    """On Windows, run npm/npx as `node <npm>/bin/npm-cli.js ...`.

    npm and npx ship as .cmd shims, which CreateProcess cannot start by bare name
    ("Command not found") and which would run through cmd.exe, re-parsing the
    model's arguments. Calling node directly is what the shim does, minus cmd.exe.
    """
    if sys.platform != "win32" or not cmd:
        return cmd
    token = cmd[0]
    if "/" in token or "\\" in token:
        return cmd
    name = token.lower().rstrip(" .")
    if name.endswith(".cmd"):
        name = name[:-4]
    script = _NODE_SHIMS.get(name)
    if script is None:
        return cmd
    node = shutil.which("node", path=path)
    if node is None:
        return cmd
    cli = Path(node).parent / "node_modules" / "npm" / "bin" / script
    if not cli.is_file():
        return cmd
    return [node, str(cli), *cmd[1:]]


def run_cmd(
    cmd: list[str],
    workspace_root: Path,
    cwd: str = ".",
    timeout_s: int = 60,
    max_output_bytes: int = 1024 * 1024,
    env_override: dict[str, str] | None = None,
) -> CmdResult:
    """Execute a command with streaming output capture.

    Args:
        cmd: Command and arguments as list
        workspace_root: Workspace root directory
        cwd: Working directory relative to workspace (default ".")
        timeout_s: Timeout in seconds (default 60)
        max_output_bytes: Max bytes to capture per stream (default 1MB)
        env_override: Additional environment variables

    Returns:
        CmdResult with execution results

    Features:
        - Validates cwd is within workspace
        - Scrubs environment to minimal safe set
        - Streams output via background threads (no OOM risk)
        - Handles timeout with graceful then force kill
        - Windows: uses CREATE_NEW_PROCESS_GROUP for tree kill
    """
    start_time = time.monotonic()

    # Validate working directory
    if cwd == ".":
        work_dir = workspace_root.resolve()
    else:
        try:
            work_dir = validate_path(cwd, workspace_root)
        except PathJailError as e:
            return CmdResult(
                success=False,
                error_code=PATH_ESCAPE,
                error_message=str(e),
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

    # Check cwd exists and is directory
    if not work_dir.exists():
        return CmdResult(
            success=False,
            error_code=NOT_FOUND,
            error_message=f"Working directory not found: {cwd}",
            duration_ms=int((time.monotonic() - start_time) * 1000),
        )

    if not work_dir.is_dir():
        return CmdResult(
            success=False,
            error_code=NOT_A_DIRECTORY,
            error_message=f"Not a directory: {cwd}",
            duration_ms=int((time.monotonic() - start_time) * 1000),
        )

    # Build safe environment
    env = _get_safe_env(env_override)

    # Set up output buffers
    stdout_buf = OutputBuffer(max_output_bytes)
    stderr_buf = OutputBuffer(max_output_bytes)

    cmd = _windows_node_shim(cmd, env.get("PATH"))

    # Windowless, in its own group/session, and (Windows) started suspended so it can be
    # placed in a kill-on-close job before it runs any code. See _proctree.
    creationflags, start_new_session = popen_flags()

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(work_dir),
            env=env,
            stdin=subprocess.DEVNULL,  # never share the operator's own stdin with model commands
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
            start_new_session=start_new_session,
        )
    except FileNotFoundError:
        return CmdResult(
            success=False,
            error_code=NOT_FOUND,
            error_message=f"Command not found: {cmd[0]}",
            duration_ms=int((time.monotonic() - start_time) * 1000),
        )
    except (OSError, ValueError, TypeError) as e:
        # ValueError/TypeError: NUL bytes in argv, malformed env values, ...
        return CmdResult(
            success=False,
            error_code=EXECUTION_ERROR,
            error_message=f"{type(e).__name__}: {e}",
            duration_ms=int((time.monotonic() - start_time) * 1000),
        )

    tree = ProcessTree(proc)

    # Start output reader threads
    stdout_thread = threading.Thread(
        target=_stream_reader,
        args=(proc.stdout, stdout_buf),
        daemon=True,
    )
    stderr_thread = threading.Thread(
        target=_stream_reader,
        args=(proc.stderr, stderr_buf),
        daemon=True,
    )
    stdout_thread.start()
    stderr_thread.start()

    # Wait for process with timeout
    timed_out = False
    kill_methods: list[str] = []
    kill_failed = False

    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True

        if sys.platform != "win32":
            # Unix: SIGTERM first and give it a moment to clean up.
            try:
                proc.terminate()
                kill_methods.append("SIGTERM")
                proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass
        # (Windows children have no console, so there is no graceful signal to send.)
        if proc.poll() is None:
            kill_methods.extend(tree.kill_all())
            if not tree.contained or proc.poll() is None:
                kill_methods.extend(_kill_process_tree(proc))
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

        # Check if process is still alive after all kill attempts
        if proc.poll() is None:
            kill_failed = True

    # No process outlives its command: background children (servers, daemons, a
    # grandchild holding our pipe open) are killed here too.
    tree.kill_all()

    # Wait for reader threads to finish
    stdout_thread.join(timeout=2)
    stderr_thread.join(timeout=2)

    # Close streams, but never one whose reader is still blocked in read(): closing it
    # would wait for that read, i.e. for whatever process still holds the pipe.
    for thread, stream in ((stdout_thread, proc.stdout), (stderr_thread, proc.stderr)):
        if not thread.is_alive():
            try:
                stream.close()
            except Exception:
                pass

    # Get output
    stdout, stdout_truncated = stdout_buf.get_content()
    stderr, stderr_truncated = stderr_buf.get_content()

    duration_ms = int((time.monotonic() - start_time) * 1000)

    if kill_failed:
        # Process survived all kill attempts - this is a critical failure
        return CmdResult(
            success=False,
            error_code=KILL_FAILED,
            error_message=f"Process survived kill attempts after timeout ({timeout_s}s). "
                          f"PID {proc.pid} may still be running.",
            exit_code=None,  # Process hasn't exited
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            duration_ms=duration_ms,
            kill_attempted=True,
            kill_methods=kill_methods,
            pid=proc.pid,
        )

    if timed_out:
        return CmdResult(
            success=False,
            error_code=TIMEOUT,
            error_message=f"Command timed out after {timeout_s}s",
            exit_code=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            duration_ms=duration_ms,
        )

    # Check exit code
    success = proc.returncode == 0

    return CmdResult(
        success=success,
        exit_code=proc.returncode,
        stdout=stdout,
        stderr=stderr,
        stdout_truncated=stdout_truncated,
        stderr_truncated=stderr_truncated,
        error_code=COMMAND_FAILED if not success else None,
        error_message=f"Command exited with code {proc.returncode}" if not success else None,
        duration_ms=duration_ms,
    )
