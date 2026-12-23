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
from collections.abc import Callable
from pathlib import Path

from pydantic import StrictBool, StrictInt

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
CANCELLED = "CANCELLED"


class CmdResult(ToolResult):
    """Result of command execution."""

    success: StrictBool
    exit_code: StrictInt | None = None
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    duration_ms: int = 0
    # Kill failure metadata (only set when error_code == KILL_FAILED)
    kill_attempted: bool = False
    kill_methods: list[str] | None = None
    pid: int | None = None


def _validate_working_directory(
    cwd: str, workspace_root: Path, start_time: float, *,
    validate: Callable[[str, Path], Path], canonicalize_root: bool = False,
) -> tuple[Path, Path | None, CmdResult | None]:
    """Resolve a command's working directory and report common path errors."""
    try:
        root = validate(".", workspace_root) if canonicalize_root else workspace_root
        work_dir = validate(cwd, root)
    except PathJailError as exc:
        error_code, message = PATH_ESCAPE, str(exc)
    else:
        if not work_dir.exists():
            error_code, message = NOT_FOUND, f"Working directory not found: {cwd}"
        elif not work_dir.is_dir():
            error_code, message = NOT_A_DIRECTORY, f"Not a directory: {cwd}"
        else:
            return root, work_dir, None
    return workspace_root, None, CmdResult(
        success=False, error_code=error_code, error_message=message,
        duration_ms=int((time.monotonic() - start_time) * 1000),
    )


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

    def get_bytes(self) -> tuple[bytes, bool]:
        """Return captured bytes and whether earlier output was discarded."""
        with self._lock:
            return b"".join(self._buffer), self._discarded_bytes > 0

    def get_content(self) -> tuple[str, bool]:
        """Decode captured output, replacing invalid UTF-8."""
        data, truncated = self.get_bytes()
        return data.decode("utf-8", errors="replace"), truncated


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

    # npm 6 and earlier can require an arbitrary `onload-script` from project or
    # user npmrc files before executing any subcommand. npm config environment values
    # take precedence over those files, so keep that legacy startup hook disabled.
    # Remove case variants first: POSIX npm treats the key case-insensitively too, and
    # both spellings could otherwise coexist in the child environment.
    for key in tuple(env):
        if key.casefold() == "npm_config_onload_script":
            del env[key]
    env["NPM_CONFIG_ONLOAD_SCRIPT"] = "false"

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


def _abort_started_process(
    proc: subprocess.Popen,
    tree: ProcessTree | None,
    reader_threads: list[threading.Thread],
) -> tuple[bool, bool, list[str]]:
    """Best-effort teardown when process supervision setup fails after Popen."""
    methods: list[str] = []
    cleanup_confirmed = True
    if tree is not None:
        try:
            methods.extend(tree.kill_all())
            cleanup_confirmed = tree.cleanup_confirmed
        except Exception:
            cleanup_confirmed = False
    if proc.poll() is None:
        try:
            methods.extend(_kill_process_tree(proc))
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.kill()
                methods.append("proc.kill")
            except Exception:
                pass
        try:
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass

    for thread in reader_threads:
        try:
            if thread.ident is not None:
                thread.join(timeout=2)
        except RuntimeError:
            pass  # The thread failed to start.
    readers_closed = all(not thread.is_alive() for thread in reader_threads)
    if readers_closed:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass
    process_alive = proc.poll() is None
    return process_alive, cleanup_confirmed and not process_alive and readers_closed, methods


def _wait_for_process(
    proc: subprocess.Popen,
    timeout_s: float,
    cancellation_event: threading.Event | None = None,
) -> str:
    """Wait for process exit, timeout, or run cancellation without blocking the loop."""
    deadline = time.monotonic() + timeout_s
    while True:
        if cancellation_event is not None and cancellation_event.is_set():
            return "cancelled"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "timeout"
        try:
            proc.wait(timeout=min(remaining, 0.05))
            return "exited"
        except subprocess.TimeoutExpired:
            continue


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
    # Not shutil.which: before Python 3.12 it tries the current directory first.
    node = _windows_path_executable(["node"], path)[0]
    if node == "node":
        return cmd
    cli = Path(node).parent / "node_modules" / "npm" / "bin" / script
    if not cli.is_file():
        return cmd
    return [node, str(cli), *cmd[1:]]


def _pre_start_result(
    start_time: float, deadline: float, cancellation_event: threading.Event | None, target: str,
) -> CmdResult | None:
    if cancellation_event is not None and cancellation_event.is_set():
        code, message = CANCELLED, f"Command cancelled before {target} start"
    elif time.monotonic() >= deadline:
        code, message = TIMEOUT, f"Command timed out before {target} start"
    else:
        return None
    return CmdResult(success=False, error_code=code, error_message=message,
                     duration_ms=int((time.monotonic() - start_time) * 1000))


def _path_folders(path: str | None) -> list[str]:
    """Absolute PATH folders in order; relative ones depend on the current directory."""
    entries = (os.environ.get("PATH", "") if path is None else path).split(os.pathsep)
    folders = (entry.strip().strip('"') for entry in entries)
    return [folder for folder in folders if os.path.isabs(folder)]


def _is_bare_name(name: object) -> bool:
    return isinstance(name, str) and bool(name) and not any(separator in name for separator in "\\/:")


def _batch_shim_error(cmd: list[str], path: str | None) -> str | None:
    """Explain a bare name that PATH maps only to a batch file (pyenv-win, yarn, ...).

    Starting it anyway would run a different program: for `python`, the interpreter
    this package is installed in, without the project's packages.
    """
    if sys.platform != "win32" or not cmd or not _is_bare_name(cmd[0]) or os.path.splitext(cmd[0])[1]:
        return None
    for folder in _path_folders(path):
        for suffix in (".bat", ".cmd"):
            shim = os.path.join(folder, cmd[0] + suffix)
            if os.path.isfile(shim):
                return (f"{cmd[0]} on PATH is the batch file {shim}. Batch files are not started by bare name "
                        "because cmd.exe re-parses their arguments. Put a real executable first on PATH, "
                        "for example by activating the project's virtual environment")
    return None


def command_problem(cmd: list[str]) -> str | None:
    """Why a native command could not start, judged by its program name alone."""
    if not cmd or not _is_bare_name(cmd[0]):
        return None
    if sys.platform != "win32":
        return None if shutil.which(cmd[0]) else f"{cmd[0]} was not found on PATH"
    resolved = _windows_path_executable(_windows_node_shim(cmd, None), None)
    if not _is_bare_name(resolved[0]) or os.path.splitext(cmd[0])[1].lower() in (".bat", ".cmd"):
        return None
    return _batch_shim_error(cmd, None) or f"{cmd[0]} was not found on PATH"


def _windows_path_executable(cmd: list[str], path: str | None) -> list[str]:
    """Resolve a bare program name in PATH order, as the user's shell would.

    CreateProcess looks in the folder of the running program before PATH, so `python`
    would mean the interpreter this package is installed in, not the project's.
    Only .exe and .com files count: a .bat or .cmd shim runs through cmd.exe, which
    re-parses the arguments. Unresolved names keep the CreateProcess behavior.
    """
    if sys.platform != "win32" or not cmd or not _is_bare_name(cmd[0]):
        return cmd
    name = cmd[0]
    suffix = os.path.splitext(name)[1].lower()
    if suffix in (".bat", ".cmd"):
        return cmd
    file_name = name if suffix in (".exe", ".com") else f"{name}.exe"
    for folder in _path_folders(path):
        # WindowsApps can hold a placeholder that only opens the Microsoft Store.
        if folder.rstrip("\\/").lower().endswith("\\windowsapps"):
            continue
        candidate = os.path.join(folder, file_name)
        if os.path.isfile(candidate):
            return [candidate, *cmd[1:]]
    return cmd


def run_cmd(
    cmd: list[str],
    workspace_root: Path,
    cwd: str = ".",
    timeout_s: float = 60,
    max_output_bytes: int = 1024 * 1024,
    env_override: dict[str, str] | None = None,
    cancellation_event: threading.Event | None = None,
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
    deadline = start_time + timeout_s

    early_result = _pre_start_result(start_time, deadline, cancellation_event, "process")
    if early_result is not None:
        return early_result

    _, work_dir, path_error = _validate_working_directory(
        cwd, workspace_root, start_time, validate=validate_path,
    )
    if path_error is not None:
        return path_error
    assert work_dir is not None

    # Build safe environment
    env = _get_safe_env(env_override)

    # Set up output buffers
    stdout_buf = OutputBuffer(max_output_bytes)
    stderr_buf = OutputBuffer(max_output_bytes)

    cmd = _windows_path_executable(_windows_node_shim(cmd, env.get("PATH")), env.get("PATH"))
    shim_error = _batch_shim_error(cmd, env.get("PATH"))
    if shim_error is not None:
        return CmdResult(success=False, error_code=NOT_FOUND, error_message=shim_error)

    # Windowless, in its own group/session, and (Windows) started suspended so it can be
    # placed in a kill-on-close job before it runs any code. See _proctree.
    creationflags, start_new_session = popen_flags()

    early_result = _pre_start_result(start_time, deadline, cancellation_event, "process")
    if early_result is not None:
        return early_result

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

    tree = None
    reader_threads: list[threading.Thread] = []
    try:
        tree = ProcessTree(proc)

        # Start output reader threads
        reader_threads = [
            threading.Thread(
                target=_stream_reader,
                args=(proc.stdout, stdout_buf),
                daemon=True,
            ),
            threading.Thread(
                target=_stream_reader,
                args=(proc.stderr, stderr_buf),
                daemon=True,
            ),
        ]
        for thread in reader_threads:
            thread.start()
    except Exception as exc:
        process_alive, cleanup_confirmed, kill_methods = _abort_started_process(
            proc, tree, reader_threads
        )
        stdout, stdout_truncated = stdout_buf.get_content()
        stderr, stderr_truncated = stderr_buf.get_content()
        return CmdResult(
            success=False,
            error_code=KILL_FAILED if process_alive or not cleanup_confirmed else EXECUTION_ERROR,
            error_message=(
                f"Process survived startup cleanup after {type(exc).__name__}; PID {proc.pid} may still be running"
                if process_alive else
                f"Could not confirm process-tree/output cleanup after {type(exc).__name__}; "
                f"descendants of PID {proc.pid} may still be running"
                if not cleanup_confirmed else f"Process supervision setup failed: {type(exc).__name__}"
            ),
            exit_code=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            duration_ms=int((time.monotonic() - start_time) * 1000),
            kill_attempted=True,
            kill_methods=kill_methods,
            pid=proc.pid if process_alive or not cleanup_confirmed else None,
        )

    assert tree is not None
    stdout_thread, stderr_thread = reader_threads

    # Wait for process with timeout
    wait_result = _wait_for_process(proc, max(0.0, deadline - time.monotonic()), cancellation_event)
    timed_out = wait_result == "timeout"
    cancelled = wait_result == "cancelled"
    kill_methods: list[str] = []
    kill_failed = False

    if timed_out or cancelled:
        if sys.platform != "win32":
            # Unix timeouts get a brief graceful shutdown; cancellation is immediate.
            if timed_out:
                try:
                    proc.terminate()
                    kill_methods.append("SIGTERM")
                    proc.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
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
    if sys.platform == "win32" and not tree.cleanup_confirmed:
        kill_failed = True

    # Wait for reader threads to finish
    stdout_thread.join(timeout=2)
    stderr_thread.join(timeout=2)

    # A descendant can escape the POSIX process group with setsid() while keeping
    # an inherited output pipe open. The direct child and original group are gone,
    # but a live reader means command-owned output handles have not reached EOF.
    if stdout_thread.is_alive() or stderr_thread.is_alive():
        kill_failed = True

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
        # Either the command process or its Windows job survived cleanup. This is
        # critical even when the direct child exited successfully.
        return CmdResult(
            success=False,
            error_code=KILL_FAILED,
            error_message=(
                f"Process survived kill attempts after timeout ({timeout_s}s). PID {proc.pid} may still be running."
                if proc.poll() is None else
                f"Could not confirm process-tree cleanup: output cleanup also remains unconfirmed; "
                f"descendants of PID {proc.pid} may still be running."
            ),
            exit_code=proc.returncode,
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

    if cancelled:
        return CmdResult(
            success=False,
            error_code=KILL_FAILED if kill_failed else CANCELLED,
            error_message=(
                f"Process survived cancellation kill attempts. PID {proc.pid} may still be running."
                if kill_failed else "Command cancelled"
            ),
            exit_code=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            duration_ms=duration_ms,
            kill_attempted=True,
            kill_methods=kill_methods,
            pid=proc.pid if kill_failed else None,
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
