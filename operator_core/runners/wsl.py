"""WSL runner - executes commands inside Windows Subsystem for Linux."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

from operator_core import _subproc
from operator_core.path_jail import PathJailError, validate_path
from operator_core.runners.detect import default_distro, wsl_available
from operator_core.runners.wslpath import WSLPathError, windows_abs_to_wsl
from operator_core.tools._proctree import ProcessTree, popen_flags
from operator_core.tools.command import (
    COMMAND_FAILED,
    EXECUTION_ERROR,
    KILL_FAILED,
    NOT_A_DIRECTORY,
    NOT_FOUND,
    PATH_ESCAPE,
    TIMEOUT,
    CmdResult,
    OutputBuffer,
    _get_safe_env,
    _stream_reader,
)


class WSLRunnerError(Exception):
    """Error in WSL runner setup or execution."""

    pass


class WSLRunner:
    """Execute commands inside WSL.

    Commands are executed via a helper module that handles cwd and env
    without shell parsing, preserving argv semantics.

    The runner:
    - Validates cwd using Windows-side path jail
    - Translates paths to WSL format
    - Invokes python3 -m operator_core.runners._wsl_exec inside WSL
    - Streams output with same ring buffer semantics as NativeRunner
    - Applies timeout and kill via Windows-side process tree kill
    """

    def __init__(self, distro: str | None = None):
        """Initialize WSL runner.

        Args:
            distro: WSL distribution name, or None for default
        """
        if not wsl_available():
            raise WSLRunnerError("WSL is not available")

        self.distro = distro or default_distro()
        if not self.distro:
            raise WSLRunnerError("No WSL distribution available")

    def run_cmd(
        self,
        cmd: list[str],
        workspace_root: Path,
        cwd: str = ".",
        timeout_s: int = 60,
        max_output_bytes: int = 1024 * 1024,
        env_override: dict[str, str] | None = None,
    ) -> CmdResult:
        """Execute a command in WSL with streaming output capture.

        Args:
            cmd: Command and arguments as list
            workspace_root: Workspace root directory (Windows path)
            cwd: Working directory relative to workspace (default ".")
            timeout_s: Timeout in seconds (default 60)
            max_output_bytes: Max bytes to capture per stream (default 1MB)
            env_override: Additional environment variables

        Returns:
            CmdResult with execution results
        """
        start_time = time.monotonic()

        # Resolve the workspace root through the jail first. Use that canonical
        # root for CWD validation and WSL translation so later replacement of
        # the caller's lexical path cannot redirect the working directory.
        try:
            validated_root = validate_path(".", workspace_root)
            work_dir = validate_path(cwd, validated_root)
        except PathJailError as e:
            return CmdResult(
                success=False,
                error_code=PATH_ESCAPE,
                error_message=str(e),
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

        # Check cwd exists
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

        # Translate paths to WSL
        try:
            windows_abs_to_wsl(str(validated_root), self.distro)  # validate
            cwd_wsl = windows_abs_to_wsl(str(work_dir), self.distro)
        except WSLPathError as e:
            return CmdResult(
                success=False,
                error_code=EXECUTION_ERROR,
                error_message=f"Path translation failed: {e}",
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

        # Build environment for WSL (pass through user overrides)
        payload_env = {}
        if env_override:
            payload_env.update(env_override)

        # Build payload for helper
        payload = {
            "argv": cmd,
            "cwd": cwd_wsl,
            "env": payload_env if payload_env else None,
        }
        payload_json = json.dumps(payload)

        # Get path to the helper script
        # We run it directly instead of as a module to avoid importing operator_core
        import operator_core.runners._wsl_exec as helper_module
        helper_path_win = Path(helper_module.__file__).resolve()
        helper_path_wsl = windows_abs_to_wsl(str(helper_path_win), self.distro)

        # Build WSL command - run the helper script directly
        wsl_cmd = ["wsl.exe"]
        if self.distro:
            wsl_cmd += ["-d", self.distro]
        wsl_cmd += ["--", "python3", helper_path_wsl]

        # Set up output buffers
        stdout_buf = OutputBuffer(max_output_bytes)
        stderr_buf = OutputBuffer(max_output_bytes)

        # Launch WSL process. The scrubbed env has no WSLENV, so nothing from the
        # operator's environment (tokens forwarded via WSLENV) crosses into Linux.
        creationflags, _ = popen_flags()
        try:
            proc = subprocess.Popen(
                wsl_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_get_safe_env(),
                creationflags=creationflags,
            )
        except FileNotFoundError:
            return CmdResult(
                success=False,
                error_code=NOT_FOUND,
                error_message="wsl.exe not found",
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )
        except OSError as e:
            return CmdResult(
                success=False,
                error_code=EXECUTION_ERROR,
                error_message=str(e),
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

        tree = ProcessTree(proc)

        # Send payload to stdin
        try:
            proc.stdin.write(payload_json.encode("utf-8"))
            proc.stdin.close()
        except Exception:
            pass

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

        # Wait with timeout
        timed_out = False
        kill_methods: list[str] = []
        kill_failed = False

        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True

            kill_methods.extend(tree.kill_all())
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                # Force kill via taskkill
                try:
                    _subproc.run(
                        ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                        capture_output=True,
                        timeout=5,
                    )
                    kill_methods.append("taskkill")
                except Exception:
                    try:
                        proc.kill()
                        kill_methods.append("proc.kill")
                    except Exception:
                        pass

                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass

            # Check if still alive
            if proc.poll() is None:
                kill_failed = True

        tree.kill_all()

        # Wait for reader threads
        stdout_thread.join(timeout=2)
        stderr_thread.join(timeout=2)

        # Never close a pipe whose reader is still blocked on it (see tools/command.py).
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
            return CmdResult(
                success=False,
                error_code=KILL_FAILED,
                error_message=f"Process survived kill attempts after timeout ({timeout_s}s). "
                f"PID {proc.pid} may still be running.",
                exit_code=None,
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

        # Check for WSL helper errors
        if proc.returncode == 98:
            return CmdResult(
                success=False,
                error_code=NOT_FOUND,
                error_message=f"WSL cwd error: {stderr.strip()}",
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
                duration_ms=duration_ms,
            )

        if proc.returncode == 127:
            return CmdResult(
                success=False,
                error_code=NOT_FOUND,
                error_message=f"Command not found in WSL: {cmd[0]}",
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
                duration_ms=duration_ms,
            )

        if proc.returncode == 99:
            return CmdResult(
                success=False,
                error_code=EXECUTION_ERROR,
                error_message=f"WSL execution error: {stderr.strip()}",
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
                duration_ms=duration_ms,
            )

        # Normal completion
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

    def close(self) -> None:
        """No-op for WSL runner."""
