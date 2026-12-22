"""WSL runner - executes commands inside Windows Subsystem for Linux."""

from __future__ import annotations

import json
import queue
import secrets
import subprocess
import threading
import time
from pathlib import Path

from operator_core import _subproc
from operator_core.path_jail import validate_path
from operator_core.runners._lifecycle import _RunnerLifecycle
from operator_core.runners.detect import default_distro, wsl_available
from operator_core.runners.wslpath import WSLPathError, windows_abs_to_wsl
from operator_core.tools._proctree import ProcessTree, popen_flags
from operator_core.tools.command import (
    CANCELLED,
    COMMAND_FAILED,
    EXECUTION_ERROR,
    KILL_FAILED,
    NOT_FOUND,
    TIMEOUT,
    CmdResult,
    OutputBuffer,
    _abort_started_process,
    _get_safe_env,
    _pre_start_result,
    _stream_reader,
    _validate_working_directory,
    _wait_for_process,
)


def _write_payload_with_deadline(
    proc: subprocess.Popen[bytes],
    payload: bytes,
    deadline: float,
    cancellation_event: threading.Event,
) -> tuple[str, threading.Thread | None]:
    """Write WSL input without letting a full pipe bypass timeout/cancellation."""
    assert proc.stdin is not None
    if cancellation_event.is_set():
        return "cancelled", None
    if time.monotonic() >= deadline:
        return "timeout", None
    completed: queue.Queue[Exception | str | None] = queue.Queue(maxsize=1)

    def write() -> None:
        if cancellation_event.is_set():
            completed.put_nowait("cancelled")
            return
        if time.monotonic() >= deadline:
            completed.put_nowait("timeout")
            return
        try:
            # Newline frames the payload while keeping stdin open for a later
            # cancellation command from the Windows-side runner.
            proc.stdin.write(payload + b"\n")
            proc.stdin.flush()
        except Exception as exc:
            completed.put_nowait(exc)
        else:
            completed.put_nowait(None)

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    while True:
        try:
            result = completed.get_nowait()
        except queue.Empty:
            if cancellation_event.is_set():
                return "cancelled", writer
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "timeout", writer
            try:
                result = completed.get(timeout=min(remaining, 0.05))
            except queue.Empty:
                continue
        if isinstance(result, str):
            return result, writer
        if result is not None:
            raise RuntimeError("could not send WSL command payload") from result
        return "sent", writer


def _extract_helper_receipt(stdout: bytes, token: str) -> tuple[bytes, bool, str | None]:
    """Remove the unguessable helper receipt and return its cleanup status."""
    prefix = f"\x1eOH_RESULT:{token}:".encode("ascii")
    start = stdout.rfind(prefix)
    if start < 0:
        return stdout, False, None
    end = stdout.find(b"\x1f", start + len(prefix))
    if end < 0:
        return stdout, False, None
    parts = stdout[start + len(prefix):end].split(b":")
    if len(parts) != 2 or parts[0] not in {b"0", b"1"} or parts[1] not in {
        b"child", b"cwd", b"not_found", b"execution",
    }:
        return stdout, False, None
    after = end + 1
    if after < len(stdout) and stdout[after:after + 1] == b"\n":
        after += 1
    return stdout[:start] + stdout[after:], parts[0] == b"1", parts[1].decode("ascii")


class WSLRunnerError(Exception):
    """Error in WSL runner setup or execution."""

    pass


class WSLRunner(_RunnerLifecycle):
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
        super().__init__()

    def run_cmd(
        self,
        cmd: list[str],
        workspace_root: Path,
        cwd: str = ".",
        timeout_s: float = 60,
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
        if not self._begin_command():
            return CmdResult(success=False, error_code=CANCELLED, error_message="Runner is closed")
        result = None
        try:
            result = self._run_cmd(
                cmd=cmd,
                workspace_root=workspace_root,
                cwd=cwd,
                timeout_s=timeout_s,
                max_output_bytes=max_output_bytes,
                env_override=env_override,
            )
            return result
        finally:
            self._end_command(result)

    def _run_cmd(
        self,
        cmd: list[str],
        workspace_root: Path,
        cwd: str = ".",
        timeout_s: float = 60,
        max_output_bytes: int = 1024 * 1024,
        env_override: dict[str, str] | None = None,
    ) -> CmdResult:
        start_time = time.monotonic()
        command_deadline = start_time + timeout_s

        early_result = _pre_start_result(start_time, command_deadline, self._cancel_event, "WSL")
        if early_result is not None:
            return early_result

        # Use the same canonical root for validation and path translation.
        validated_root, work_dir, path_error = _validate_working_directory(
            cwd, workspace_root, start_time, validate=validate_path, canonicalize_root=True,
        )
        if path_error is not None:
            return path_error
        assert work_dir is not None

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
            "result_token": secrets.token_hex(32),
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
        # Reserve space for the private receipt in addition to user output.
        stdout_buf = OutputBuffer(max_output_bytes + 128)
        stderr_buf = OutputBuffer(max_output_bytes)

        # Launch WSL process. The scrubbed env has no WSLENV, so nothing from the
        # operator's environment (tokens forwarded via WSLENV) crosses into Linux.
        creationflags, _ = popen_flags()
        early_result = _pre_start_result(start_time, command_deadline, self._cancel_event, "WSL")
        if early_result is not None:
            return early_result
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

        tree = None
        reader_threads: list[threading.Thread] = []
        writer_thread: threading.Thread | None = None
        send_result = "sent"
        payload_may_have_started = False
        try:
            tree = ProcessTree(proc)

            # A large payload or a WSL startup failure can fill stdin before the
            # helper reads it. Keep this write under the same timeout/cancellation
            # boundary as command execution.
            payload_may_have_started = True
            send_result, writer_thread = _write_payload_with_deadline(
                proc,
                payload_json.encode("utf-8"),
                command_deadline,
                self._cancel_event,
            )
            payload_may_have_started = send_result == "sent" or writer_thread is not None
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
                proc, tree, [*reader_threads, *([writer_thread] if writer_thread else [])]
            )
            stdout, stdout_truncated = stdout_buf.get_content()
            stderr, stderr_truncated = stderr_buf.get_content()
            return CmdResult(
                success=False,
                error_code=(KILL_FAILED if process_alive or not cleanup_confirmed
                            or payload_may_have_started else EXECUTION_ERROR),
                error_message=(
                    f"WSL process survived startup cleanup after {type(exc).__name__}; "
                    f"PID {proc.pid} may still be running"
                    if process_alive else
                    f"Could not confirm WSL process-tree cleanup after {type(exc).__name__}; "
                    f"descendants of PID {proc.pid} may still be running"
                    if not cleanup_confirmed or payload_may_have_started else
                    f"WSL process supervision setup failed: {type(exc).__name__}"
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

        # Wait with timeout
        wait_result = (
            send_result
            if send_result in {"timeout", "cancelled"}
            else _wait_for_process(
                proc, max(0, command_deadline - time.monotonic()), self._cancel_event
            )
        )
        timed_out = wait_result == "timeout"
        cancelled = wait_result == "cancelled"
        kill_methods: list[str] = []
        kill_failed = False
        forced_windows_kill = False
        helper_receipt_missing = False

        if timed_out or cancelled:
            # Ask the in-distro helper to kill its Linux process group first.
            # The Windows Job Object only owns wsl.exe, not Linux PIDs.
            if send_result == "sent" and proc.stdin is not None:
                try:
                    proc.stdin.write(b"CANCEL\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                    kill_methods.append("wsl_cancel")
                except Exception:
                    kill_failed = True

                if proc.poll() is None:
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        pass

            # Fall back to Windows-side termination if the helper did not exit.
            if proc.poll() is None:
                forced_windows_kill = True
                kill_methods.extend(tree.kill_all())
                try:
                    _subproc.run(
                        ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                        capture_output=True,
                        timeout=5,
                    )
                    kill_methods.append("taskkill")
                except subprocess.TimeoutExpired:
                    pass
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
        if not tree.cleanup_confirmed:
            kill_failed = True
        if forced_windows_kill and payload_may_have_started:
            # The helper never acknowledged Linux group cleanup; Windows job
            # accounting cannot substitute for that confirmation.
            kill_failed = True
        # Wait for reader threads
        if writer_thread is not None:
            writer_thread.join(timeout=2)
            if writer_thread.is_alive():
                kill_failed = True
        stdout_thread.join(timeout=2)
        stderr_thread.join(timeout=2)
        if stdout_thread.is_alive() or stderr_thread.is_alive():
            kill_failed = True

        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass

        # Never close a pipe whose reader is still blocked on it (see tools/command.py).
        for thread, stream in ((stdout_thread, proc.stdout), (stderr_thread, proc.stderr)):
            if not thread.is_alive():
                try:
                    stream.close()
                except Exception:
                    pass

        # Get output
        stdout_bytes, stdout_truncated = stdout_buf.get_bytes()
        stderr, stderr_truncated = stderr_buf.get_content()
        stdout_bytes, helper_cleanup_confirmed, helper_outcome = _extract_helper_receipt(
            stdout_bytes, payload["result_token"]
        )
        if len(stdout_bytes) > max_output_bytes:
            stdout_truncated = True
            stdout_bytes = stdout_bytes[-max_output_bytes:] if max_output_bytes else b""
        stdout = stdout_bytes.decode("utf-8", errors="replace")
        if payload_may_have_started and not helper_cleanup_confirmed:
            # No receipt means the Linux supervisor exited or was killed before
            # it could attest descendant cleanup.
            kill_failed = True
            helper_receipt_missing = True

        duration_ms = int((time.monotonic() - start_time) * 1000)

        if kill_failed:
            return CmdResult(
                success=False,
                error_code=KILL_FAILED,
                error_message=(
                    f"Process survived kill attempts after timeout ({timeout_s}s). PID {proc.pid} may still be running."
                    if proc.poll() is None else
                    "WSL helper exited without its cleanup receipt; Linux processes may still be running."
                    if helper_receipt_missing else
                    f"Could not confirm process-tree cleanup; descendants of PID {proc.pid} may still be running."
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
                    f"Could not confirm process-tree cleanup; descendants of PID {proc.pid} may still be running."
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

        # Helper failures are identified by the receipt, not the exit code:
        # a child process may legitimately return the same numeric code.
        if helper_outcome != "child" and helper_outcome is not None:
            if helper_outcome == "not_found":
                error_code, error_message = NOT_FOUND, f"Command not found in WSL: {cmd[0]}"
            elif helper_outcome == "cwd":
                error_code, error_message = NOT_FOUND, f"WSL cwd error: {stderr.strip()}"
            else:
                error_code, error_message = EXECUTION_ERROR, f"WSL execution error: {stderr.strip()}"
            return CmdResult(
                success=False, error_code=error_code, error_message=error_message,
                exit_code=proc.returncode, stdout=stdout, stderr=stderr,
                stdout_truncated=stdout_truncated, stderr_truncated=stderr_truncated,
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

    def close(self) -> bool:
        """Cancel active commands and wait for their process-tree cleanup."""
        return self._close_commands()
