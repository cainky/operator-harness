"""Thin wrapper around Docker CLI for testable argument construction.

All docker interactions go through this module so runner.py stays clean
and argument construction can be unit-tested without a running daemon.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from operator_core import _subproc
from operator_core.tools.command import (
    CANCELLED,
    COMMAND_FAILED,
    EXECUTION_ERROR,
    KILL_FAILED,
    TIMEOUT,
    CmdResult,
    OutputBuffer,
    _stream_reader,
    _wait_for_process,
)

log = logging.getLogger(__name__)
_LEASE_HEARTBEAT_PATH = "/run/operator-harness-lease/heartbeat"
_LEASE_LABEL = "operator-harness.lease"
_MAX_ORPHAN_SCAN = 128
_REMOVE_CONFIRM_TIMEOUT_S = 2.0
_REMOVE_CONFIRM_POLL_S = 0.1
_CONTAINER_WATCHDOG = (
    f'previous=$(cat "{_LEASE_HEARTBEAT_PATH}" 2>/dev/null) || exit 1; '
    'stale=0; '
    'while [ "$stale" -lt 6 ]; do '
    'sleep 1; '
    f'current=$(cat "{_LEASE_HEARTBEAT_PATH}" 2>/dev/null) || exit 0; '
    'if [ "$current" = "$previous" ]; then stale=$((stale + 1)); '
    'else previous="$current"; stale=0; fi; '
    'done; exit 0'
)


def _format_mount_path(host_path: Path) -> str:
    """Format a host path for use in docker -v mount arguments.

    On Windows, Docker Desktop accepts native paths (C:\\Users\\...)
    from subprocess argv. We resolve and normalize to forward slashes
    for consistency and to avoid trailing-backslash escaping issues.

    Args:
        host_path: Host path to format.

    Returns:
        String suitable for the left side of a -v mount argument.
    """
    resolved = str(host_path.resolve())
    if sys.platform == "win32":
        # Normalize to forward slashes for Docker CLI consistency.
        # Docker Desktop for Windows accepts both C:/... and C:\\...
        # but forward slashes avoid edge cases with shell wrappers.
        resolved = resolved.replace("\\", "/")
    return resolved


def _default_user_flag() -> str | None:
    """Determine the --user flag value for the current platform.

    Linux: use caller's UID:GID so workspace file ownership matches.
    Windows: skip (Docker Desktop file ownership is virtual; running
    as a mapped UID causes permission errors on bind mounts).

    Returns:
        "uid:gid" string, or None to skip --user entirely.
    """
    if sys.platform == "win32":
        return None
    try:
        return f"{os.getuid()}:{os.getgid()}"
    except AttributeError:
        # os.getuid() not available (non-POSIX)
        return None


def _validate_image_ref(image: str) -> None:
    """Reject image values that Docker could parse as command-line options."""
    if not isinstance(image, str) or not image or image.startswith("-") or "\x00" in image:
        raise DockerCtlError("Docker image must be a non-empty image reference, not an option")


@dataclass
class ContainerConfig:
    """Configuration for creating a container."""

    image: str = "python:3.11-slim"
    workspace_host: Path = field(default_factory=lambda: Path("."))
    workspace_container: str = "/workspace"
    network: str = "none"
    cpus: str | None = "2"
    memory: str | None = "2g"
    pids_limit: int | None = 512
    readonly_root: bool = True
    allow_root: bool = False
    readonly_workspace: bool = False
    user: str | None = None
    extra_mounts: list[str] = field(default_factory=list)
    lease_id: str | None = None


def build_create_argv(cfg: ContainerConfig, name: str | None = None) -> list[str]:
    """Build argv for 'docker create'.

    Args:
        cfg: Container configuration.

    Returns:
        Complete argv list for subprocess.
    """
    _validate_image_ref(cfg.image)
    mount_src = _format_mount_path(cfg.workspace_host)

    argv = [
        "docker", "create",
        "--rm",
        "--network", cfg.network,
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "-w", cfg.workspace_container,
        "-v", f"{mount_src}:{cfg.workspace_container}" + (":ro" if cfg.readonly_workspace else ""),
    ]

    if name is not None:
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", name):
            raise DockerCtlError("Docker container name is invalid")
        argv += ["--name", name]

    if cfg.lease_id is not None:
        if not re.fullmatch(r"[0-9a-f]{32}", cfg.lease_id):
            raise DockerCtlError("Docker lease claim ID is invalid")
        argv += ["--label", f"{_LEASE_LABEL}={cfg.lease_id}"]

    if cfg.readonly_root:
        argv.append("--read-only")
        # Need a writable /tmp for many tools
        argv += ["--tmpfs", "/tmp:rw,noexec,nosuid,size=64m"]

    if cfg.cpus:
        argv += ["--cpus", cfg.cpus]

    if cfg.memory:
        # Docker otherwise permits swap equal to the RAM limit by default.
        # Match the total memory+swap ceiling to memory to prevent swap pressure.
        argv += ["--memory", cfg.memory, "--memory-swap", cfg.memory]

    if cfg.pids_limit is not None:
        argv += ["--pids-limit", str(cfg.pids_limit)]

    if not cfg.allow_root:
        user_flag = cfg.user or _default_user_flag()
        if user_flag:
            argv += ["--user", user_flag]

    for mount in cfg.extra_mounts:
        argv += ["-v", mount]

    # PID 1 is a lease watchdog. When the harness dies, Docker removes the
    # container after the read-only heartbeat stops changing.
    argv += [cfg.image, "sh", "-c", _CONTAINER_WATCHDOG]

    return argv


def create_container(cfg: ContainerConfig, *, name: str | None = None) -> str:
    """Create a stopped container and return its ID.

    Args:
        cfg: Container configuration.

    Returns:
        Container ID string.

    Raises:
        DockerCtlError: If creation fails.
    """
    argv = build_create_argv(cfg, name)
    log.debug("docker create: %s", " ".join(argv))

    try:
        result = _subproc.run(
            argv,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise DockerCtlError("docker create timed out", may_have_created=True) from exc
    except Exception as exc:
        # Execution or output decoding can fail after the daemon has acted.
        # Reconcile the generated name instead of losing the cleanup handle.
        raise DockerCtlError(
            f"could not run docker create ({type(exc).__name__})", may_have_created=True
        ) from exc

    if result.returncode != 0:
        stderr = result.stderr.strip()
        raise DockerCtlError(f"docker create failed: {stderr}", may_have_created=True)

    container_id = result.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{64}", container_id):
        raise DockerCtlError("docker create returned an invalid container ID", may_have_created=True)

    return container_id


def list_created_lease_containers() -> list[str]:
    """List bounded candidate IDs for stopped containers carrying our lease label."""
    try:
        result = _subproc.run(
            [
                "docker", "ps", "--all", "--no-trunc", "--quiet",
                "--filter", "status=created", "--filter", f"label={_LEASE_LABEL}",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception as exc:
        log.warning("Could not list stopped Docker lease containers: %s", type(exc).__name__)
        return []
    if result.returncode != 0:
        log.warning("Could not list stopped Docker lease containers")
        return []
    raw = result.stdout
    if not isinstance(raw, str) or len(raw) > _MAX_ORPHAN_SCAN * 66:
        log.warning("Docker lease container list exceeded its scan limit")
        return []
    ids = [line.strip().lower() for line in raw.splitlines() if line.strip()]
    if len(ids) > _MAX_ORPHAN_SCAN or any(not re.fullmatch(r"[0-9a-f]{64}", cid) for cid in ids):
        log.warning("Docker lease container list was malformed or exceeded its scan limit")
        return []
    return ids


def inspect_lease_container(container_id: str) -> tuple[str, str, str] | None:
    """Return (name, state, lease ID) only for a well-formed Docker inspect result."""
    if not re.fullmatch(r"[0-9a-f]{64}", container_id):
        return None
    template = f'{{{{.Name}}}}\t{{{{.State.Status}}}}\t{{{{index .Config.Labels "{_LEASE_LABEL}"}}}}'
    try:
        result = _subproc.run(
            ["docker", "inspect", "--type", "container", "--format", template, container_id],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    if result.returncode != 0 or not isinstance(result.stdout, str):
        return None
    parts = result.stdout.strip().split("\t")
    if len(parts) != 3:
        return None
    name, state, lease_id = parts
    name = name.lstrip("/")
    if not name or not state or not re.fullmatch(r"[0-9a-f]{32}", lease_id):
        return None
    return name, state, lease_id


def start_container(container_id: str) -> None:
    """Start a created container.

    Args:
        container_id: Container ID.

    Raises:
        DockerCtlError: If start fails.
    """
    try:
        result = _subproc.run(
            ["docker", "start", container_id],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        raise DockerCtlError("docker start timed out")

    if result.returncode != 0:
        raise DockerCtlError(f"docker start failed: {result.stderr.strip()}")


def ensure_image(image: str) -> None:
    """Pull image if not already present.

    Args:
        image: Docker image name/tag.

    Raises:
        DockerCtlError: If pull fails.
    """
    _validate_image_ref(image)

    def image_command(action: str, timeout: int) -> subprocess.CompletedProcess:
        try:
            return _subproc.run(
                ["docker", *action.split(), image],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
        except FileNotFoundError as exc:
            raise DockerCtlError("docker CLI not found") from exc
        except subprocess.TimeoutExpired as exc:
            raise DockerCtlError(f"docker {action} timed out for {image}") from exc
        except OSError as exc:
            raise DockerCtlError(f"could not run docker {action} ({type(exc).__name__})") from exc

    result = image_command("image inspect", 10)
    if result.returncode == 0:
        return  # Already present

    log.info("Pulling image %s...", image)
    # Registry output is remote-controlled and not needed for the pull decision.
    result = image_command("pull", 300)

    if result.returncode != 0:
        raise DockerCtlError(f"docker pull failed for {image} (exit {result.returncode})")


def build_exec_argv(
    container_id: str,
    cmd: list[str],
    workdir: str = "/workspace",
    env: dict[str, str] | None = None,
) -> list[str]:
    """Build argv for 'docker exec'.

    Args:
        container_id: Container ID.
        cmd: Command and arguments.
        workdir: Working directory inside container.
        env: Environment variables to set.

    Returns:
        Complete argv list for subprocess.
    """
    argv = ["docker", "exec", "-w", workdir]

    if env:
        for key, value in sorted(env.items()):
            argv += ["-e", f"{key}={value}"]

    # Unlike `docker run`, `docker exec` can start with umask 0, which would make every
    # file a command creates in the workspace world-writable on the host.
    argv += [container_id, "sh", "-c", 'umask 022; exec "$@"', "sh", *cmd]
    return argv


def exec_cmd(
    container_id: str,
    cmd: list[str],
    workdir: str = "/workspace",
    env: dict[str, str] | None = None,
    timeout_s: float = 60,
    max_output_bytes: int = 1024 * 1024,
    cancellation_event: threading.Event | None = None,
) -> CmdResult:
    """Execute a command inside a running container.

    Uses the same streaming buffer and timeout semantics as native run_cmd.

    Args:
        container_id: Container ID.
        cmd: Command and arguments.
        workdir: Working directory inside container.
        env: Environment variables to set.
        timeout_s: Timeout in seconds.
        max_output_bytes: Max bytes to capture per stream.
        cancellation_event: Optional event that stops execution and triggers container cleanup.

    Returns:
        CmdResult with execution results.
    """
    start_time = time.monotonic()
    argv = build_exec_argv(container_id, cmd, workdir, env)
    log.debug("docker exec: %s", " ".join(argv))

    # Set up output buffers
    stdout_buf = OutputBuffer(max_output_bytes)
    stderr_buf = OutputBuffer(max_output_bytes)

    try:
        proc = _subproc.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        return CmdResult(
            success=False,
            error_code=EXECUTION_ERROR,
            error_message="docker CLI not found",
            duration_ms=int((time.monotonic() - start_time) * 1000),
        )
    except OSError as e:
        return CmdResult(
            success=False,
            error_code=EXECUTION_ERROR,
            error_message=str(e),
            duration_ms=int((time.monotonic() - start_time) * 1000),
        )

    reader_threads: list[threading.Thread] = []
    try:
        reader_threads = [
            threading.Thread(
                target=_stream_reader, args=(proc.stdout, stdout_buf), daemon=True
            ),
            threading.Thread(
                target=_stream_reader, args=(proc.stderr, stderr_buf), daemon=True
            ),
        ]
        for thread in reader_threads:
            thread.start()
    except Exception as exc:
        # Do not orphan the host-side docker exec client if its output workers
        # cannot be started. DockerRunner's finally block removes the container.
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        for thread in reader_threads:
            if thread.ident is not None:
                thread.join(timeout=2)
        if all(not thread.is_alive() for thread in reader_threads):
            for stream in (proc.stdout, proc.stderr):
                try:
                    stream.close()
                except OSError:
                    pass
        alive = proc.poll() is None
        return CmdResult(
            success=False,
            error_code=KILL_FAILED if alive else EXECUTION_ERROR,
            error_message=(
                "docker exec process survived output setup cleanup"
                if alive else f"docker exec output setup failed: {type(exc).__name__}"
            ),
            exit_code=proc.returncode,
            duration_ms=int((time.monotonic() - start_time) * 1000),
            kill_attempted=True,
            kill_methods=["proc.kill"],
            pid=proc.pid if alive else None,
        )

    stdout_thread, stderr_thread = reader_threads

    # Wait with timeout
    timed_out = False
    cancelled = False
    kill_failed = False
    kill_methods: list[str] = []

    wait_result = _wait_for_process(proc, timeout_s, cancellation_event)
    timed_out = wait_result == "timeout"
    cancelled = wait_result == "cancelled"

    if timed_out or cancelled:

        # Kill the host-side docker exec process.
        # This disconnects the pipe; the process inside the container
        # may still run but gets cleaned up at container destruction.
        # DockerRunner removes this fresh command container in its finally block
        # after exec_cmd returns, stopping any process that survived this CLI.
        try:
            proc.kill()
            kill_methods.append("proc.kill")
        except Exception:
            pass

        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            # Host exec process survived proc.kill - last resort:
            # kill the command container as a last resort; the runner will also
            # confirm its removal before returning control to the caller.
            try:
                _subproc.run(
                    ["docker", "kill", container_id],
                    capture_output=True,
                    timeout=10,
                )
                kill_methods.append("docker_kill")
            except Exception:
                pass

            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

        if proc.poll() is None:
            kill_failed = True

    # Wait for reader threads
    stdout_thread.join(timeout=2)
    stderr_thread.join(timeout=2)

    # Closing a buffered pipe while another thread is blocked reading it can
    # itself block indefinitely. Leave that stream to its daemon reader, and
    # report that command cleanup could not be confirmed.
    stdout_open = stdout_thread.is_alive()
    stderr_open = stderr_thread.is_alive()
    kill_failed |= stdout_open or stderr_open
    for reader_open, stream in ((stdout_open, proc.stdout), (stderr_open, proc.stderr)):
        if not reader_open:
            try:
                stream.close()
            except Exception:
                pass

    stdout, stdout_truncated = stdout_buf.get_content()
    stderr, stderr_truncated = stderr_buf.get_content()
    stdout_truncated |= stdout_open
    stderr_truncated |= stderr_open
    duration_ms = int((time.monotonic() - start_time) * 1000)

    if kill_failed:
        return CmdResult(
            success=False,
            error_code=KILL_FAILED,
            error_message=(
                "Docker exec output cleanup could not be confirmed; output pipes remain open."
                if proc.poll() is not None else
                "Docker exec process survived cancellation kill attempts."
                if cancelled else
                f"Docker exec process survived kill after timeout ({timeout_s}s)."
            ),
            exit_code=None,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            duration_ms=duration_ms,
            kill_attempted=bool(kill_methods),
            kill_methods=kill_methods,
            pid=proc.pid if proc.poll() is None else None,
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
            error_code=CANCELLED,
            error_message="Command cancelled",
            exit_code=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            duration_ms=duration_ms,
            kill_attempted=True,
            kill_methods=kill_methods,
        )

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


def kill_container(container_id: str) -> bool:
    """Kill a container; return whether Docker confirmed the operation."""
    try:
        result = _subproc.run(
            ["docker", "kill", container_id],
            capture_output=True,
            timeout=10,
        )
        if result.returncode == 0:
            return True
        log.warning("Docker could not kill container %s", container_id)
    except Exception:
        log.warning("Failed to kill container %s", container_id)
    return False


def rm_container(container_id: str, *, missing_is_success: bool = True) -> bool:
    """Force-remove a container and report whether it was removed.

    Args:
        container_id: Container ID.
    """
    failure = "Docker rm failed"
    try:
        result = _subproc.run(
            ["docker", "rm", "-f", container_id],
            capture_output=True,
            timeout=10,
        )
        if result.returncode == 0:
            return True
        stderr = result.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        if _container_missing_error(stderr):
            return missing_is_success
        failure = f"Docker could not remove container {container_id}"
    except Exception as exc:
        failure = f"Failed to remove container {container_id}: {type(exc).__name__}"
    # With --rm, the lease watchdog can exit at the same time as this explicit
    # removal. Docker may report "removal in progress" even though the daemon
    # completes removal moments later. For a previously known container, verify
    # its absence before converting that race into a false cleanup failure. Do
    # not do this for an uncertain create: a delayed create could still publish
    # the generated name after an early not-found inspection.
    if missing_is_success and _container_is_absent(container_id):
        return True
    log.warning("%s", failure)
    return False


def _container_missing_error(stderr: object) -> bool:
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    message = str(stderr).lower()
    return "no such container" in message or "no such object" in message


def _container_is_absent(container_id: str) -> bool:
    """Confirm a known container disappeared after a concurrent daemon removal."""
    deadline = time.monotonic() + _REMOVE_CONFIRM_TIMEOUT_S
    while True:
        try:
            result = _subproc.run(
                ["docker", "inspect", "--type", "container", container_id],
                capture_output=True,
                text=True,
                timeout=3,
            )
        except Exception:
            result = None
        if result is not None and result.returncode != 0 and _container_missing_error(result.stderr):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(_REMOVE_CONFIRM_POLL_S, remaining))


class DockerCtlError(Exception):
    """Error in Docker CLI operations."""

    def __init__(self, message: str, *, may_have_created: bool = False) -> None:
        super().__init__(message)
        self.may_have_created = may_have_created
