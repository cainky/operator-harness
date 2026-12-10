"""Thin wrapper around Docker CLI for testable argument construction.

All docker interactions go through this module so runner.py stays clean
and argument construction can be unit-tested without a running daemon.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

from operator_core import _subproc
from operator_core.tools.command import (
    COMMAND_FAILED,
    EXECUTION_ERROR,
    KILL_FAILED,
    TIMEOUT,
    CmdResult,
    OutputBuffer,
    _stream_reader,
)

log = logging.getLogger(__name__)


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


@dataclass
class ContainerConfig:
    """Configuration for creating a container."""

    image: str = "python:3.11-slim"
    workspace_host: Path = field(default_factory=lambda: Path("."))
    workspace_container: str = "/workspace"
    network: str = "none"
    cpus: str | None = None
    memory: str | None = None
    pids_limit: int | None = None
    readonly_root: bool = True
    allow_root: bool = False
    extra_mounts: list[str] = field(default_factory=list)


def build_create_argv(cfg: ContainerConfig) -> list[str]:
    """Build argv for 'docker create'.

    Args:
        cfg: Container configuration.

    Returns:
        Complete argv list for subprocess.
    """
    mount_src = _format_mount_path(cfg.workspace_host)

    argv = [
        "docker", "create",
        "--network", cfg.network,
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "-w", cfg.workspace_container,
        "-v", f"{mount_src}:{cfg.workspace_container}",
    ]

    if cfg.readonly_root:
        argv.append("--read-only")
        # Need a writable /tmp for many tools
        argv += ["--tmpfs", "/tmp:rw,noexec,nosuid,size=64m"]

    if cfg.cpus:
        argv += ["--cpus", cfg.cpus]

    if cfg.memory:
        argv += ["--memory", cfg.memory]

    if cfg.pids_limit is not None:
        argv += ["--pids-limit", str(cfg.pids_limit)]

    if not cfg.allow_root:
        user_flag = _default_user_flag()
        if user_flag:
            argv += ["--user", user_flag]

    for mount in cfg.extra_mounts:
        argv += ["-v", mount]

    # Entrypoint that keeps the container alive for exec
    argv += [cfg.image, "sleep", "infinity"]

    return argv


def create_container(cfg: ContainerConfig) -> str:
    """Create a stopped container and return its ID.

    Args:
        cfg: Container configuration.

    Returns:
        Container ID string.

    Raises:
        DockerCtlError: If creation fails.
    """
    argv = build_create_argv(cfg)
    log.debug("docker create: %s", " ".join(argv))

    try:
        result = _subproc.run(
            argv,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except FileNotFoundError:
        raise DockerCtlError("docker CLI not found")
    except subprocess.TimeoutExpired:
        raise DockerCtlError("docker create timed out")

    if result.returncode != 0:
        stderr = result.stderr.strip()
        raise DockerCtlError(f"docker create failed: {stderr}")

    container_id = result.stdout.strip()
    if not container_id:
        raise DockerCtlError("docker create returned empty container ID")

    return container_id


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
    # Check if image exists locally
    result = _subproc.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        timeout=10,
    )
    if result.returncode == 0:
        return  # Already present

    log.info("Pulling image %s...", image)
    try:
        result = _subproc.run(
            ["docker", "pull", image],
            capture_output=True,
            text=True,
            timeout=300,  # 5 min for large images
        )
    except subprocess.TimeoutExpired:
        raise DockerCtlError(f"docker pull timed out for {image}")

    if result.returncode != 0:
        raise DockerCtlError(f"docker pull failed: {result.stderr.strip()}")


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

    argv.append(container_id)
    argv.extend(cmd)

    return argv


def exec_cmd(
    container_id: str,
    cmd: list[str],
    workdir: str = "/workspace",
    env: dict[str, str] | None = None,
    timeout_s: int = 60,
    max_output_bytes: int = 1024 * 1024,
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

    Returns:
        CmdResult with execution results.
    """
    import time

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

    # Start output reader threads
    stdout_thread = threading.Thread(
        target=_stream_reader, args=(proc.stdout, stdout_buf), daemon=True
    )
    stderr_thread = threading.Thread(
        target=_stream_reader, args=(proc.stderr, stderr_buf), daemon=True
    )
    stdout_thread.start()
    stderr_thread.start()

    # Wait with timeout
    timed_out = False
    kill_failed = False
    kill_methods: list[str] = []

    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True

        # Kill the host-side docker exec process.
        # This disconnects the pipe; the process inside the container
        # may still run but gets cleaned up at container destruction.
        # We do NOT docker-kill the container here because that would
        # destroy container-per-run reuse.
        try:
            proc.kill()
            kill_methods.append("proc.kill")
        except Exception:
            pass

        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            # Host exec process survived proc.kill - last resort:
            # kill the container itself (sacrifices reuse).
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

    # Close streams
    for stream in (proc.stdout, proc.stderr):
        try:
            stream.close()
        except Exception:
            pass

    stdout, stdout_truncated = stdout_buf.get_content()
    stderr, stderr_truncated = stderr_buf.get_content()
    duration_ms = int((time.monotonic() - start_time) * 1000)

    if kill_failed:
        return CmdResult(
            success=False,
            error_code=KILL_FAILED,
            error_message=f"Container process survived kill after timeout ({timeout_s}s).",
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


def container_running(container_id: str) -> bool:
    """Check if a container is still running.

    Args:
        container_id: Container ID.

    Returns:
        True if container exists and is running.
    """
    try:
        result = _subproc.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", container_id],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.returncode == 0 and result.stdout.strip() == "true"
    except Exception:
        return False


def kill_container(container_id: str) -> None:
    """Kill a container (best-effort).

    Args:
        container_id: Container ID.
    """
    try:
        _subproc.run(
            ["docker", "kill", container_id],
            capture_output=True,
            timeout=10,
        )
    except Exception:
        log.warning("Failed to kill container %s", container_id)


def rm_container(container_id: str) -> None:
    """Remove a container (best-effort, force).

    Args:
        container_id: Container ID.
    """
    try:
        _subproc.run(
            ["docker", "rm", "-f", container_id],
            capture_output=True,
            timeout=10,
        )
    except Exception:
        log.warning("Failed to remove container %s", container_id)


class DockerCtlError(Exception):
    """Error in Docker CLI operations."""
