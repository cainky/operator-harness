"""Docker runner - executes commands inside ephemeral containers."""

from __future__ import annotations

import logging
import time
from pathlib import Path, PurePosixPath

from operator_core.path_jail import PathJailError, validate_path
from operator_core.runners.docker.ctl import (
    ContainerConfig,
    DockerCtlError,
    container_running,
    create_container,
    ensure_image,
    exec_cmd,
    kill_container,
    rm_container,
    start_container,
)
from operator_core.runners.docker.detect import docker_available
from operator_core.tools.command import (
    EXECUTION_ERROR,
    KILL_FAILED,
    NOT_A_DIRECTORY,
    NOT_FOUND,
    PATH_ESCAPE,
    TIMEOUT,
    CmdResult,
)

log = logging.getLogger(__name__)

# Fixed mount point inside container
CONTAINER_WORKSPACE = "/workspace"


class DockerRunnerError(Exception):
    """Error in Docker runner setup."""


class DockerRunner:
    """Execute commands inside an ephemeral Docker container.

    Container lifecycle: created lazily on first run_cmd, reused for
    subsequent calls in the same Operator run, destroyed on close().

    Timeout contract: when a command times out, the host-side docker exec
    process is killed. The in-container process may continue running
    briefly, but the container is marked "tainted" and will be destroyed
    and recreated before the next exec. This prevents zombie process
    accumulation from repeated timeouts.

    Workspace mount: the workspace bind mount is read-write even when
    --read-only root is enabled. Commands can write to /workspace and
    those writes persist on the host. Only the container's root filesystem
    (system dirs) is read-only.

    Security defaults (paranoid):
    - --network none
    - --read-only root filesystem (workspace mount is still RW)
    - --cap-drop ALL
    - --security-opt no-new-privileges
    - non-root user (caller's UID:GID on Linux, skipped on Windows)
    """

    def __init__(
        self,
        image: str = "python:3.11-slim",
        network: str = "none",
        cpus: str | None = None,
        memory: str | None = None,
        pids_limit: int | None = None,
        readonly_root: bool = True,
        allow_root: bool = False,
    ):
        if not docker_available():
            raise DockerRunnerError("Docker is not available (daemon not reachable)")

        self.image = image
        self.network = network
        self.cpus = cpus
        self.memory = memory
        self.pids_limit = pids_limit
        self.readonly_root = readonly_root
        self.allow_root = allow_root

        self._container_id: str | None = None
        self._workspace_root: Path | None = None
        self._tainted: bool = False

    def _ensure_container(self, workspace_root: Path) -> str:
        """Lazily create and start the container.

        If the container was previously created but has died (OOM, daemon
        restart, timeout escalation that killed it), this detects it and
        recreates.

        Args:
            workspace_root: Host workspace path (used for mount).

        Returns:
            Container ID.

        Raises:
            DockerRunnerError: If container creation fails.
        """
        if self._container_id is not None:
            if self._tainted:
                # Previous command timed out; container may have zombie
                # processes. Destroy and recreate for a clean slate.
                log.info(
                    "Container %s tainted by timeout, recreating",
                    self._container_id[:12],
                )
                self._destroy_container()
                self._tainted = False
            elif container_running(self._container_id):
                return self._container_id
            else:
                # Container died - clean up and recreate
                log.warning(
                    "Container %s is no longer running, recreating",
                    self._container_id[:12],
                )
                self._destroy_container()

        return self._create_fresh_container(workspace_root)

    def _create_fresh_container(self, workspace_root: Path) -> str:
        """Create and start a new container.

        Args:
            workspace_root: Host workspace path.

        Returns:
            Container ID.

        Raises:
            DockerRunnerError: If creation/start fails.
        """
        try:
            ensure_image(self.image)
        except DockerCtlError as e:
            raise DockerRunnerError(f"Image pull failed: {e}") from e

        cfg = ContainerConfig(
            image=self.image,
            workspace_host=workspace_root,
            workspace_container=CONTAINER_WORKSPACE,
            network=self.network,
            cpus=self.cpus,
            memory=self.memory,
            pids_limit=self.pids_limit,
            readonly_root=self.readonly_root,
            allow_root=self.allow_root,
        )

        try:
            cid = create_container(cfg)
            start_container(cid)
        except DockerCtlError as e:
            raise DockerRunnerError(f"Container setup failed: {e}") from e

        self._container_id = cid
        self._workspace_root = workspace_root
        log.info("Docker container started: %s (image=%s)", cid[:12], self.image)
        return cid

    def _destroy_container(self) -> None:
        """Remove current container (best-effort)."""
        if self._container_id is None:
            return
        cid = self._container_id
        self._container_id = None
        try:
            rm_container(cid)
        except Exception:
            pass

    def _host_cwd_to_container(self, cwd: str, workspace_root: Path) -> str:
        """Translate host cwd (relative to workspace) to container path.

        Args:
            cwd: Working directory relative to workspace (e.g. ".", "src/app").
            workspace_root: Host workspace root.

        Returns:
            Absolute path inside container (e.g. "/workspace/src/app").

        Raises:
            ValueError: If cwd escapes workspace.
        """
        if cwd == ".":
            return CONTAINER_WORKSPACE

        # Validate the path is within workspace (host-side jail check)
        try:
            resolved = validate_path(cwd, workspace_root)
        except PathJailError as e:
            raise ValueError(str(e))

        # Compute relative path from workspace root
        try:
            rel = resolved.relative_to(workspace_root.resolve())
        except ValueError:
            raise ValueError(f"cwd {cwd} is not within workspace")

        # Convert to posix path inside container
        container_path = str(PurePosixPath(CONTAINER_WORKSPACE) / rel.as_posix())
        return container_path

    def run_cmd(
        self,
        cmd: list[str],
        workspace_root: Path,
        cwd: str = ".",
        timeout_s: int = 60,
        max_output_bytes: int = 1024 * 1024,
        env_override: dict[str, str] | None = None,
    ) -> CmdResult:
        """Execute a command inside the Docker container.

        Args:
            cmd: Command and arguments as list.
            workspace_root: Workspace root directory (host path).
            cwd: Working directory relative to workspace (default ".").
            timeout_s: Timeout in seconds (default 60).
            max_output_bytes: Max bytes to capture per stream (default 1MB).
            env_override: Additional environment variables.

        Returns:
            CmdResult with execution results.
        """
        start_time = time.monotonic()

        # Validate cwd on host side
        if cwd != ".":
            try:
                work_dir = validate_path(cwd, workspace_root)
            except PathJailError as e:
                return CmdResult(
                    success=False,
                    error_code=PATH_ESCAPE,
                    error_message=str(e),
                    duration_ms=int((time.monotonic() - start_time) * 1000),
                )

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

        # Translate cwd to container path
        try:
            container_workdir = self._host_cwd_to_container(cwd, workspace_root)
        except ValueError as e:
            return CmdResult(
                success=False,
                error_code=PATH_ESCAPE,
                error_message=str(e),
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

        # Ensure container is running
        try:
            container_id = self._ensure_container(workspace_root)
        except DockerRunnerError as e:
            return CmdResult(
                success=False,
                error_code=EXECUTION_ERROR,
                error_message=str(e),
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

        # Execute inside container
        result = exec_cmd(
            container_id=container_id,
            cmd=cmd,
            workdir=container_workdir,
            env=env_override,
            timeout_s=timeout_s,
            max_output_bytes=max_output_bytes,
        )

        # Taint container on timeout so next call gets a clean slate
        # (prevents zombie process accumulation from repeated timeouts)
        if result.error_code in (TIMEOUT, KILL_FAILED):
            self._tainted = True

        return result

    def close(self) -> None:
        """Destroy the container. Never raises."""
        if self._container_id is None:
            return

        cid = self._container_id
        self._container_id = None
        log.info("Cleaning up Docker container: %s", cid[:12])

        try:
            kill_container(cid)
        except Exception:
            pass

        try:
            rm_container(cid)
        except Exception:
            pass

    def __del__(self) -> None:
        """Ensure cleanup on garbage collection."""
        try:
            self.close()
        except Exception:
            pass
