"""Docker runner - executes commands inside ephemeral containers."""

from __future__ import annotations

import logging
import os
import stat
import time
from pathlib import Path, PurePosixPath

from operator_core.path_jail import PathJailError, is_reparse_point, validate_path
from operator_core.runners.docker.ctl import (
    ContainerConfig,
    DockerCtlError,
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
MAX_WORKSPACE_ENTRIES = 250_000


def _has_external_hard_links(workspace: Path) -> bool:
    """Return whether a regular file in the workspace has a link outside it.

    A read-write bind mount exposes and mutates the contents of a hard-linked
    inode even when its other name is outside the mount. Count names in this
    tree by file ID and compare with the filesystem's link count.
    """
    names_by_file: dict[tuple[int, int], int] = {}
    links_by_file: dict[tuple[int, int], int] = {}
    pending = [workspace]
    scanned = 0

    while pending:
        current = pending.pop()
        if is_reparse_point(current):
            continue
        with os.scandir(current) as entries:
            for entry in entries:
                scanned += 1
                if scanned > MAX_WORKSPACE_ENTRIES:
                    raise OSError(
                        f"workspace hard-link scan exceeds {MAX_WORKSPACE_ENTRIES} entries"
                    )
                path = Path(entry.path)
                if is_reparse_point(path):
                    continue
                # os.stat provides Windows' file ID and link count; DirEntry.stat
                # can report both as zero on some Windows filesystems.
                info = os.stat(path, follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    pending.append(path)
                    continue
                if not stat.S_ISREG(info.st_mode) or info.st_nlink <= 1:
                    continue
                if not info.st_ino:
                    return True
                key = (info.st_dev, info.st_ino)
                names_by_file[key] = names_by_file.get(key, 0) + 1
                links_by_file[key] = info.st_nlink

    return any(links > names_by_file.get(key, 0) for key, links in links_by_file.items())


class DockerRunnerError(Exception):
    """Error in Docker runner setup."""


class DockerRunner:
    """Execute commands inside an ephemeral Docker container.

    Container lifecycle: created for a run_cmd call and destroyed as soon as
    that command exits. The workspace bind mount preserves project files; the
    container root and any background processes do not persist between calls.

    Timeout contract: a timed-out container is destroyed immediately after
    docker exec returns. This also stops descendants the CLI could not kill.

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
    - resource limits (2 CPUs, 2 GiB memory, 512 processes)
    """

    def __init__(
        self,
        image: str = "python:3.11-slim",
        network: str = "none",
        cpus: str | None = "2",
        memory: str | None = "2g",
        pids_limit: int | None = 512,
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
        """Create a fresh command container, removing any leftover first."""
        if self._container_id is not None:
            log.warning(
                "Removing leftover command container %s before creating a fresh one",
                self._container_id[:12],
            )
            self._destroy_container()

        container_id = self._create_fresh_container(workspace_root)
        self._tainted = False
        return container_id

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

        # Check after image preparation, immediately before the daemon receives
        # the host bind path, so long image pulls do not widen the race window.
        try:
            if _has_external_hard_links(workspace_root):
                raise DockerRunnerError(
                    "Workspace contains a file hard-linked outside the workspace"
                )
        except OSError as e:
            raise DockerRunnerError(
                "Cannot verify workspace hard links; refusing Docker execution"
            ) from e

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

        # Resolve the root once through the jail, then use that canonical path
        # for both CWD validation and the bind mount. This prevents a later
        # replacement of the caller's lexical root from changing the mount.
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
            container_workdir = self._host_cwd_to_container(cwd, validated_root)
        except ValueError as e:
            return CmdResult(
                success=False,
                error_code=PATH_ESCAPE,
                error_message=str(e),
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

        # Ensure container is running
        try:
            container_id = self._ensure_container(validated_root)
        except DockerRunnerError as e:
            return CmdResult(
                success=False,
                error_code=EXECUTION_ERROR,
                error_message=str(e),
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

        # Execute inside container
        try:
            result = exec_cmd(
                container_id=container_id,
                cmd=cmd,
                workdir=container_workdir,
                env=env_override,
                timeout_s=timeout_s,
                max_output_bytes=max_output_bytes,
            )
        finally:
            # A command can daemonize a child that survives docker exec. Tear
            # down the container before host-side workspace tools can run so
            # that child cannot race their path validation through the bind mount.
            self.close()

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
