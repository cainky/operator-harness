"""Docker runner - executes commands inside ephemeral containers."""

from __future__ import annotations

import logging
import os
import re
import stat
import threading
import time
import uuid
from pathlib import Path, PurePosixPath

from operator_core.path_jail import PathJailError, is_reparse_point, validate_path
from operator_core.runners.base import normalize_command_result
from operator_core.runners.docker.claim import ContainerClaim, lease_root, remove_lease_root
from operator_core.runners.docker.ctl import (
    _LEASE_HEARTBEAT_PATH,
    ContainerConfig,
    DockerCtlError,
    _format_mount_path,
    create_container,
    ensure_image,
    exec_cmd,
    inspect_lease_container,
    kill_container,
    list_created_lease_containers,
    rm_container,
    start_container,
)
from operator_core.runners.docker.detect import docker_available
from operator_core.tools.command import (
    CANCELLED,
    EXECUTION_ERROR,
    KILL_FAILED,
    PATH_ESCAPE,
    TIMEOUT,
    CmdResult,
    _validate_working_directory,
)

log = logging.getLogger(__name__)

# Fixed mount point inside container
CONTAINER_WORKSPACE = "/workspace"
MAX_WORKSPACE_ENTRIES = 250_000
_LEASE_HEARTBEAT_INTERVAL_S = 1.0
_CLOSE_WAIT_S = 10.0


class _Cancellation:
    """Observe both runner shutdown and caller cancellation."""

    def __init__(self, shutdown: threading.Event, external: threading.Event | None):
        self.shutdown = shutdown
        self.external = external

    def is_set(self) -> bool:
        return self.shutdown.is_set() or (self.external is not None and self.external.is_set())


class _ContainerLease:
    """Keep a running container alive only while this host process is alive."""

    def __init__(self) -> None:
        self.claim_id = uuid.uuid4().hex
        self.root = lease_root(self.claim_id)
        self._claim = ContainerClaim.create(self.claim_id)
        # Only this directory is mounted. The container may run as another user, or as
        # root without CAP_DAC_OVERRIDE, so it must be readable by anyone; its 0700
        # parent keeps it private on the host.
        self.mount_dir = self.root / "mount"
        self.heartbeat = self.mount_dir / "heartbeat"
        try:
            self.mount_dir.mkdir()
            self.mount_dir.chmod(0o755)
            self.heartbeat.write_text(uuid.uuid4().hex, encoding="ascii")
            self.heartbeat.chmod(0o644)
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._beat, daemon=True)
            self._thread.start()
        except BaseException:
            self._claim.release(remove=True)
            remove_lease_root(self.claim_id)
            raise

    def _beat(self) -> None:
        while not self._stop.wait(_LEASE_HEARTBEAT_INTERVAL_S):
            try:
                self.heartbeat.write_text(uuid.uuid4().hex, encoding="ascii")
            except OSError:
                return

    def stop(self, *, release_claim: bool = True) -> bool:
        self._stop.set()
        self._thread.join(timeout=2)
        if self._thread.is_alive():
            return False
        if release_claim:
            self._claim.release(remove=True)
            return remove_lease_root(self.claim_id)
        return True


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


class DockerCleanupError(DockerRunnerError):
    """The runner could not confirm that a created container was removed."""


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
        readonly_workspace: bool = False,
        user: str | None = None,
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
        self.readonly_workspace = readonly_workspace
        self.user = user

        self._container_id: str | None = None
        self._pending_create = False
        self._client_cleanup_failed = False
        self._lease: _ContainerLease | None = None
        self._run_lock = threading.RLock()
        self._shutdown_event = threading.Event()

    def _ensure_container(self, workspace_root: Path) -> str:
        """Create a fresh command container, removing any leftover first."""
        if self._container_id is not None:
            log.warning(
                "Removing leftover command container %s before creating a fresh one",
                self._container_id[:12],
            )
            if not self._cleanup_confirmed():
                raise DockerCleanupError(
                    "Could not confirm removal of the previous command container; refusing to continue"
                )
        elif getattr(self, "_lease", None) is not None and not self._cleanup_confirmed():
            raise DockerCleanupError("Could not stop the previous container lease; refusing to continue")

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
        self._reap_orphaned_created_containers()
        try:
            ensure_image(self.image)
        except DockerCtlError as e:
            raise DockerRunnerError(f"Docker image setup failed: {e}") from e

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

        lease = _ContainerLease()
        self._lease = lease
        try:
            lease_mount = (
                f"{_format_mount_path(lease.mount_dir)}:"
                f"{_LEASE_HEARTBEAT_PATH.rsplit('/', 1)[0]}:ro"
            )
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
                readonly_workspace=getattr(self, "readonly_workspace", False),
                user=getattr(self, "user", None),
                extra_mounts=[lease_mount],
                lease_id=lease.claim_id,
            )
            # The generated name remains available if the create response is lost.
            container_name = f"operator-harness-{uuid.uuid4().hex}"
        except Exception as exc:
            if not self._stop_lease():
                raise DockerCleanupError("Could not stop the container lease; refusing to continue") from exc
            raise
        except BaseException:
            self._stop_lease()
            raise
        try:
            cid = create_container(cfg, name=container_name)
        except Exception as e:
            if not isinstance(e, DockerCtlError) or e.may_have_created:
                self._lease = lease
                self._container_id = container_name
                self._pending_create = True
                if not self._cleanup_confirmed():
                    raise DockerCleanupError(
                        "Docker create response was lost and cleanup by generated name "
                        "could not be confirmed; refusing to continue"
                    ) from e
            else:
                if not self._stop_lease():
                    raise DockerCleanupError("Could not stop the container lease; refusing to continue") from e
            if isinstance(e, DockerCtlError):
                raise DockerRunnerError(f"Container setup failed: {e}") from e
            raise

        # Retain the daemon-created ID before start: docker start can time out or
        # fail after the daemon has acted, so dropping the ID here would orphan a
        # container with the workspace bind mount and bypass subsequent cleanup.
        self._container_id = cid
        self._pending_create = False
        self._lease = lease
        try:
            start_container(cid)
        except Exception as e:
            if not self._cleanup_confirmed():
                raise DockerCleanupError(
                    f"Container start failed and removal of {cid[:12]} could not be confirmed; "
                    "refusing to continue"
                ) from e
            raise DockerRunnerError(f"Container setup failed: {e}") from e

        log.info("Docker container started: %s (image=%s)", cid[:12], self.image)
        return cid

    @staticmethod
    def _reap_orphaned_created_containers() -> None:
        """Remove only stopped harness containers whose cross-process claim is free."""
        for container_id in list_created_lease_containers():
            current = inspect_lease_container(container_id)
            if current is None:
                continue
            name, state, claim_id = current
            if state != "created" or not re.fullmatch(r"operator-harness-[0-9a-f]{32}", name):
                continue
            claim = ContainerClaim.try_acquire(claim_id)
            if claim is None:
                continue
            removed = False
            try:
                # Recheck while holding the claim. A live owner holds the same
                # lock before create and keeps it through start, so this state
                # cannot transition into a live runner's container underneath us.
                current = inspect_lease_container(container_id)
                if current == (name, "created", claim_id):
                    removed = rm_container(container_id) is True
            finally:
                claim.release(remove=removed)
            if removed:
                remove_lease_root(claim_id)
                log.info("Removed stale created Docker container %s", container_id[:12])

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
        timeout_s: float = 60,
        max_output_bytes: int = 1024 * 1024,
        env_override: dict[str, str] | None = None,
        cancellation_event: threading.Event | None = None,
    ) -> CmdResult:
        """Run one command at a time so the ephemeral container has one owner."""
        # Tests and embedders sometimes construct runners without __init__ to
        # avoid a Docker daemon dependency. setdefault keeps that path safe too.
        start_time = time.monotonic()
        deadline = start_time + timeout_s
        run_lock = self.__dict__.setdefault("_run_lock", threading.RLock())
        shutdown = self.__dict__.setdefault("_shutdown_event", threading.Event())
        cancellation = _Cancellation(shutdown, cancellation_event)
        while True:
            if cancellation.is_set():
                return CmdResult(success=False, error_code=CANCELLED,
                                 error_message="Command cancelled while waiting for runner",
                                 duration_ms=int((time.monotonic() - start_time) * 1000))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return CmdResult(success=False, error_code=TIMEOUT,
                                 error_message="Command timed out waiting for runner",
                                 duration_ms=int((time.monotonic() - start_time) * 1000))
            if run_lock.acquire(timeout=min(remaining, 0.05)):
                break
        try:
            return self._run_cmd_locked(
                cmd=cmd,
                workspace_root=workspace_root,
                cwd=cwd,
                start_time=start_time,
                deadline=deadline,
                max_output_bytes=max_output_bytes,
                env_override=env_override,
                cancellation_event=cancellation,
            )
        finally:
            run_lock.release()

    def _run_cmd_locked(
        self,
        cmd: list[str],
        workspace_root: Path,
        cwd: str = ".",
        *,
        start_time: float,
        deadline: float,
        max_output_bytes: int = 1024 * 1024,
        env_override: dict[str, str] | None = None,
        cancellation_event: _Cancellation | threading.Event | None = None,
    ) -> CmdResult:
        """Execute a command inside the Docker container.

        Args:
            cmd: Command and arguments as list.
            workspace_root: Workspace root directory (host path).
            cwd: Working directory relative to workspace (default ".").
            start_time: Monotonic start time, including time waiting for the runner.
            deadline: Monotonic command deadline.
            max_output_bytes: Max bytes to capture per stream (default 1MB).
            env_override: Additional environment variables.

        Returns:
            CmdResult with execution results.
        """
        if cancellation_event is not None and cancellation_event.is_set():
            return CmdResult(
                success=False,
                error_code=CANCELLED,
                error_message="Command cancelled before container setup",
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

        # Use the same canonical root for validation and path translation.
        validated_root, work_dir, path_error = _validate_working_directory(
            cwd, workspace_root, start_time, validate=validate_path, canonicalize_root=True,
        )
        if path_error is not None:
            return path_error
        assert work_dir is not None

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

        if time.monotonic() >= deadline:
            return CmdResult(
                success=False,
                error_code=TIMEOUT,
                error_message="Command timed out before container setup",
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

        # Ensure container is running
        try:
            container_id = self._ensure_container(validated_root)
        except DockerCleanupError as e:
            return CmdResult(
                success=False,
                error_code=KILL_FAILED,
                error_message=str(e),
                duration_ms=int((time.monotonic() - start_time) * 1000),
                kill_attempted=True,
                kill_methods=["docker rm -f"],
            )
        except DockerRunnerError as e:
            return CmdResult(
                success=False,
                error_code=EXECUTION_ERROR,
                error_message=str(e),
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )

        # Execute inside container
        cleanup_ok = True
        result: CmdResult | None = None
        execution_error: Exception | None = None
        try:
            remaining = deadline - time.monotonic()
            if cancellation_event is not None and cancellation_event.is_set():
                result = CmdResult(
                    success=False,
                    error_code=CANCELLED,
                    error_message="Command cancelled during container setup",
                    duration_ms=int((time.monotonic() - start_time) * 1000),
                )
            elif remaining <= 0:
                result = CmdResult(
                    success=False,
                    error_code=TIMEOUT,
                    error_message="Command timed out during container setup",
                    duration_ms=int((time.monotonic() - start_time) * 1000),
                )
            else:
                result = exec_cmd(
                    container_id=container_id,
                    cmd=cmd,
                    workdir=container_workdir,
                    env=env_override,
                    timeout_s=remaining,
                    max_output_bytes=max_output_bytes,
                    cancellation_event=cancellation_event,
                )
        except Exception as exc:
            execution_error = exc
        finally:
            if execution_error is None:
                result = normalize_command_result(result)
            if execution_error is not None or result.error_code in (
                KILL_FAILED, "INVALID_RUNNER_RESULT"
            ):
                # Container removal cannot prove that the host-side Docker
                # client and its output workers have stopped.
                self._client_cleanup_failed = True
                self.__dict__.setdefault("_shutdown_event", threading.Event()).set()
            # A command can daemonize a child that survives docker exec. Tear
            # down the container before host-side workspace tools can run so
            # that child cannot race their path validation through the bind mount.
            cleanup_ok = self._cleanup_confirmed()

        if cleanup_ok is not True:
            if not isinstance(result, CmdResult):
                result = CmdResult(success=False)
            return CmdResult(
                success=False,
                error_code=KILL_FAILED,
                error_message=(
                    f"Could not confirm removal of command container {container_id[:12]}; "
                    "the container may still be running"
                ),
                exit_code=result.exit_code,
                stdout=result.stdout,
                stderr=result.stderr,
                stdout_truncated=result.stdout_truncated,
                stderr_truncated=result.stderr_truncated,
                duration_ms=int((time.monotonic() - start_time) * 1000),
                kill_attempted=True,
                kill_methods=["docker rm -f"],
            )

        if execution_error is not None:
            raise execution_error

        assert result is not None
        if cancellation_event is not None and cancellation_event.is_set() and result.success:
            result.success = False
            result.error_code = CANCELLED
            result.error_message = "Command cancelled during shutdown"
        return result

    def close(self) -> bool:
        """Destroy the container; never raises and report confirmed removal."""
        # Signal before waiting for the lifecycle lock held by an active command.
        self.__dict__.setdefault("_shutdown_event", threading.Event()).set()
        run_lock = self.__dict__.setdefault("_run_lock", threading.RLock())
        if not run_lock.acquire(timeout=_CLOSE_WAIT_S):
            log.error("Timed out waiting for Docker command cleanup")
            return False
        try:
            return self._close_locked() is True and not getattr(self, "_client_cleanup_failed", False)
        finally:
            run_lock.release()

    def cleanup_container(self) -> bool:
        """Remove the current container without closing the runner."""
        run_lock = self.__dict__.setdefault("_run_lock", threading.RLock())
        with run_lock:
            return self._close_locked()

    def _cleanup_confirmed(self) -> bool:
        """Treat exceptions and non-boolean cleanup results as unconfirmed."""
        try:
            return self.cleanup_container() is True
        except Exception:
            return False

    def _close_locked(self) -> bool:
        """Destroy the current container while holding the runner lifecycle lock."""
        if self._container_id is None:
            return self._stop_lease()

        cid = self._container_id
        pending_create = getattr(self, "_pending_create", False)
        log.info("Cleaning up Docker container: %s", cid[:12])

        if not pending_create:
            try:
                kill_container(cid)
            except Exception:
                log.warning("Failed to kill container %s", cid)

        try:
            removed = (
                rm_container(cid, missing_is_success=False)
                if pending_create
                else rm_container(cid)
            )
        except Exception:
            removed = False

        if removed is True:
            self._container_id = None
            self._pending_create = False
            return self._stop_lease()
        # Stop renewing the lease even if daemon cleanup failed. PID 1 then exits
        # and --rm removes the container after the bounded watchdog interval.
        self._stop_lease(release_claim=False)
        log.error("Could not confirm removal of Docker container %s", cid[:12])
        return False

    def _stop_lease(self, *, release_claim: bool = True) -> bool:
        lease = getattr(self, "_lease", None)
        if lease is None:
            return True
        try:
            stopped = lease.stop(release_claim=release_claim) is True
            if stopped and release_claim:
                self._lease = None
            return stopped
        except Exception:
            log.warning("Could not stop Docker container lease heartbeat")
            return False

    def __del__(self) -> None:
        """Ensure cleanup on garbage collection."""
        try:
            self.close()
        except Exception:
            pass
