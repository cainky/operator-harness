"""Security regression for Docker command descendants that outlive docker exec."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from operator_core.runners.docker.claim import remove_lease_root
from operator_core.runners.docker.runner import DockerRunner
from tests.docker_support import requires_docker


def _has_content(path: Path) -> bool:
    """A file exists, still empty, for a moment before its writer fills it."""
    return path.exists() and path.stat().st_size > 0


@requires_docker
def test_background_process_cannot_mutate_workspace_after_command_returns(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    marker = workspace / "background_child_marker.txt"
    runner = DockerRunner()
    # The command writes a file itself, so a missing marker means the child was
    # stopped, not that the container could never write to the workspace.
    code = (
        "import subprocess, sys; "
        "open('/workspace/command_ran.txt', 'w').close(); "
        "subprocess.Popen([sys.executable, '-c', \"import time; time.sleep(1.5); "
        "open('/workspace/background_child_marker.txt', 'w').write('survived')\"], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
        "start_new_session=True)"
    )
    try:
        result = runner.run_cmd(cmd=["python3", "-c", code], workspace_root=workspace)
        assert result.success, result.error_message
        time.sleep(1.8)
        assert (workspace / "command_ran.txt").exists()
        assert not marker.exists()
        assert runner._container_id is None
    finally:
        runner.close()


@requires_docker
@pytest.mark.parametrize("options", [{"allow_root": True}, {"user": "65534:65534"}])
def test_container_user_other_than_caller_can_run_commands(tmp_path: Path, options):
    """The lease heartbeat stays readable without CAP_DAC_OVERRIDE or matching IDs."""
    runner = DockerRunner(**options)
    try:
        result = runner.run_cmd(cmd=["echo", "ok"], workspace_root=tmp_path)
        assert result.success, result
        assert result.stdout.strip() == "ok"
    finally:
        runner.close()


@requires_docker
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_created_files_are_not_writable_by_other_users(tmp_path: Path):
    runner = DockerRunner()
    try:
        result = runner.run_cmd(cmd=["touch", "created file.txt"], workspace_root=tmp_path)
        assert result.success, result
        assert (tmp_path / "created file.txt").stat().st_mode & 0o777 == 0o644
    finally:
        runner.close()


@requires_docker
def test_container_exits_and_is_removed_when_owner_process_dies(tmp_path: Path):
    """A dead host runner stops its container through the read-only lease mount."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ready = tmp_path / "container-id.txt"
    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from operator_core.runners.docker.runner import DockerRunner\n"
        "runner = DockerRunner()\n"
        "container_id = runner._ensure_container(Path(sys.argv[1]))\n"
        "Path(sys.argv[2]).write_text(container_id)\n"
        "time.sleep(120)\n"
    )
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    owner = subprocess.Popen(
        [sys.executable, "-c", script, str(workspace), str(ready)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    container_id = None
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not _has_content(ready) and owner.poll() is None:
            time.sleep(0.05)
        assert _has_content(ready), f"runner exited before creating its container ({owner.poll()})"
        container_id = ready.read_text()
        owner.kill()
        owner.wait(timeout=10)

        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            inspected = subprocess.run(
                ["docker", "inspect", container_id], capture_output=True, timeout=5
            )
            if inspected.returncode != 0:
                break
            time.sleep(0.25)
        assert inspected.returncode != 0, "container survived owner death past its lease"
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=10)
        if container_id:
            subprocess.run(
                ["docker", "rm", "-f", container_id],
                capture_output=True,
                timeout=10,
            )


@requires_docker
def test_created_orphan_reaper_respects_live_owner_claim(tmp_path: Path):
    """A live create/start owner is protected; a crashed owner is reaped."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ready = tmp_path / "created-container.txt"
    script = (
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "import operator_core.runners.docker.runner as docker_runner\n"
        "runner = docker_runner.DockerRunner()\n"
        "def hold_before_start(container_id):\n"
        "    Path(sys.argv[2]).write_text(container_id + '\\n' + runner._lease.claim_id)\n"
        "    while True: time.sleep(30)\n"
        "docker_runner.start_container = hold_before_start\n"
        "runner._create_fresh_container(Path(sys.argv[1]))\n"
    )
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    owner = subprocess.Popen(
        [sys.executable, "-c", script, str(workspace), str(ready)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    container_id = None
    claim_id = None
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not _has_content(ready) and owner.poll() is None:
            time.sleep(0.05)
        assert _has_content(ready), f"owner exited before creating a stopped container ({owner.poll()})"
        container_id, claim_id = ready.read_text().splitlines()

        before = subprocess.run(
            ["docker", "inspect", "--format", "{{.State.Status}}", container_id],
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert before.returncode == 0 and before.stdout.strip() == "created"

        DockerRunner._reap_orphaned_created_containers()

        while_owner_alive = subprocess.run(
            ["docker", "inspect", "--format", "{{.State.Status}}", container_id],
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert while_owner_alive.returncode == 0 and while_owner_alive.stdout.strip() == "created"

        # Simulate the host runner crashing in the create/start window. The
        # process-owned claim must become reclaimable after abrupt termination.
        owner.kill()
        owner.wait(timeout=10)
        DockerRunner._reap_orphaned_created_containers()

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            inspected = subprocess.run(
                ["docker", "inspect", container_id], capture_output=True, timeout=5
            )
            if inspected.returncode != 0:
                break
            time.sleep(0.1)
        assert inspected.returncode != 0, "created container survived after its owner claim was released"
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=10)
        if container_id:
            subprocess.run(["docker", "rm", "-f", container_id], capture_output=True, timeout=10)
        if claim_id:
            remove_lease_root(claim_id)
