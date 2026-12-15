"""Security regression for Docker command descendants that outlive docker exec."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from operator_core.runners.docker.detect import docker_available
from operator_core.runners.docker.runner import DockerRunner


@pytest.mark.skipif(
    sys.platform == "win32" or not docker_available(),
    reason="requires a reachable Linux Docker daemon",
)
def test_background_process_cannot_mutate_workspace_after_command_returns(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    marker = workspace / "background_child_marker.txt"
    runner = DockerRunner(
        image="python:3.11-slim",
        network="none",
        allow_root=True,
    )
    code = (
        "import subprocess, sys; "
        "subprocess.Popen([sys.executable, '-c', \"import time; time.sleep(1.5); "
        "open('/workspace/background_child_marker.txt', 'w').write('survived')\"], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
        "start_new_session=True)"
    )
    try:
        result = runner.run_cmd(cmd=["python3", "-c", code], workspace_root=workspace)
        assert result.success, result.error_message
        time.sleep(1.8)
        assert not marker.exists()
        assert runner._container_id is None
    finally:
        runner.close()
