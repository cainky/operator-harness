"""Cross-process ownership claims used to reap pre-start Docker orphans."""

from __future__ import annotations

import subprocess
import sys
import time
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from operator_core.runners.docker.claim import ContainerClaim, lease_root, remove_lease_root
from operator_core.runners.docker.runner import DockerRunner


@pytest.mark.parametrize("removal_result,confirmed", [(True, True), (False, False), (1, False), ("yes", False)])
def test_orphan_reaper_keeps_claim_files_until_removal_is_confirmed(removal_result, confirmed):
    container_id = "a" * 64
    claim_id = "b" * 32
    claim = MagicMock()
    state = ("operator-harness-" + "c" * 32, "created", claim_id)
    with patch("operator_core.runners.docker.runner.list_created_lease_containers", return_value=[container_id]), \
         patch("operator_core.runners.docker.runner.inspect_lease_container", return_value=state), \
         patch.object(ContainerClaim, "try_acquire", return_value=claim), \
         patch("operator_core.runners.docker.runner.rm_container", return_value=removal_result), \
         patch("operator_core.runners.docker.runner.remove_lease_root") as remove_lease:
        DockerRunner._reap_orphaned_created_containers()
    claim.release.assert_called_once_with(remove=confirmed)
    assert remove_lease.called is confirmed


def test_claim_open_failure_removes_new_directory(tmp_path):
    root = tmp_path / "claim"
    with patch("operator_core.runners.docker.claim.lease_root", return_value=root), \
         patch("operator_core.runners.docker.claim.os.open", side_effect=PermissionError("denied")):
        with pytest.raises(PermissionError):
            ContainerClaim.create(uuid.uuid4().hex)
    assert not root.exists()


def test_claim_file_removal_can_be_retried():
    claim_id = uuid.uuid4().hex
    claim = ContainerClaim.create(claim_id)
    try:
        with patch.object(Path, "unlink", side_effect=PermissionError("temporarily denied")):
            with pytest.raises(PermissionError):
                claim.release(remove=True)
        assert claim.path.exists()
        claim.release(remove=True)
        assert not claim.path.exists()
    finally:
        claim.release(remove=True)
        remove_lease_root(claim_id)


def test_lease_directory_removal_reports_failure_and_can_retry():
    claim_id = uuid.uuid4().hex
    root = lease_root(claim_id)
    root.mkdir()
    try:
        with patch("operator_core.runners.docker.claim.shutil.rmtree",
                   side_effect=PermissionError("temporarily denied")):
            assert remove_lease_root(claim_id) is False
        assert root.exists()
        assert remove_lease_root(claim_id) is True
        assert not root.exists()
        assert remove_lease_root(claim_id) is True
    finally:
        remove_lease_root(claim_id)


def test_claim_lock_survives_owner_process_death_and_can_be_reclaimed():
    claim_id = uuid.uuid4().hex
    source = (
        "import sys,time; "
        "from operator_core.runners.docker.claim import ContainerClaim; "
        "claim=ContainerClaim.create(sys.argv[1]); print('ready',flush=True); time.sleep(120)"
    )
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    owner = subprocess.Popen(
        [sys.executable, "-c", source, claim_id],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=flags,
    )
    reclaimed = None
    try:
        assert owner.stdout is not None
        assert owner.stdout.readline().strip() == "ready"
        assert ContainerClaim.try_acquire(claim_id) is None

        owner.kill()
        owner.wait(timeout=10)

        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            reclaimed = ContainerClaim.try_acquire(claim_id)
            if reclaimed is not None:
                break
            time.sleep(0.01)
        assert reclaimed is not None
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=10)
        if reclaimed is not None:
            reclaimed.release(remove=True)
        remove_lease_root(claim_id)
