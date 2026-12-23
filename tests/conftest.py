"""Shared test setup."""

from __future__ import annotations

import pytest

from operator_core.events import reset_event_counter
from operator_core.policy.engine import Mode, PolicyEngine
from operator_core.run_log import RunLog


@pytest.fixture(autouse=True)
def _isolated_anchor_dir(tmp_path_factory, monkeypatch):
    """Never write run-log anchors into the real per-user state directory."""
    monkeypatch.setenv("OPERATOR_HARNESS_ANCHOR_DIR", str(tmp_path_factory.mktemp("anchors")))


@pytest.fixture(autouse=True)
def _run_in_scratch_cwd(tmp_path_factory, monkeypatch):
    """Run every test from its own empty directory.

    `operator-harness run` without --workspace creates `.agent_workspace_*` in the
    current directory (and `list`/`replay` default to `./.runs`). Tests that omit
    --workspace used to litter the repo root with thousands of empty directories.
    """
    # A sibling of tmp_path, never inside it: tests use tmp_path as their workspace.
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


@pytest.fixture
def temp_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace


@pytest.fixture
def run_log(tmp_path):
    reset_event_counter()
    return RunLog(runs_dir=tmp_path / "runs", run_id="test-run")


@pytest.fixture
def policy():
    """Policy engine that approves everything except hard denials."""
    return PolicyEngine(mode=Mode.YOLO, interactive=False)
