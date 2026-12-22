"""Shared test setup."""

from __future__ import annotations

import pytest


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
