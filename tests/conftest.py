"""Shared test setup."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_anchor_dir(tmp_path_factory, monkeypatch):
    """Never write run-log anchors into the real per-user state directory."""
    monkeypatch.setenv("OPERATOR_HARNESS_ANCHOR_DIR", str(tmp_path_factory.mktemp("anchors")))
