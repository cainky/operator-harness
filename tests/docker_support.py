"""Helpers for tests of the Docker runner, with and without a daemon."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from operator_core.runners.docker import DockerRunner
from operator_core.runners.docker.detect import docker_available

requires_docker = pytest.mark.skipif(
    not docker_available(), reason="No Linux container daemon reachable"
)


def offline_docker_runner(**options) -> DockerRunner:
    """A runner built without asking whether a daemon is reachable."""
    with patch("operator_core.runners.docker.runner.docker_available", return_value=True):
        return DockerRunner(**options)
