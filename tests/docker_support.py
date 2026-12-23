"""Skip marker for tests that start real containers."""

from __future__ import annotations

import pytest

from operator_core.runners.docker.detect import docker_available

requires_docker = pytest.mark.skipif(
    not docker_available(), reason="No Linux container daemon reachable"
)
