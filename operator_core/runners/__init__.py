"""Runner abstraction for command execution backends."""

from operator_core.runners.base import Runner
from operator_core.runners.native import NativeRunner


# WSLRunner is imported lazily to avoid import errors on non-Windows
def get_wsl_runner():
    """Get WSLRunner class (Windows only)."""
    from operator_core.runners.wsl import WSLRunner
    return WSLRunner


# DockerRunner is imported lazily to avoid import errors when docker is absent
def get_docker_runner():
    """Get DockerRunner class."""
    from operator_core.runners.docker import DockerRunner
    return DockerRunner


__all__ = ["Runner", "NativeRunner", "get_wsl_runner", "get_docker_runner"]
