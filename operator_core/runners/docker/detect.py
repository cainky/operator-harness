"""Docker availability detection."""

from __future__ import annotations

import subprocess

from operator_core import _subproc


def docker_available() -> bool:
    """Check if docker CLI is available and daemon is reachable.

    Returns:
        True if 'docker info' succeeds (CLI exists + daemon responds).
    """
    try:
        result = _subproc.run(
            ["docker", "info"],
            # Reachability is determined only from the exit status; the daemon's
            # host inventory and plugin details are unnecessary to retain.
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


def docker_version() -> str | None:
    """Get Docker version string.

    Returns:
        Version string (e.g. "24.0.7") or None if unavailable.
    """
    try:
        result = _subproc.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        return None
    except Exception:
        return None
