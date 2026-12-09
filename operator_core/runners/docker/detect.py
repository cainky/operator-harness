"""Docker availability detection."""

from __future__ import annotations

import subprocess


def docker_available() -> bool:
    """Check if docker CLI is available and daemon is reachable.

    Returns:
        True if 'docker info' succeeds (CLI exists + daemon responds).
    """
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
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
        result = subprocess.run(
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
