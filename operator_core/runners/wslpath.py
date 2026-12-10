"""Windows to WSL path translation utilities."""

from __future__ import annotations

import subprocess
from functools import lru_cache

from operator_core import _subproc


class WSLPathError(Exception):
    """Error translating paths between Windows and WSL."""

    pass


@lru_cache(maxsize=4096)
def windows_abs_to_wsl(path_str: str, distro: str | None = None) -> str:
    """Convert a Windows absolute path to WSL path.

    Uses wslpath inside the distro for correct translation,
    handling custom mount points and distro-specific configs.

    Args:
        path_str: Windows absolute path (e.g., "C:\\Users\\foo")
        distro: WSL distro name, or None for default

    Returns:
        WSL absolute path (e.g., "/mnt/c/Users/foo")

    Raises:
        WSLPathError: If translation fails
    """
    # Convert backslashes to forward slashes to avoid shell escaping issues
    path_normalized = path_str.replace("\\", "/")

    cmd = ["wsl.exe"]
    if distro:
        cmd += ["-d", distro]
    cmd += ["--", "wslpath", "-a", "-u", path_normalized]

    try:
        result = _subproc.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            raise WSLPathError(
                f"wslpath failed: {result.stderr.strip() or result.stdout.strip()}"
            )

        out = result.stdout.strip()
        if not out.startswith("/"):
            raise WSLPathError(f"Unexpected wslpath output: {out}")

        return out
    except subprocess.TimeoutExpired:
        raise WSLPathError("wslpath timed out")
    except FileNotFoundError:
        raise WSLPathError("wsl.exe not found")
    except Exception as e:
        if isinstance(e, WSLPathError):
            raise
        raise WSLPathError(f"Path translation failed: {e}")


def wsl_to_windows_abs(wsl_path: str, distro: str | None = None) -> str:
    """Convert a WSL path to Windows absolute path.

    Args:
        wsl_path: WSL absolute path (e.g., "/mnt/c/Users/foo")
        distro: WSL distro name, or None for default

    Returns:
        Windows absolute path (e.g., "C:\\Users\\foo")

    Raises:
        WSLPathError: If translation fails
    """
    cmd = ["wsl.exe"]
    if distro:
        cmd += ["-d", distro]
    cmd += ["--", "wslpath", "-a", "-w", wsl_path]

    try:
        result = _subproc.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            raise WSLPathError(
                f"wslpath failed: {result.stderr.strip() or result.stdout.strip()}"
            )

        out = result.stdout.strip()
        # Windows paths should have drive letter
        if len(out) < 2 or out[1] != ":":
            raise WSLPathError(f"Unexpected wslpath output: {out}")

        return out
    except subprocess.TimeoutExpired:
        raise WSLPathError("wslpath timed out")
    except FileNotFoundError:
        raise WSLPathError("wsl.exe not found")
    except Exception as e:
        if isinstance(e, WSLPathError):
            raise
        raise WSLPathError(f"Path translation failed: {e}")


def clear_cache() -> None:
    """Clear the path translation cache."""
    windows_abs_to_wsl.cache_clear()
