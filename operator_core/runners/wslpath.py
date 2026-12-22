"""Windows to WSL path translation utilities."""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import PurePosixPath, PureWindowsPath

from operator_core import _subproc


class WSLPathError(Exception):
    """Error translating paths between Windows and WSL."""

    pass


def _translate(path: str, option: str, distro: str | None) -> str:
    cmd = ["wsl.exe"]
    if distro:
        cmd += ["-d", distro]
    cmd += ["--", "wslpath", "-a", option, path]
    try:
        result = _subproc.run(cmd, capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired as exc:
        raise WSLPathError("wslpath timed out") from exc
    except FileNotFoundError as exc:
        raise WSLPathError("wsl.exe not found") from exc
    except Exception as exc:
        raise WSLPathError(f"Path translation failed: {exc}") from exc
    if result.returncode != 0:
        raise WSLPathError(f"wslpath failed: {result.stderr.strip() or result.stdout.strip()}")
    # text=True normalizes the subprocess line ending; preserve spaces in the path.
    return result.stdout.removesuffix("\n")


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
    if not PureWindowsPath(path_str).is_absolute():
        raise WSLPathError("Windows path must be absolute")
    out = _translate(path_str.replace("\\", "/"), "-u", distro)
    if not out.startswith("/"):
        raise WSLPathError(f"Unexpected wslpath output: {out}")
    return out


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
    if not PurePosixPath(wsl_path).is_absolute():
        raise WSLPathError("WSL path must be absolute")
    out = _translate(wsl_path, "-w", distro)
    if not PureWindowsPath(out).is_absolute():
        raise WSLPathError(f"Unexpected wslpath output: {out}")
    return out


def clear_cache() -> None:
    """Clear the path translation cache."""
    windows_abs_to_wsl.cache_clear()
