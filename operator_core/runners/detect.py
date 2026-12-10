"""WSL detection utilities."""

from __future__ import annotations

import subprocess

from operator_core import _subproc


def wsl_available() -> bool:
    """Check if WSL is available on this system.

    Returns:
        True if wsl.exe exists and responds to --status
    """
    try:
        _subproc.run(
            ["wsl.exe", "--status"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        # --status returns 0 even if no distros installed
        return True
    except FileNotFoundError:
        return False
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


def list_distros() -> list[str]:
    """List installed WSL distributions.

    Returns:
        List of distro names, empty if none or WSL unavailable
    """
    try:
        result = _subproc.run(
            ["wsl.exe", "-l", "-q"],
            capture_output=True,
            timeout=10,
        )
        if result.returncode != 0:
            return []

        # Output is UTF-16LE on Windows
        try:
            output = result.stdout.decode("utf-16-le")
        except UnicodeDecodeError:
            output = result.stdout.decode("utf-8", errors="replace")

        # Filter empty lines and clean up
        distros = []
        for line in output.splitlines():
            name = line.strip().strip("\x00")  # Remove null chars
            if name:
                distros.append(name)
        return distros
    except FileNotFoundError:
        return []
    except subprocess.TimeoutExpired:
        return []
    except Exception:
        return []


def default_distro() -> str | None:
    """Get the default WSL distribution.

    Returns:
        Default distro name, or None if unavailable
    """
    distros = list_distros()
    return distros[0] if distros else None


def check_wsl_python(distro: str | None = None) -> bool:
    """Check if python3 is available in a WSL distro.

    Args:
        distro: Distro name, or None for default

    Returns:
        True if python3 --version succeeds
    """
    cmd = ["wsl.exe"]
    if distro:
        cmd += ["-d", distro]
    cmd += ["--", "python3", "--version"]

    try:
        result = _subproc.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.returncode == 0 and "Python" in result.stdout
    except Exception:
        return False
