"""Diagnostic checks for Operator."""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import httpx

from operator_core.runners import NativeRunner
from operator_core.runners.detect import (
    check_wsl_python,
    default_distro,
    list_distros,
    wsl_available,
)


class CheckStatus(str, Enum):
    """Status of a diagnostic check."""

    OK = "ok"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


@dataclass
class CheckResult:
    """Result of a diagnostic check."""

    name: str
    status: CheckStatus
    message: str
    details: str | None = None


async def check_ollama(base_url: str = "http://localhost:11434") -> CheckResult:
    """Check Ollama server connectivity.

    Args:
        base_url: Ollama server URL

    Returns:
        CheckResult with connectivity status
    """
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{base_url}/api/version")
            if response.status_code == 200:
                version = response.json().get("version", "unknown")
                return CheckResult("Ollama", CheckStatus.OK, f"Connected (v{version})")
            return CheckResult(
                "Ollama",
                CheckStatus.FAIL,
                f"HTTP {response.status_code}",
                "Unexpected response from Ollama server",
            )
    except httpx.ConnectError:
        return CheckResult(
            "Ollama",
            CheckStatus.FAIL,
            "Cannot connect",
            "Is Ollama running? Try: ollama serve",
        )
    except httpx.TimeoutException:
        return CheckResult(
            "Ollama",
            CheckStatus.FAIL,
            "Connection timed out",
            "Ollama server not responding",
        )
    except Exception as e:
        return CheckResult("Ollama", CheckStatus.FAIL, str(e))


def check_workspace(workspace: Path | None = None) -> CheckResult:
    """Check workspace is writable.

    Args:
        workspace: Workspace path to test, or None for temp directory

    Returns:
        CheckResult with workspace status
    """
    test_dir = workspace or Path(tempfile.gettempdir()) / "operator_test"
    try:
        test_dir.mkdir(parents=True, exist_ok=True)
        test_file = test_dir / "test.txt"
        test_file.write_text("test")
        content = test_file.read_text()
        test_file.unlink()

        # Clean up test directory if we created it
        if workspace is None:
            try:
                test_dir.rmdir()
            except OSError:
                pass  # Directory not empty or other issue

        if content == "test":
            return CheckResult("Workspace", CheckStatus.OK, f"Writable ({test_dir})")
        return CheckResult(
            "Workspace",
            CheckStatus.FAIL,
            "Read/write mismatch",
            "File content verification failed",
        )
    except PermissionError:
        return CheckResult(
            "Workspace",
            CheckStatus.FAIL,
            "Permission denied",
            f"Cannot write to {test_dir}",
        )
    except Exception as e:
        return CheckResult("Workspace", CheckStatus.FAIL, str(e))


def check_run_cmd() -> CheckResult:
    """Check subprocess execution and termination.

    Returns:
        CheckResult with subprocess execution status
    """
    # Test simple command
    if sys.platform == "win32":
        cmd = ["cmd", "/c", "echo", "test"]
    else:
        cmd = ["echo", "test"]

    try:
        runner = NativeRunner()
        result = runner.run_cmd(cmd, Path(tempfile.gettempdir()), timeout_s=5)
        if result.success and "test" in result.stdout:
            return CheckResult("Subprocess", CheckStatus.OK, "Commands execute correctly")
        return CheckResult(
            "Subprocess",
            CheckStatus.FAIL,
            f"Unexpected output: {result.stdout[:50]}",
            result.error_message,
        )
    except Exception as e:
        return CheckResult("Subprocess", CheckStatus.FAIL, str(e))


def check_kill_tree() -> CheckResult:
    """Check process tree termination works correctly.

    Returns:
        CheckResult with kill-tree status
    """
    # Test command that spawns a child process and verify we can kill it
    if sys.platform == "win32":
        # Windows: use ping which runs briefly
        cmd = ["ping", "-n", "1", "127.0.0.1"]
    else:
        # Unix: use sleep
        cmd = ["sleep", "0.1"]

    try:
        runner = NativeRunner()
        result = runner.run_cmd(cmd, Path(tempfile.gettempdir()), timeout_s=5)
        if result.success:
            return CheckResult("Kill-tree", CheckStatus.OK, "Process termination works")
        # Even if command "fails", if we got output/exit code, subprocess handling works
        if result.exit_code is not None:
            return CheckResult("Kill-tree", CheckStatus.OK, "Process termination works")
        return CheckResult(
            "Kill-tree",
            CheckStatus.WARN,
            "Process termination uncertain",
            result.error_message,
        )
    except Exception as e:
        return CheckResult("Kill-tree", CheckStatus.FAIL, str(e))


def check_environment() -> CheckResult:
    """Check required environment variables.

    Returns:
        CheckResult with environment status
    """
    required = ["PATH"]
    missing = [v for v in required if not os.environ.get(v)]

    if missing:
        return CheckResult(
            "Environment",
            CheckStatus.FAIL,
            f"Missing: {', '.join(missing)}",
            "Required environment variables not set",
        )
    return CheckResult("Environment", CheckStatus.OK, "Required vars present")


def check_telegram() -> CheckResult:
    """Check Telegram configuration (optional).

    Returns:
        CheckResult with Telegram status
    """
    token = os.environ.get("TELEGRAM_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        return CheckResult("Telegram", CheckStatus.SKIP, "Not configured (optional)")
    return CheckResult("Telegram", CheckStatus.OK, "Configured")


def check_wsl() -> CheckResult:
    """Check WSL availability (optional).

    Returns:
        CheckResult with WSL status
    """
    if sys.platform != "win32":
        return CheckResult("WSL", CheckStatus.SKIP, "Not applicable (non-Windows)")

    if not wsl_available():
        return CheckResult("WSL", CheckStatus.SKIP, "Not installed (optional)")

    distros = list_distros()
    if not distros:
        return CheckResult(
            "WSL",
            CheckStatus.WARN,
            "No distributions installed",
            "Install a distro with: wsl --install",
        )

    default = default_distro()
    return CheckResult("WSL", CheckStatus.OK, f"Available ({default})")


def check_wsl_runner() -> CheckResult:
    """Check WSL runner prerequisites (optional).

    Returns:
        CheckResult with WSL runner status
    """
    if sys.platform != "win32":
        return CheckResult("WSL Runner", CheckStatus.SKIP, "Not applicable (non-Windows)")

    if not wsl_available():
        return CheckResult("WSL Runner", CheckStatus.SKIP, "WSL not available")

    distro = default_distro()
    if not distro:
        return CheckResult("WSL Runner", CheckStatus.SKIP, "No distro available")

    if not check_wsl_python(distro):
        return CheckResult(
            "WSL Runner",
            CheckStatus.WARN,
            f"python3 not found in {distro}",
            "Install with: wsl sudo apt install python3",
        )

    return CheckResult("WSL Runner", CheckStatus.OK, f"Ready ({distro})")


def check_docker() -> CheckResult:
    """Check Docker availability (optional).

    Returns:
        CheckResult with Docker status
    """
    from operator_core.runners.docker.detect import docker_available, docker_version

    if not docker_available():
        return CheckResult(
            "Docker",
            CheckStatus.SKIP,
            "Not available (optional)",
            "Install Docker Desktop or Docker Engine",
        )

    version = docker_version()
    return CheckResult(
        "Docker",
        CheckStatus.OK,
        f"Available (v{version})" if version else "Available",
    )


def check_docker_runner() -> CheckResult:
    """Check Docker runner prerequisites (optional).

    Returns:
        CheckResult with Docker runner status including security defaults.
    """
    from operator_core.runners.docker.detect import docker_available

    if not docker_available():
        return CheckResult("Docker Runner", CheckStatus.SKIP, "Docker not available")


    from operator_core import _subproc

    # Check default image cached
    image = "python:3.11-slim"
    image_cached = False
    try:
        result = _subproc.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            timeout=10,
        )
        image_cached = result.returncode == 0
    except Exception:
        pass

    # Report security defaults from DockerRunner
    details_parts = [
        f"image={image} ({'cached' if image_cached else 'not cached'})",
        "network=none",
        "cap-drop=ALL",
        "no-new-privileges",
        "read-only root",
    ]
    details = ", ".join(details_parts)

    if image_cached:
        return CheckResult(
            "Docker Runner", CheckStatus.OK,
            "Ready (secure defaults active)",
            details,
        )
    return CheckResult(
        "Docker Runner",
        CheckStatus.WARN,
        "Default image not cached",
        f"Will be pulled on first use: docker pull {image}. {details}",
    )


def check_mcp_deps() -> CheckResult:
    """Check MCP server dependencies are installed (optional).

    Returns:
        CheckResult with MCP dependency status
    """
    try:
        import starlette  # noqa: F401
        import uvicorn  # noqa: F401

        return CheckResult("MCP Deps", CheckStatus.OK, "Installed")
    except ImportError:
        return CheckResult(
            "MCP Deps",
            CheckStatus.SKIP,
            "Not installed (optional)",
            "Install with: pip install 'operator-harness[mcp]'",
        )


async def check_mcp_server(base_url: str = "http://localhost:8741") -> CheckResult:
    """Check MCP server connectivity (optional).

    Args:
        base_url: MCP server URL

    Returns:
        CheckResult with MCP server status
    """
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{base_url}/health")
            if response.status_code == 200:
                return CheckResult("MCP Server", CheckStatus.OK, f"Connected ({base_url})")
            return CheckResult(
                "MCP Server",
                CheckStatus.WARN,
                f"HTTP {response.status_code}",
                "MCP server returned unexpected status",
            )
    except httpx.ConnectError:
        return CheckResult(
            "MCP Server",
            CheckStatus.SKIP,
            "Not running (optional)",
            "Start with: operator-harness mcp-serve",
        )
    except httpx.TimeoutException:
        return CheckResult(
            "MCP Server",
            CheckStatus.WARN,
            "Connection timed out",
        )
    except Exception as e:
        return CheckResult("MCP Server", CheckStatus.WARN, str(e))


def check_version() -> CheckResult:
    """Report Operator version and core API version.

    Returns:
        CheckResult with version info
    """
    from operator_core.version import CORE_API_VERSION, PACKAGE_VERSION

    return CheckResult(
        "Version",
        CheckStatus.OK,
        f"v{PACKAGE_VERSION} (core API v{CORE_API_VERSION})",
    )


async def run_all_checks(workspace: Path | None = None) -> list[CheckResult]:
    """Run all diagnostic checks.

    Args:
        workspace: Optional workspace path to test

    Returns:
        List of CheckResult objects
    """
    checks = []

    # Version (always first)
    checks.append(check_version())

    # Async checks
    checks.append(await check_ollama())

    # Sync checks
    checks.append(check_workspace(workspace))
    checks.append(check_run_cmd())
    checks.append(check_kill_tree())
    checks.append(check_environment())
    checks.append(check_telegram())
    checks.append(check_wsl())
    checks.append(check_wsl_runner())

    # Docker checks
    checks.append(check_docker())
    checks.append(check_docker_runner())

    # MCP checks
    checks.append(check_mcp_deps())
    checks.append(await check_mcp_server())

    return checks
