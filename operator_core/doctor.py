"""Diagnostic checks for Operator."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import httpx

from operator_core.provider.factory import DEFAULT_MODEL
from operator_core.runners import NativeRunner
from operator_core.runners.detect import (
    check_wsl_python,
    default_distro,
    list_distros,
    wsl_available,
)

DEFAULT_OLLAMA_MODEL = DEFAULT_MODEL.removeprefix("ollama/")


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
                tags = await client.get(f"{base_url}/api/tags")
                installed = {model.get("name") for model in tags.json().get("models", [])}
                if DEFAULT_OLLAMA_MODEL not in installed:
                    return CheckResult(
                        "Ollama",
                        CheckStatus.WARN,
                        f"Connected (v{version}); default model {DEFAULT_OLLAMA_MODEL} is not installed",
                        f"Run: ollama pull {DEFAULT_OLLAMA_MODEL}, or pass --model",
                    )
                return CheckResult("Ollama", CheckStatus.OK, f"Connected (v{version})")
            return CheckResult(
                "Ollama",
                CheckStatus.FAIL,
                f"HTTP {response.status_code}",
                "Unexpected response from Ollama server",
            )
    except httpx.ConnectError:
        if os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"):
            return CheckResult("Ollama", CheckStatus.SKIP, "Not running (an API key is set, so optional)")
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
    test_dir = workspace if workspace is not None else Path(tempfile.gettempdir())
    try:
        test_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8", dir=test_dir) as probe:
            probe.write("test")
            probe.seek(0)
            content = probe.read()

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
        result = _run_native_probe(cmd, Path(tempfile.gettempdir()), timeout_s=5)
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


def _run_native_probe(cmd: list[str], workspace: Path, timeout_s: float):
    runner = NativeRunner()
    try:
        return runner.run_cmd(cmd, workspace, timeout_s=timeout_s)
    finally:
        if runner.close() is not True:
            raise RuntimeError("Runner cleanup was not confirmed")


def _process_alive(pid: int) -> bool:
    """Check process state without treating inspection errors as termination."""
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel.WaitForSingleObject.restype = ctypes.c_uint32
        kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if not handle:
            error = ctypes.get_last_error()
            if error == 87:
                return False
            raise ctypes.WinError(error)
        try:
            status = kernel.WaitForSingleObject(handle, 0)
            if status == 0:
                return False
            if status == 0x102:
                return True
            raise OSError("Could not inspect probe process")
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if sys.platform.startswith("linux") and Path("/proc/self/stat").exists():
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        except FileNotFoundError:
            return False
        if stat[stat.rfind(")") + 2:].startswith("Z "):
            return False
    return True


def check_kill_tree() -> CheckResult:
    """Observe whether a background child survives its completed command."""
    child = (
        "import os,pathlib,time; "
        "p=pathlib.Path('child.pid.tmp'); p.write_text(str(os.getpid())); "
        "p.replace('child.pid'); time.sleep(15)"
    )
    parent = (
        "import pathlib,subprocess,sys,time\n"
        f"subprocess.Popen([sys.executable,'-c',{child!r}], stdin=subprocess.DEVNULL, "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
        "creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))\n"
        "p=pathlib.Path('child.pid'); deadline=time.monotonic()+3\n"
        "while not p.exists() and time.monotonic()<deadline:\n"
        "    time.sleep(0.01)\n"
        "sys.exit(0 if p.exists() else 1)\n"
    )
    try:
        with tempfile.TemporaryDirectory(prefix="operator-doctor-") as directory:
            workspace = Path(directory)
            started = time.monotonic()
            result = _run_native_probe([sys.executable, "-c", parent], workspace, timeout_s=5)
            if not result.success or time.monotonic() - started >= 10:
                return CheckResult("Kill-tree", CheckStatus.FAIL, "Process-tree probe failed")
            pid = int((workspace / "child.pid").read_text(encoding="ascii"))
            if pid <= 0 or pid == os.getpid():
                raise ValueError("Invalid probe process ID")
            deadline = time.monotonic() + 1
            while _process_alive(pid):
                if time.monotonic() >= deadline:
                    return CheckResult("Kill-tree", CheckStatus.FAIL, "Background child survived cleanup")
                time.sleep(0.02)
        return CheckResult("Kill-tree", CheckStatus.OK, "Background child terminated",
                           "Tests one native child after its parent exits.")
    except Exception as exc:
        return CheckResult("Kill-tree", CheckStatus.FAIL, f"Process-tree probe failed ({type(exc).__name__})")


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

    return CheckResult("WSL Runner", CheckStatus.OK, f"Prerequisites found ({distro})",
                       "Runner execution was not tested.")


def check_docker() -> CheckResult:
    """Check Docker availability (optional).

    Returns:
        CheckResult with Docker status
    """
    from operator_core.runners.docker.detect import docker_available, docker_version

    if not docker_available():
        if shutil.which("docker"):
            return CheckResult(
                "Docker",
                CheckStatus.SKIP,
                "CLI found; no Linux container daemon reachable (optional)",
                "Start Docker in Linux-container mode, or check the CLI and connection settings",
            )
        return CheckResult(
            "Docker",
            CheckStatus.SKIP,
            "CLI not found (optional)",
            "Install Docker Desktop or Docker Engine and ensure docker is on PATH",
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
    from operator_core import _subproc
    from operator_core.runners.docker.ctl import DEFAULT_IMAGE as image
    from operator_core.runners.docker.detect import docker_available

    if not docker_available():
        return CheckResult("Docker Runner", CheckStatus.SKIP, "Docker not available")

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
        f"image={image} ({'cached' if image_cached else 'not confirmed'})",
        "network=none",
        "cap-drop=ALL",
        "no-new-privileges",
        "read-only root",
    ]
    details = "Runner execution was not tested. Defaults: " + ", ".join(details_parts)

    if image_cached:
        return CheckResult(
            "Docker Runner", CheckStatus.OK,
            "Daemon and image available",
            details,
        )
    return CheckResult(
        "Docker Runner",
        CheckStatus.WARN,
        "Default image not confirmed",
        f"Check or pull: docker pull {image}. {details}",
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
            "From a checkout, install with: pipx install '.[mcp]'",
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
    checks.append(check_wsl())
    checks.append(check_wsl_runner())

    # Docker checks
    checks.append(check_docker())
    checks.append(check_docker_runner())

    # MCP checks
    checks.append(check_mcp_deps())
    checks.append(await check_mcp_server())

    return checks
