"""Runner selection for the `run` command."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

import typer

from operator_core.runners import Runner
from operator_core.tools.command import COMMAND_FAILED

_FIND_MODULE = (
    "import sys; from importlib.util import find_spec; "
    "sys.exit(find_spec(sys.argv[1].partition('.')[0]) is None)"
)


def docker_user_for_tier(tier: str | None) -> str | None:
    """Container user for tiers that must not run as root, when the host would map to root."""
    return (
        "65534:65534"
        if tier in ("contained", "isolated")
        and (sys.platform == "win32" or getattr(os, "getuid", lambda: 0)() == 0)
        else None
    )


def create_runner(
    runner_type: str,
    *,
    ci: bool,
    wsl_distro: str | None,
    docker_image: str,
    docker_network: str,
    docker_cpus: str | None,
    docker_mem: str | None,
    docker_pids: int | None,
    docker_readonly: bool,
    docker_allow_root: bool,
    docker_user: str | None,
) -> Runner:
    """Build the wsl or docker runner; exit with an error if it cannot start.

    The native runner is created by the caller.
    """
    runner: Runner
    if runner_type.lower() == "wsl":
        if sys.platform != "win32":
            typer.echo("Error: WSL runner only available on Windows", err=True)
            raise typer.Exit(code=1)
        try:
            from operator_core.runners.wsl import WSLRunner
            runner = WSLRunner(distro=wsl_distro)
        except Exception as e:
            typer.echo(f"Error: Failed to initialize WSL runner: {e}", err=True)
            raise typer.Exit(code=1)
    elif runner_type.lower() == "docker":
        try:
            from operator_core.runners.docker import DockerRunner
            runner = DockerRunner(
                image=docker_image,
                network=docker_network,
                cpus=docker_cpus,
                memory=docker_mem,
                pids_limit=docker_pids,
                readonly_root=docker_readonly,
                allow_root=docker_allow_root,
                user=docker_user,
            )
        except Exception as e:
            if ci:
                typer.echo(
                    f"Error: Docker required for --ci mode but unavailable: {e}\n"
                    "Use --runner native explicitly if you accept reduced isolation,\n"
                    "or run 'operator-harness doctor' to diagnose.",
                    err=True,
                )
            else:
                typer.echo(f"Error: Failed to initialize Docker runner: {e}", err=True)
            raise typer.Exit(code=1)
    else:
        typer.echo(f"Error: Unknown runner type: {runner_type}", err=True)
        raise typer.Exit(code=1)
    return runner


def missing_node_modules(runner: Runner, source: Path, workspace: Path) -> bool:
    """Whether a project with dependencies left out of the copy finds none in the image either."""
    if not (source / "node_modules").is_dir():
        return False
    probe = runner.run_cmd(["sh", "-c", "test -d /node_modules"], workspace)
    return probe.error_code == COMMAND_FAILED


def container_check_problem(
    runner: Runner, checks: Sequence[Sequence[str]], workspace: Path, image: str
) -> str | None:
    """Name the first check program the image lacks, before the model works for minutes."""
    probes: dict[str, list[str]] = {}
    for argv in checks:
        name = argv[0]
        if "/" not in name:
            probes.setdefault(name, ["sh", "-c", 'command -v "$1"', "sh", name])
        if name in ("python", "python3") and len(argv) > 2 and argv[1] == "-m":
            probes.setdefault(f"Python module {argv[2]}", [name, "-c", _FIND_MODULE, argv[2]])
    for shown, command in probes.items():
        probe = runner.run_cmd(command, workspace)
        if probe.error_code == COMMAND_FAILED:
            return f"{shown} is not in the Docker image {image}. Pass --docker-image with your test tools"
        if not probe.success:
            return probe.error_message or "the container could not start"
    return None
