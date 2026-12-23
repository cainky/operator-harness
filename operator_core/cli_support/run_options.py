"""Validation and resolution of the `run` command options before anything starts."""

from __future__ import annotations

import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

import typer

from operator_core.cli_support.ci_preset import CIPresetError, RunOptions, apply_ci_preset
from operator_core.engine.checks import validate_done_checks
from operator_core.policy import Mode
from operator_core.tools.command import command_problem


def _parse_mode(mode_str: str, yes_flag: bool) -> Mode:
    """Parse the mode without treating an invalid value as normal."""
    parsed = Mode(mode_str.lower())
    return Mode.YOLO if yes_flag else parsed


def _split_check_command(command: str, *, runner_type: str | None = None) -> list[str]:
    """Parse check argv using the selected runner's platform conventions."""
    if "\x00" in command:
        raise ValueError("command must not contain NUL bytes")
    try:
        command.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("command must be valid Unicode text") from exc
    if sys.platform != "win32" or (runner_type or "native").lower() in {"docker", "wsl"}:
        return shlex.split(command)
    import ctypes
    from ctypes import wintypes

    shell = ctypes.WinDLL("shell32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    split = shell.CommandLineToArgvW
    split.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int))
    split.restype = ctypes.POINTER(wintypes.LPWSTR)
    kernel.LocalFree.argtypes = (ctypes.c_void_p,)
    kernel.LocalFree.restype = ctypes.c_void_p
    count = ctypes.c_int()
    # A dummy program name avoids the Windows parser's special argv[0] rules.
    args = split("operator " + command, ctypes.byref(count))
    if not args:
        raise ValueError("could not parse command")
    try:
        return [args[i] for i in range(1, count.value)]
    finally:
        kernel.LocalFree(args)


def parse_done_checks(raw_checks: list[str], runner_type: str | None) -> list[list[str]]:
    """Split and validate every --check command; exit with an error if one is invalid."""
    done_checks: list[list[str]] = []
    for raw_check in raw_checks:
        try:
            argv = validate_done_checks([_split_check_command(raw_check, runner_type=runner_type)])[0]
        except ValueError as exc:
            typer.echo(f"Error: invalid --check: {exc}", err=True)
            raise typer.Exit(code=1)
        # A check that cannot start can never pass; say so before the model works for minutes.
        problem = command_problem(argv) if (runner_type or "native").lower() == "native" else None
        if problem is not None:
            typer.echo(f"Error: --check cannot run: {problem}", err=True)
            raise typer.Exit(code=1)
        done_checks.append(argv)
    return done_checks


@dataclass
class RunSettings:
    """Options of `run` after the CI preset, mode and tier rules were applied."""

    runner_type: str | None
    json_output: bool
    max_steps: int
    timeout: int
    execution_mode: Mode
    tier: str | None


def resolve_run_settings(
    *,
    ci: bool,
    runner_type: str | None,
    mode: str,
    yes: bool,
    json_output: bool,
    max_steps: int,
    timeout: int,
    max_steps_explicit: bool,
    timeout_explicit: bool,
    tier: str | None,
    docker_network: str,
    docker_readonly: bool,
    docker_allow_root: bool,
    check_count: int,
) -> RunSettings:
    """Apply the CI preset, mode and tier rules; exit with an error message on conflicts."""
    # Apply CI preset if requested
    if ci:
        opts = RunOptions(
            ci=True,
            runner_type=runner_type,
            mode=mode,
            yes=yes,
            json_output=json_output,
            max_steps=max_steps,
            timeout=timeout,
        )
        try:
            opts = apply_ci_preset(
                opts,
                max_steps_explicit=max_steps_explicit,
                timeout_explicit=timeout_explicit,
            )
        except CIPresetError as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(code=1)

        # Apply preset results back
        runner_type = opts.runner_type or "docker"
        mode = opts.mode
        yes = opts.yes
        json_output = opts.json_output
        max_steps = opts.max_steps
        timeout = opts.timeout

    # Parse mode. A typo must not silently downgrade "safe" to "normal".
    try:
        execution_mode = _parse_mode(mode, yes)
    except ValueError:
        typer.echo(f"Error: unknown --mode {mode!r} (use normal, safe or yolo)", err=True)
        raise typer.Exit(code=1)
    if yes and mode.lower() == "safe":
        typer.echo("Error: --yes (YOLO) and --mode safe are contradictory", err=True)
        raise typer.Exit(code=1)
    if mode.lower() == "yolo" and not yes:
        typer.echo("Error: --mode yolo needs --yes to confirm", err=True)
        raise typer.Exit(code=1)
    if execution_mode == Mode.YOLO and (tier or "").lower() != "isolated":
        typer.echo("Error: yolo requires --tier isolated", err=True)
        raise typer.Exit(code=1)

    if tier is not None:
        from operator_core.tiers import TierError, resolve_tier
        try:
            resolved = resolve_tier(
                tier,
                runner_type=runner_type,
                docker_network=docker_network,
                yolo=execution_mode == Mode.YOLO,
                check_count=check_count,
            )
        except TierError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1)
        tier = resolved.tier
        runner_type = resolved.runner_type
        if tier in ("standard", "contained", "isolated") and execution_mode != Mode.YOLO:
            execution_mode = Mode.SAFE
        if tier in ("contained", "isolated") and (not docker_readonly or docker_allow_root):
            typer.echo(f"Error: --tier {tier} requires a read-only container root and non-root execution", err=True)
            raise typer.Exit(code=1)
    return RunSettings(
        runner_type=runner_type, json_output=json_output, max_steps=max_steps,
        timeout=timeout, execution_mode=execution_mode, tier=tier,
    )


def validate_isolated_options(tier: str | None, workspace: Path | None, patch_out: Path | None) -> None:
    """Check --workspace/--patch-out against --tier; exit with an error if they do not fit."""
    if tier == "isolated":
        if workspace is None or not workspace.is_dir():
            typer.echo("Error: --tier isolated needs an existing --workspace", err=True)
            raise typer.Exit(code=1)
        if patch_out is None:
            typer.echo("Error: --tier isolated requires --patch-out", err=True)
            raise typer.Exit(code=1)
        if patch_out.exists() or patch_out.resolve().is_relative_to(workspace.resolve()):
            typer.echo("Error: --patch-out must be a new file outside the workspace", err=True)
            raise typer.Exit(code=1)
        if not patch_out.absolute().parent.is_dir():
            typer.echo("Error: --patch-out parent directory must exist", err=True)
            raise typer.Exit(code=1)
    elif patch_out is not None:
        typer.echo("Error: --patch-out requires --tier isolated", err=True)
        raise typer.Exit(code=1)
