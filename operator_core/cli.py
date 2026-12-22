"""CLI entry point for operator."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import math
import os
import secrets
import shlex
import subprocess
import sys
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.text import Text

from operator_core._async_cleanup import await_cleanup, retry_cleanup
from operator_core.chat.budgets import ProviderBudget
from operator_core.engine import AgentEngine, BudgetConfig, ExitCode
from operator_core.engine.checks import DEFAULT_CHECK_TIMEOUT_S, validate_done_checks
from operator_core.events import reset_event_counter
from operator_core.isolated_workspace import IsolatedWorkspace, IsolationError, apply_isolated_patch
from operator_core.paycheck_signer import PaycheckSigner
from operator_core.policy import Mode, PolicyEngine
from operator_core.policy.display import visible_lines
from operator_core.provider.factory import create_provider
from operator_core.provider.text_tool_fallback import validate_text_tool_fallback
from operator_core.run_log import RunLog, validate_run_id
from operator_core.runners import NativeRunner, Runner
from operator_core.runners.docker import DockerRunnerError
from operator_core.spend import MockLedgerSigner, SignerBackend, signer_cleanup_confirmed
from operator_core.workspace_guard import dangerous_workspace_reason

log = logging.getLogger(__name__)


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


class CIPresetError(Exception):
    """Conflict between --ci and other flags."""


# CI budget defaults (tight but reasonable for automated jobs)
CI_MAX_STEPS = 20
CI_TIMEOUT = 300  # 5 minutes
MAX_CLI_TIMEOUT_S = 2_147_483_647  # Keep runner and event-loop deadlines within signed 32-bit seconds.


@dataclass
class RunOptions:
    """Parsed run command options (pre-preset)."""

    ci: bool = False
    runner_type: str | None = None  # None = not given on the command line
    mode: str = "normal"
    yes: bool = False
    json_output: bool = False
    max_steps: int = 50
    timeout: int = 600


def apply_ci_preset(
    opts: RunOptions, *, max_steps_explicit: bool = False, timeout_explicit: bool = False,
) -> RunOptions:
    """Apply CI preset defaults and validate invariants.

    Hard invariants (always forced):
    - mode=safe
    - json_output=True (non-interactive)
    - runner_type=docker (unless explicitly overridden)

    Tight defaults (applied if user didn't set them):
    - max_steps=20
    - timeout=300

    Conflicts (raised as CIPresetError):
    - --ci + --yes: contradictory (CI is non-interactive, YOLO requires trust)
    - --ci + --mode yolo: contradictory

    Warnings (logged to stderr):
    - --ci + --runner native|wsl: weaker isolation than docker

    Args:
        opts: Current parsed options.

    Returns:
        Modified options with CI preset applied.

    Raises:
        CIPresetError: On conflicting flags.
    """
    if not opts.ci:
        return opts

    # Conflict detection
    if opts.yes:
        raise CIPresetError("--ci and --yes are contradictory: CI is non-interactive and safe-by-default")

    try:
        Mode(opts.mode.lower())
    except ValueError as exc:
        raise CIPresetError(f"unknown --mode {opts.mode!r} (use normal, safe or yolo)") from exc

    if opts.mode.lower() == "yolo":
        raise CIPresetError("--ci and --mode yolo are contradictory: CI requires safe mode")

    # Force invariants
    opts.mode = "safe"
    opts.json_output = True

    # Runner: docker unless the user explicitly picked another one.
    if opts.runner_type is None:
        opts.runner_type = "docker"
    elif opts.runner_type.lower() != "docker":
        # User explicitly chose non-docker runner
        log.warning(
            "CI preset recommends --runner docker for full isolation; "
            "running with --runner %s has weaker sandboxing",
            opts.runner_type,
        )

    # Tight budget defaults (only if user didn't override from CLI defaults)
    if not max_steps_explicit and opts.max_steps == 50:  # CLI default
        opts.max_steps = CI_MAX_STEPS
    if not timeout_explicit and opts.timeout == 600:  # CLI default
        opts.timeout = CI_TIMEOUT

    return opts


app = typer.Typer(
    name="operator-harness",
    help="Local-first AI agent runtime",
    no_args_is_help=True,
)

# Console for human output (stderr in JSON mode)
console = Console()


def _status_glyphs(encoding: str | None) -> tuple[str, str, str]:
    """Check/cross/circle glyphs, or ASCII when the console can't encode them."""
    glyphs = ("\u2713", "\u2717", "\u25cb")
    try:
        "".join(glyphs).encode(encoding or "ascii")
    except (LookupError, UnicodeEncodeError):
        return ("+", "x", "-")
    return glyphs


def _version_callback(value: bool) -> None:
    if value:
        from operator_core.version import CORE_API_VERSION, PACKAGE_VERSION

        typer.echo(f"operator-harness {PACKAGE_VERSION} (core API v{CORE_API_VERSION})")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        False, "--version", callback=_version_callback, is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    """Local-first AI agent runtime"""


def _generate_run_id() -> str:
    """Generate a unique run ID: timestamp plus a random suffix.

    The timestamp alone has one-second resolution, so two runs started in the same
    second (parallel CI jobs, a script looping over tasks) would share a run directory
    and interleave their run.jsonl.
    """
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"


def _print_log_text(text: str) -> None:
    """Print run-log-derived text (model output, commands) as plain, escaped text.

    Logs hold model-chosen strings; printed as Rich markup or with raw escape
    sequences they could hide or redraw lines in front of the person auditing them.
    """
    console.print(Text(visible_lines(text)), highlight=False)


def _make_confirmation_callback(json_output: bool, out: Console):
    """The approval prompt used by `run`."""

    async def confirmation_callback(tool: str, message: str) -> bool:
        if json_output:
            # In JSON mode, emit prompt_skipped event to stdout
            event = {
                "event": "prompt_skipped",
                "tool": tool,
                "message": message,
            }
            print(json.dumps(event), flush=True)
            return False

        # Plain text only: model-chosen values must not be read as Rich markup.
        out.print(Text(visible_lines(message), style="yellow"))
        response = typer.prompt("Allow? (y/n)", default="n")
        return response.lower() in ("y", "yes")

    return confirmation_callback


def _create_workspace(base: Path | None) -> Path:
    """Create or validate workspace directory."""
    if base:
        workspace = Path(os.path.abspath(base))
        reason = dangerous_workspace_reason(workspace)
        if reason:
            typer.echo(
                f"Error: refusing workspace {workspace}: {reason}. Use a project folder.",
                err=True,
            )
            raise typer.Exit(code=2)
        workspace = workspace.resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        return workspace

    # Create timestamped workspace in current directory
    workspace = Path.cwd() / f".agent_workspace_{_generate_run_id()}"
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def _parse_mode(mode_str: str, yes_flag: bool) -> Mode:
    """Parse the mode without treating an invalid value as normal."""
    parsed = Mode(mode_str.lower())
    return Mode.YOLO if yes_flag else parsed


def _close_unstarted_resources(*runners: object | None, signer: object | None = None) -> None:
    """Close startup resources, retrying only unconfirmed cleanup."""
    seen: set[int] = set()
    retry_closers: list[Callable[[], object]] = []
    for resource, require_confirmation in [*((runner, True) for runner in runners), (signer, False)]:
        if resource is None or id(resource) in seen:
            continue
        seen.add(id(resource))
        try:
            close = getattr(resource, "close", None)
        except Exception as exc:
            log.warning("Startup resource cleanup failed: %s", type(exc).__name__)
            retry_closers.append(lambda resource=resource: getattr(resource, "close")())
            continue
        if not callable(close):
            if require_confirmation:
                log.warning("Startup resource cleanup could not be confirmed")
            continue
        try:
            result = close()
            if not (result is True if require_confirmation else signer_cleanup_confirmed(resource, result)):
                log.warning("Startup resource cleanup could not be confirmed")
                retry_closers.append(close)
        except Exception as exc:
            log.warning("Startup resource cleanup failed: %s", type(exc).__name__)
            retry_closers.append(close)
    retry_cleanup(retry_closers)


async def _run_agent(
    task: str,
    workspace: Path,
    model: str,
    mode: Mode,
    max_steps: int,
    timeout: int,
    json_output: bool,
    runs_dir: Path,
    runner: Runner | None = None,
    check_runner: Runner | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    text_tool_fallback: str = "auto",
    allow_sensitive: bool = False,
    redact_artifacts: bool = False,
    max_spend_usd: float | None = None,
    spend_backend: str = "mock",
    paycheck_server: Path | None = None,
    done_checks: list[list[str]] | None = None,
    max_check_rounds: int = 3,
    tier: str | None = None,
    finalize_success: Callable[[], None] | None = None,
    max_context_tokens: int = BudgetConfig.max_context_tokens,
    max_output_tokens: int = BudgetConfig.max_output_tokens,
    prepare_check_workspace: Callable[[], Path] | None = None,
    runner_type: str | None = None,
    source_workspace: Path | None = None,
) -> int:
    """Run the agent engine."""
    provider = None
    run_log = None
    signer: SignerBackend | None = None
    engine_started = False
    exit_code: ExitCode | None = None
    provider_close_attempted = False

    async def close_provider() -> None:
        nonlocal provider_close_attempted
        if provider_close_attempted or provider is None:
            return
        _, error, cancelled = await await_cleanup(provider.close())
        provider_close_attempted = True
        if cancelled:
            raise asyncio.CancelledError
        if isinstance(error, asyncio.CancelledError):
            raise RuntimeError("Provider cleanup was cancelled") from error
        if error is not None:
            raise error

    try:
        reset_event_counter()
        run_id = _generate_run_id()
        provider, model_name = create_provider(model=model, base_url=base_url, api_key=api_key)
        policy = PolicyEngine(mode=mode, interactive=not json_output)
        budget = BudgetConfig(max_steps=max_steps, max_wall_time_s=timeout,
                              max_spend_usd=max_spend_usd, max_context_tokens=max_context_tokens,
                              max_output_tokens=max_output_tokens)
        config = {
            "task": task, "model": model, "mode": mode.value, "workspace": str(workspace),
            "max_steps": max_steps, "max_tool_calls": budget.max_tool_calls, "timeout": timeout,
            "max_context_tokens": max_context_tokens, "max_output_tokens": max_output_tokens,
            "allow_sensitive": allow_sensitive, "redact_artifacts": redact_artifacts,
            "text_tool_fallback": text_tool_fallback,
        }
        if runner_type is not None:
            config["runner"] = runner_type
        elif runner is None:
            config["runner"] = "native"
        if runner_type == "docker" and runner is not None:
            config["docker_network"] = runner.network
            config["docker_readonly_root"] = runner.readonly_root
            config["docker_allow_root"] = runner.allow_root
            if done_checks:
                check_backend = check_runner if check_runner is not None else runner
                config["check_workspace_readonly"] = check_backend.readonly_workspace
        if max_spend_usd is not None:
            config["max_spend_usd"] = max_spend_usd
        if tier:
            config["tier"] = tier
        if source_workspace is not None:
            config["source_workspace"] = str(source_workspace)
        if done_checks:
            # Do not persist check arguments, which may contain credentials.
            config["done_check_count"] = len(done_checks)
            config["max_check_rounds"] = max_check_rounds
            config["check_timeout_s"] = DEFAULT_CHECK_TIMEOUT_S

        run_log = RunLog(runs_dir=runs_dir, run_id=run_id, config=config,
                         echo=sys.stdout if json_output else None)
        if max_spend_usd is not None:
            signer = (
                PaycheckSigner(max_spend_usd, ["node", str(paycheck_server)])
                if spend_backend == "paycheck" and paycheck_server is not None
                else MockLedgerSigner(cap_usd=max_spend_usd)
            )

        engine = AgentEngine(
            provider=provider, workspace=workspace, run_log=run_log, policy=policy,
            budget=budget, model=model_name,
            confirmation_callback=_make_confirmation_callback(json_output, console),
            runner=runner, check_runner=check_runner, prepare_check_workspace=prepare_check_workspace,
            text_tool_fallback=text_tool_fallback,
            allow_sensitive=allow_sensitive, redact_artifacts=redact_artifacts, signer=signer,
            done_checks=done_checks, max_check_rounds=max_check_rounds,
            finalize_success=finalize_success, before_finalize_success=close_provider,
            source_workspace=source_workspace,
        )
        # Run the agent
        if not json_output:
            console.print(f"[bold]Starting run {run_id}[/bold]")
            console.print(f"Workspace: {workspace}")
            console.print(f"Model: {model}")
            console.print(f"Mode: {mode.value}")

        engine_started = True  # The engine now owns runner and signer cleanup.
        exit_code = await engine.run(task)

        if not json_output:
            console.print(f"[bold]Run completed with exit code: {exit_code.value}[/bold]")

        return exit_code.value

    finally:
        active_exception = (sys.exc_info()[0] is not None or
                            (exit_code is not None and exit_code != ExitCode.SUCCESS))
        cleanup_cancelled = False
        # Before engine.run takes ownership, startup failures must close every
        # supplied resource. Preserve the startup error if cleanup also fails.
        if not engine_started:
            _, error, cleanup_cancelled = await await_cleanup(
                asyncio.to_thread(_close_unstarted_resources, check_runner, runner, signer=signer)
            )
            if error is not None:
                log.warning("Startup resource cleanup failed: %s", type(error).__name__)
        try:
            try:
                await close_provider()
            except Exception:
                if not active_exception and not cleanup_cancelled:
                    raise
                log.warning("Provider cleanup failed during startup or run")
        finally:
            if run_log is not None:
                _seal_run_log(run_log)
        if cleanup_cancelled:
            raise asyncio.CancelledError


def _seal_run_log(run_log: RunLog) -> None:
    """Print the log's chain head (stderr) and save it as an anchor outside the workspace.

    The printed line is the copy a model command cannot reach; keep it (terminal, CI
    log) to check the run later with ``replay --verify --expect-head``.
    """
    head = run_log.chain_head
    try:
        where = f"anchor: {run_log.seal()}"
    except (OSError, ValueError) as exc:
        where = f"anchor NOT saved: {type(exc).__name__}"
    typer.echo(f"run {run_log.run_id} log chain head {head} ({where})", err=True)


@app.command()
def run(
    task: str = typer.Argument(..., help="Task to execute (use '-' for stdin)"),
    workspace: Path | None = typer.Option(
        None, "--workspace", "-w", help="Workspace directory"
    ),
    model: str = typer.Option(
        "ollama/qwen2.5-coder:14b", "--model", "-m", help="Model to use"
    ),
    mode: str = typer.Option(
        "normal", "--mode", help="Execution mode: normal, safe, or yolo (yolo also needs --yes)"
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="YOLO: dangerous commands and caution payments prompt"
    ),
    ci: bool = typer.Option(
        False, "--ci", help="CI preset: docker runner, safe mode, non-interactive, tight budgets"
    ),
    max_steps: int | None = typer.Option(
        None, "--max-steps", min=1, help="Maximum number of steps (default 50; 20 with --ci)"
    ),
    timeout: int | None = typer.Option(
        None, "--timeout", min=1, max=MAX_CLI_TIMEOUT_S,
        help="Wall time limit in seconds (default 600; 300 with --ci)"
    ),
    max_context_tokens: int = typer.Option(
        BudgetConfig.max_context_tokens, "--context-tokens", min=1, max=MAX_CLI_TIMEOUT_S,
        help="Estimated context budget including response space (default 16000)"
    ),
    max_output_tokens: int = typer.Option(
        BudgetConfig.max_output_tokens, "--output-tokens", min=1, max=MAX_CLI_TIMEOUT_S,
        help="Response token cap; may be reduced to fit context (default 4096)"
    ),
    json_output: bool = typer.Option(
        False, "--json", help="JSONL output to stdout"
    ),
    continue_from: str | None = typer.Option(
        None, "--continue", help="Unsupported: start a new run instead"
    ),
    runner_type: str | None = typer.Option(
        None, "--runner",
        help="Command runner: native (default), wsl, or docker (default with --ci)",
    ),
    wsl_distro: str | None = typer.Option(
        None, "--wsl-distro", help="WSL distribution name (for --runner wsl)"
    ),
    docker_image: str = typer.Option(
        "python:3.11-slim", "--docker-image", help="Docker image (for --runner docker)"
    ),
    docker_network: str = typer.Option(
        "none", "--docker-network", help="Docker network mode: none, bridge, host (default none)"
    ),
    docker_cpus: str | None = typer.Option(
        "2", "--docker-cpus", help="Docker CPU limit (default: 2)"
    ),
    docker_mem: str | None = typer.Option(
        "2g", "--docker-mem", help="Docker memory limit (default: 2g)"
    ),
    docker_pids: int | None = typer.Option(
        512, "--docker-pids", help="Docker PID limit (default: 512)"
    ),
    docker_readonly: bool = typer.Option(
        True, "--docker-readonly/--no-docker-readonly", help="Read-only root filesystem (default true)"
    ),
    docker_allow_root: bool = typer.Option(
        False, "--docker-allow-root", help="Allow running as root inside container (default false)"
    ),
    base_url: str | None = typer.Option(
        None, "--base-url", help="Override provider base URL (e.g., http://homelab:11434)"
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", help="API key (falls back to env: OPENAI_API_KEY, ANTHROPIC_API_KEY)"
    ),
    text_tool_fallback: str = typer.Option(
        "auto", "--text-tool-fallback",
        help="Parse tool calls from text content: off, on, auto (default auto)"
    ),
    allow_sensitive: bool = typer.Option(
        False, "--allow-sensitive",
        help="Allow access to sensitive files (.env, *.pem, etc.)"
    ),
    redact_artifacts: bool = typer.Option(
        False, "--redact-artifacts",
        help="Scrub credentials (PEM, AWS keys, tokens) from command output"
    ),
    max_spend_usd: float | None = typer.Option(
        None, "--max-spend-usd", min=0.0,
        help="Enable the x402_pay tool with this USD cap (MOCK ledger: no real payments yet)",
    ),
    spend_backend: str = typer.Option(
        "mock", "--spend-backend",
        help="mock: in-memory prices (offline). paycheck: real pre-flight checks of x402 "
             "sellers through a local paycheck-mcp server; settlement is still a mock.",
    ),
    paycheck_server: Path | None = typer.Option(
        None, "--paycheck-server",
        help="Path to paycheck-mcp's dist/server.js (needs Node; for --spend-backend paycheck)",
    ),
    check: list[str] = typer.Option(
        [], "--check",
        help="Command the engine runs after the model calls finish (repeatable). "
             "All must exit 0, else the model is sent back to work. "
             "Windows native uses Windows quoting; Docker and WSL use POSIX quoting.",
    ),
    check_rounds: int = typer.Option(
        3, "--check-rounds", min=0,
        help="How many times a failed check sends the model back before the run ends as check_failed",
    ),
    tier: str | None = typer.Option(
        None, "--tier",
        help="Scrutiny tier: trusted, standard, contained, or isolated (patch output, yolo allowed)",
    ),
    patch_out: Path | None = typer.Option(
        None, "--patch-out", help="New patch file outside the workspace (required for isolated tier)"
    ),
    allow_host_payments: bool = typer.Option(
        False, "--allow-host-payments",
        help="Allow --max-spend-usd with --runner docker --docker-network none. "
             "Payments make HTTP requests from the HOST, outside the container's network.",
    ),
) -> None:
    """Execute a task."""
    if continue_from is not None:
        typer.echo("Error: --continue is not supported; start a new run instead", err=True)
        raise typer.Exit(code=1)
    try:
        validate_text_tool_fallback(text_tool_fallback)
    except ValueError:
        typer.echo("Error: --text-tool-fallback must be off, on, or auto", err=True)
        raise typer.Exit(code=1)
    # Handle stdin task
    actual_task = task
    if task == "-":
        actual_task = sys.stdin.read().strip()
        if not actual_task:
            typer.echo("Error: No task provided via stdin", err=True)
            raise typer.Exit(code=1)

    max_steps_explicit = max_steps is not None
    timeout_explicit = timeout is not None
    max_steps = 50 if max_steps is None else max_steps
    timeout = 600 if timeout is None else timeout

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
                check_count=len(check),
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
        if tier in ("contained", "isolated") and max_spend_usd is not None:
            typer.echo(f"Error: --tier {tier} does not allow host-side payments", err=True)
            raise typer.Exit(code=1)
    done_checks: list[list[str]] = []
    for raw_check in check:
        try:
            argv = validate_done_checks([_split_check_command(raw_check, runner_type=runner_type)])[0]
        except ValueError as exc:
            typer.echo(f"Error: invalid --check: {exc}", err=True)
            raise typer.Exit(code=1)
        done_checks.append(argv)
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

    if max_spend_usd is not None and not math.isfinite(max_spend_usd):
        typer.echo("Error: --max-spend-usd must be a finite number", err=True)
        raise typer.Exit(code=1)
    runner_type = runner_type or "native"
    if spend_backend not in ("mock", "paycheck"):
        typer.echo("Error: --spend-backend must be 'mock' or 'paycheck'", err=True)
        raise typer.Exit(code=1)
    if spend_backend == "paycheck":
        if max_spend_usd is None:
            typer.echo("Error: --spend-backend paycheck needs --max-spend-usd", err=True)
            raise typer.Exit(code=1)
        if paycheck_server is None or not paycheck_server.is_file():
            typer.echo("Error: --paycheck-server must point to paycheck-mcp's dist/server.js",
                       err=True)
            raise typer.Exit(code=1)

    # x402_pay talks to the network from the host process. An offline container
    # (--docker-network none) must not quietly gain a host-side HTTP client.
    if (
        max_spend_usd is not None
        and runner_type.lower() == "docker"
        and docker_network == "none"
        and not allow_host_payments
    ):
        typer.echo(
            "Error: --max-spend-usd with --runner docker --docker-network none: payments "
            "make HTTP requests from the host, outside the container's network isolation.\n"
            "Pass --allow-host-payments to accept that, or drop --max-spend-usd.",
            err=True,
        )
        raise typer.Exit(code=1)

    docker_user = (
        "65534:65534"
        if tier in ("contained", "isolated")
        and (sys.platform == "win32" or getattr(os, "getuid", lambda: 0)() == 0)
        else None
    )

    # Create runner
    runner: Runner | None = None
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
    elif runner_type.lower() == "native":
        runner = NativeRunner()
    else:
        typer.echo(f"Error: Unknown runner type: {runner_type}", err=True)
        raise typer.Exit(code=1)

    isolated_mode = tier == "isolated"
    check_runner: Runner | None = None
    runner_handed_off = False
    try:
        # Earlier validation must not leave a timestamped workspace behind.
        ws = _create_workspace(workspace)
        context = IsolatedWorkspace(ws) if isolated_mode else nullcontext(None)
        with context as isolated:
            finalize_success = None
            prepare_check_workspace = None
            runs_dir = ws / ".runs"
            if isolated is not None:
                assert patch_out is not None
                from operator_core.runners.docker import DockerRunner

                runs_dir = patch_out.absolute().parent / ".operator-runs"
                def finalize_success() -> None:
                    isolated.finalize_patch(patch_out)
                prepare_check_workspace = isolated.snapshot_for_checks
                ws = isolated.work
                check_runner = DockerRunner(
                    image=docker_image, network="none", cpus=docker_cpus, memory=docker_mem,
                    pids_limit=docker_pids, readonly_root=True, allow_root=False,
                    readonly_workspace=True, user=docker_user,
                )
            async def run_with_owned_runners() -> int:
                nonlocal runner_handed_off
                runner_handed_off = True
                return await _run_agent(
                    task=actual_task,
                    workspace=ws,
                    model=model,
                    mode=execution_mode,
                    max_steps=max_steps,
                    timeout=timeout,
                    max_context_tokens=max_context_tokens,
                    max_output_tokens=max_output_tokens,
                    json_output=json_output,
                    runs_dir=runs_dir,
                    runner=runner,
                    runner_type=runner_type.lower(),
                    check_runner=check_runner,
                    prepare_check_workspace=prepare_check_workspace,
                    base_url=base_url,
                    api_key=api_key,
                    text_tool_fallback=text_tool_fallback,
                    allow_sensitive=allow_sensitive,
                    redact_artifacts=redact_artifacts,
                    max_spend_usd=max_spend_usd,
                    spend_backend=spend_backend,
                    paycheck_server=paycheck_server,
                    done_checks=done_checks,
                    max_check_rounds=check_rounds,
                    tier=tier,
                    source_workspace=isolated.source if isolated is not None else None,
                    finalize_success=finalize_success,
                )

            run_coro = run_with_owned_runners()
            try:
                exit_code = asyncio.run(run_coro)
            finally:
                if not runner_handed_off:
                    run_coro.close()
            if isolated is not None and exit_code == 0:
                typer.echo(f"Patch written to {patch_out}", err=True)
    except (IsolationError, DockerRunnerError, OSError, ValueError, subprocess.SubprocessError) as exc:
        if not isolated_mode:
            raise
        typer.echo(f"Error: isolated run failed: {exc}", err=True)
        raise typer.Exit(code=1)
    finally:
        if not runner_handed_off:
            _close_unstarted_resources(check_runner, runner)
    raise typer.Exit(code=exit_code)


@app.command(name="apply-isolated-patch")
def apply_isolated_patch_command(
    patch: Path = typer.Argument(..., help="Reviewed patch produced by an isolated run"),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Original project directory"),
) -> None:
    """Apply an isolated patch without project Git settings changing its bytes."""
    try:
        apply_isolated_patch(workspace, patch)
    except (IsolationError, OSError, subprocess.SubprocessError) as exc:
        typer.echo(f"Error: {visible_lines(str(exc))}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo("Patch applied.")


@app.command()
def replay(
    run_id: str = typer.Argument(..., help="Run ID to replay"),
    runs_dir: Path | None = typer.Option(
        None, "--runs-dir", help="Runs directory"
    ),
    verify: bool = typer.Option(
        False, "--verify", help="Verify run log integrity instead of replaying"
    ),
    strict: bool = typer.Option(
        False, "--strict", help="Treat warnings as errors (with --verify)"
    ),
    expect_head: str | None = typer.Option(
        None, "--expect-head",
        help="Chain head printed at the end of the run (with --verify); "
             "defaults to the saved anchor",
    ),
) -> None:
    """Replay a previous run, or verify its integrity with --verify."""
    # Default runs directory
    if runs_dir is None:
        runs_dir = Path.cwd() / ".runs"

    try:
        run_id = validate_run_id(run_id)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    run_dir = runs_dir / run_id
    log_file = run_dir / "run.jsonl"

    if not log_file.exists():
        typer.echo(f"Error: Run {run_id} not found at {log_file}", err=True)
        raise typer.Exit(code=1)

    if verify:
        from operator_core.verify import verify_run

        report = verify_run(run_dir, strict=strict, expect_head=expect_head)
        _print_log_text(report.format_text())
        if not report.ok:
            raise typer.Exit(code=1)
        return

    # Read and display events
    from operator_core import chain

    try:
        for _, raw_line in chain.iter_log_lines(log_file):
            chain.check_json_complexity(raw_line)
            line = raw_line.decode("utf-8")
            if line.strip():
                event = json.loads(line)
                console.print_json(data=event)
    except (OSError, ValueError, UnicodeError) as exc:
        typer.echo(f"Error: Cannot safely read run log: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def explain(
    run_id: str = typer.Argument(..., help="Run ID to explain"),
    runs_dir: Path | None = typer.Option(
        None, "--runs-dir", help="Runs directory"
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Output as JSON"
    ),
) -> None:
    """Explain why a run stopped and what to do next."""
    from operator_core.explain import explain_run

    if runs_dir is None:
        runs_dir = Path.cwd() / ".runs"

    try:
        run_id = validate_run_id(run_id)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    run_dir = runs_dir / run_id

    try:
        report = explain_run(run_dir)
    except FileNotFoundError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1)
    except ValueError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1)

    if json_output:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        _print_log_text(report.format_text())

    # Exit with the run's exit code so CI can chain on it
    raise typer.Exit(code=report.exit_code)


@app.command()
def report(
    run_id: str = typer.Argument(..., help="Run ID to report on"),
    runs_dir: Path | None = typer.Option(
        None, "--runs-dir", help="Runs directory"
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Output machine-readable JSON"
    ),
) -> None:
    """Generate a deterministic summary report for a completed run."""
    from operator_core.report import generate_report

    if runs_dir is None:
        runs_dir = Path.cwd() / ".runs"

    try:
        run_id = validate_run_id(run_id)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    run_dir = runs_dir / run_id

    try:
        run_report = generate_report(run_dir)
    except FileNotFoundError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1)

    if json_output:
        typer.echo(run_report.to_json())
    else:
        _print_log_text(run_report.format_text())


@app.command(name="list")
def list_runs(
    runs_dir: Path | None = typer.Option(
        None, "--runs-dir", help="Runs directory"
    ),
    limit: int = typer.Option(
        10, "--limit", "-n", help="Number of runs to show"
    ),
) -> None:
    """List recent runs."""
    # Default runs directory
    if runs_dir is None:
        runs_dir = Path.cwd() / ".runs"
    runs_dir = Path(os.path.abspath(runs_dir))

    if not runs_dir.exists():
        typer.echo("No runs found.")
        return

    # Find run directories
    run_dirs = sorted(runs_dir.iterdir(), reverse=True)[:limit]

    if not run_dirs:
        typer.echo("No runs found.")
        return

    for run_dir in run_dirs:
        if run_dir.is_dir():
            try:
                run_id = validate_run_id(run_dir.name)
            except ValueError:
                _print_log_text(f"{run_dir.name[:80]} - (invalid run ID)")
                continue
            config_file = run_dir / "config.json"
            if config_file.exists():
                try:
                    from operator_core import chain
                    from operator_core.report import MAX_RUN_CONFIG_BYTES
                    from operator_core.tools._anchored_fs import anchored_path

                    with anchored_path(runs_dir, config_file) as safe_config:
                        raw_config = safe_config.read(MAX_RUN_CONFIG_BYTES)
                    chain.check_json_complexity(raw_config)
                    config = json.loads(raw_config.decode("utf-8"))
                    if not isinstance(config, dict):
                        raise ValueError("config must be a JSON object")
                except (OSError, UnicodeError, ValueError, RecursionError):
                    _print_log_text(f"{run_id} - (invalid config)")
                    continue
                mode = config.get("mode")
                task = config.get("task")
                _print_log_text(
                    f"{run_id} - "
                    f"{mode if isinstance(mode, str) else 'unknown'} mode - "
                    f"{task[:50] if isinstance(task, str) else 'no task'}"
                )
            else:
                _print_log_text(f"{run_id} - (no config)")


@app.command()
def config() -> None:
    """Show configuration."""
    config_data = {
        "default_model": "ollama/qwen2.5-coder:14b",
        "default_mode": "normal",
        "default_max_steps": 50,
        "default_timeout": 600,
        "default_max_context_tokens": BudgetConfig.max_context_tokens,
        "default_max_output_tokens": BudgetConfig.max_output_tokens,
    }
    console.print_json(data=config_data)


@app.command()
def doctor(
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Workspace to test"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detailed output"),
) -> None:
    """Run diagnostic checks on the environment."""
    from rich.panel import Panel

    from operator_core.doctor import CheckStatus, run_all_checks

    # Run all checks
    checks = asyncio.run(run_all_checks(workspace))

    # Build display
    lines = []
    counts = dict.fromkeys(CheckStatus, 0)

    ok, fail, skip = _status_glyphs(getattr(console.file, "encoding", None))
    status_symbols = {
        CheckStatus.OK: f"[green]{ok}[/green]",
        CheckStatus.WARN: "[yellow]![/yellow]",
        CheckStatus.FAIL: f"[red]{fail}[/red]",
        CheckStatus.SKIP: f"[dim]{skip}[/dim]",
    }

    for check in checks:
        symbol = status_symbols.get(check.status, "?")
        line = f"  {symbol} [bold]{check.name:12}[/bold] {check.message}"
        lines.append(line)

        if check.status in counts:
            counts[check.status] += 1

        # Show details in verbose mode
        if verbose and check.details:
            lines.append(f"               [dim]{check.details}[/dim]")

    lines.append("")
    warnings = counts[CheckStatus.WARN]
    lines.append(
        f"  {counts[CheckStatus.OK]} passed, {warnings} warning{'s' if warnings != 1 else ''}, "
        f"{counts[CheckStatus.FAIL]} failed, {counts[CheckStatus.SKIP]} skipped"
    )

    content = "\n".join(lines)
    panel = Panel(content, title="Operator Doctor", border_style="blue")
    console.print(panel)

    # Exit with error if any checks failed
    if counts[CheckStatus.FAIL]:
        raise typer.Exit(code=1)


def _is_loopback_host(host: str) -> bool:
    if host.strip().lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip().strip("[]")).is_loopback
    except ValueError:
        return False


@app.command(name="mcp-serve")
def mcp_serve(
    port: int = typer.Option(8741, "--port", "-p", help="Server port"),
    host: str = typer.Option(
        "127.0.0.1", "--host",
        help="Bind address (default loopback). Any other address requires a token.",
    ),
    token: str | None = typer.Option(
        None, "--token", envvar="OPERATOR_HARNESS_MCP_TOKEN",
        help="Bearer token (prefer the OPERATOR_HARNESS_MCP_TOKEN env var: "
             "command lines are visible to other local users)",
    ),
    allow_origin: list[str] = typer.Option(
        [], "--allow-origin",
        help="Browser origin allowed to call the server (repeatable). "
             "Requests carrying any other Origin header are refused.",
    ),
    model: str | None = typer.Option(
        None, "--model", "-m", help="Default model (enables chat tools)"
    ),
    base_url: str | None = typer.Option(
        None, "--base-url", help="Override provider base URL"
    ),
    api_key: str | None = typer.Option(
        None, "--api-key",
        help="API key for provider (prefer OPENAI_API_KEY or ANTHROPIC_API_KEY env vars)",
    ),
    allow_model: list[str] = typer.Option(
        [], "--allow-model",
        help="Extra provider/model spec clients may request (repeatable). "
             "By default clients can use only --model.",
    ),
    rate_limit: float = typer.Option(
        10.0, "--rate-limit", help="Requests per second limit"
    ),
    max_context_messages: int = typer.Option(
        12, "--max-context-messages", help="Max conversation messages to send"
    ),
    provider_token_limit: int = typer.Option(
        ProviderBudget.max_total_tokens, "--provider-token-limit", min=1,
        help="Per-provider token cap since server start.",
    ),
    log_prompts: bool = typer.Option(
        False, "--log-prompts", help="Log raw prompt content (debug only)"
    ),
    sandbox_workspace: Path | None = typer.Option(
        None, "--sandbox-workspace", help="Enable sandbox tools with this workspace directory"
    ),
    sandbox_image: str = typer.Option(
        "python:3.11-slim", "--sandbox-image", help="Docker image for sandbox"
    ),
    sandbox_network: str = typer.Option(
        "none", "--sandbox-network", help="Docker network for sandbox"
    ),
    sandbox_memory: str = typer.Option(
        "512m", "--sandbox-memory", help="Memory limit for sandbox container"
    ),
    sandbox_cpus: str = typer.Option(
        "1", "--sandbox-cpus", help="CPU limit for sandbox container"
    ),
    allow_sensitive: bool = typer.Option(
        False, "--allow-sensitive",
        help="Allow sandbox access to sensitive files (.env, *.pem, etc.)"
    ),
    redact_artifacts: bool = typer.Option(
        False, "--redact-artifacts",
        help="Scrub credentials from sandbox command output"
    ),
) -> None:
    """Start the MCP server exposing chat and/or sandbox tools."""
    try:
        from operator_core.mcp.server import LOOPBACK_HOSTS, MCPServer
    except ImportError as e:
        typer.echo(
            f"Error: MCP dependencies not installed. Run: pip install 'operator-harness[mcp]'\n{e}",
            err=True,
        )
        raise typer.Exit(code=1)

    import logging

    import uvicorn

    # Configure logging
    log_level = logging.DEBUG if log_prompts else logging.INFO
    logging.basicConfig(level=log_level, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    if not math.isfinite(rate_limit) or rate_limit <= 0:
        typer.echo("Error: --rate-limit must be a finite positive number.", err=True)
        raise typer.Exit(code=1)

    loopback = _is_loopback_host(host)
    if not token and not loopback:
        typer.echo(
            f"Error: --host {host} exposes the server beyond this machine; "
            "a bearer token is required (--token or OPERATOR_HARNESS_MCP_TOKEN).",
            err=True,
        )
        raise typer.Exit(code=1)
    if token and not loopback and len(token.encode("utf-8")) < 32:
        typer.echo(
            "Error: a non-loopback MCP server requires a bearer token of at least "
            "32 bytes; generate one with a cryptographically secure random source.",
            err=True,
        )
        raise typer.Exit(code=1)
    if not token:
        console.print(
            "[yellow]No bearer token: any local process can call this server.[/yellow]"
        )

    # Must enable at least one of chat or sandbox
    if model is None and sandbox_workspace is None:
        typer.echo(
            "Error: At least one of --model (chat tools) or --sandbox-workspace (sandbox tools) is required.",
            err=True,
        )
        raise typer.Exit(code=1)

    # Create runtime if model specified
    runtime = None
    if model is not None:
        from operator_core.chat.runtime import ChatRuntime

        runtime = ChatRuntime(
            default_provider=model,
            base_url=base_url,
            api_key=api_key,
            max_context_messages=max_context_messages,
            allowed_models=allow_model,
            provider_token_limit=provider_token_limit,
        )

    # Create sandbox if workspace specified
    sandbox = None
    if sandbox_workspace is not None:
        try:
            from operator_core.mcp.sandbox import SandboxManager

            sandbox = SandboxManager(
                workspace=sandbox_workspace,
                image=sandbox_image,
                network=sandbox_network,
                memory=sandbox_memory,
                cpus=sandbox_cpus,
                allow_sensitive=allow_sensitive,
                redact_artifacts=redact_artifacts,
            )
        except Exception as e:
            typer.echo(f"Error: Failed to initialize sandbox: {e}", err=True)
            raise typer.Exit(code=1)

    # Create MCP server
    server = MCPServer(
        runtime=runtime,
        sandbox=sandbox,
        bearer_token=token,
        rate_limit_rps=rate_limit,
        # Loopback without a token: pin the Host header so a DNS-rebinding page
        # can't reach the server under its own domain name.
        allowed_hosts=None if token else LOOPBACK_HOSTS | {host.lower()},
        allowed_origins=set(allow_origin),
    )

    app_instance = server.create_app()

    console.print(f"[bold]Starting MCP server on {host}:{port}[/bold]")
    if not loopback:
        console.print(
            "[yellow]MCP serves plain HTTP: expose it only over an encrypted private "
            "network or through a TLS-terminating proxy.[/yellow]"
        )
    if model:
        console.print(f"Chat model: {model}")
    if sandbox_workspace:
        console.print(f"Sandbox workspace: {sandbox_workspace}")
        console.print(f"Sandbox image: {sandbox_image}")
    console.print(f"Auth: {'enabled' if token else 'disabled'}")
    console.print(f"Rate limit: {rate_limit} req/s")
    console.print(f"Endpoint: http://{host}:{port}/mcp")

    try:
        uvicorn.run(app_instance, host=host, port=port, log_level="info")
    finally:
        if sandbox is not None:
            try:
                cleanup_confirmed = sandbox.close()
            except Exception as exc:
                cleanup_confirmed = False
                typer.echo(
                    f"Error: sandbox cleanup raised {type(exc).__name__}", err=True
                )
            if cleanup_confirmed is not True:
                typer.echo(
                    "Error: could not confirm sandbox container removal at shutdown",
                    err=True,
                )
                raise typer.Exit(code=1)


@app.command(name="provider-validate")
def provider_validate(
    provider: str = typer.Option(..., "--provider", help="Provider name (ollama, openai, anthropic, etc.)"),
    model: str = typer.Option(..., "--model", "-m", help="Model ID to test"),
    base_url: str | None = typer.Option(
        None, "--base-url", help="Override provider base URL"
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", help="API key (or env var name)"
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Output machine-readable JSON"
    ),
    strict: bool = typer.Option(
        False, "--strict", help="Treat WARN as FAIL"
    ),
    timeout: float = typer.Option(
        120.0, "--timeout", help="Overall per-test timeout in seconds"
    ),
    trials: int = typer.Option(
        1, "--trials", help="Repeat each test N times"
    ),
    stream: bool = typer.Option(
        False, "--stream", help="Include streaming tests"
    ),
    seed: int | None = typer.Option(
        None, "--seed", help="Deterministic seed (if provider supports)"
    ),
) -> None:
    """Validate provider/model conformance for tool calling."""
    from operator_core.provider.factory import create_provider
    from operator_core.provider.validate import TestStatus, validate_provider

    # Resolve provider base URL from presets if not given
    effective_base_url = base_url
    if effective_base_url is None:
        from operator_core.provider.factory import PROVIDER_PRESETS

        preset = PROVIDER_PRESETS.get(provider)
        if preset and preset.get("base_url"):
            effective_base_url = preset["base_url"]

    # Build model spec for factory
    model_spec = f"{provider}/{model}"

    try:
        llm_provider, model_name = create_provider(
            model=model_spec,
            base_url=effective_base_url,
            api_key=api_key,
            timeout=timeout,
        )
    except Exception as exc:
        if not json_output:
            console.print(Text(f"Failed to create provider: {visible_lines(str(exc))}", style="red"))
        raise typer.Exit(code=3)

    try:
        report = asyncio.run(
            validate_provider(
                provider=llm_provider,
                model=model_name,
                provider_name=provider,
                base_url=effective_base_url or "",
                trials=trials,
                timeout=timeout,
                strict=strict,
                stream=stream,
                seed=seed,
            )
        )
    except Exception as exc:
        if not json_output:
            console.print(Text(f"Provider unreachable: {visible_lines(str(exc))}", style="red"))
        raise typer.Exit(code=3)
    finally:
        asyncio.run(llm_provider.close())

    # Output
    if json_output:
        typer.echo(report.to_json())
    else:
        _print_log_text(report.format_text())

    # Exit code
    if report.overall == TestStatus.FAIL:
        raise typer.Exit(code=1)
    elif report.overall == TestStatus.WARN:
        raise typer.Exit(code=2)
    else:
        raise typer.Exit(code=0)


if __name__ == "__main__":
    app()
