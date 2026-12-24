"""CLI entry point for operator."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import typer
from rich.console import Console
from rich.text import Text

from operator_core._async_cleanup import await_cleanup
from operator_core.cli_support.formatting import describe_run_dir, format_doctor_report
from operator_core.cli_support.issue import IssueError, fetch_issue, issue_task
from operator_core.cli_support.mcp_options import validate_mcp_serve_options
from operator_core.cli_support.outcome import ProgressLines, outcome_text
from operator_core.cli_support.proof import prove_fix
from operator_core.cli_support.run_lifecycle import (
    _close_unstarted_resources,
    _create_workspace,
    _generate_run_id,
    _make_confirmation_callback,
    _seal_run_log,
    build_run_config,
)
from operator_core.cli_support.run_options import (
    parse_done_checks,
    resolve_isolated_paths,
    resolve_run_settings,
)
from operator_core.cli_support.runner_factory import (
    container_check_problem,
    create_runner,
    docker_user_for_tier,
    missing_node_modules,
)
from operator_core.engine import AgentEngine, BudgetConfig, ExitCode
from operator_core.engine.checks import DEFAULT_CHECK_TIMEOUT_S
from operator_core.events import BaseEvent, reset_event_counter
from operator_core.isolated_workspace import IsolatedWorkspace, IsolationError, apply_isolated_patch
from operator_core.policy import Mode, PolicyEngine
from operator_core.policy.display import visible_lines
from operator_core.policy.prompt import is_interactive
from operator_core.provider.factory import DEFAULT_MODEL, PROVIDER_URLS, create_provider
from operator_core.provider.text_tool_fallback import validate_text_tool_fallback
from operator_core.run_log import RunLog, validate_run_id
from operator_core.runners import NativeRunner, Runner
from operator_core.runners.docker import DockerRunnerError
from operator_core.runners.docker.ctl import DEFAULT_IMAGE

log = logging.getLogger(__name__)

MAX_CLI_TIMEOUT_S = 2_147_483_647  # Keep runner and event-loop deadlines within signed 32-bit seconds.


app = typer.Typer(
    name="operator-harness",
    help="Run an untrusted coding agent on your project and get back a patch to review",
    no_args_is_help=True,
)

# Console for human output (stderr in JSON mode)
console = Console()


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
    """Run an untrusted coding agent on your project and get back a patch to review"""
    # A legacy Windows code page must not turn a model-chosen file name into a crash.
    for stream in (sys.stdout, sys.stderr):
        _reconfigure(stream, errors="backslashreplace")


def _reconfigure(stream: object, **options: str) -> None:
    if isinstance(stream, io.TextIOWrapper):
        stream.reconfigure(**options)


def _print_log_text(text: str) -> None:
    """Print run-log-derived text (model output, commands) as plain, escaped text.

    Logs hold model-chosen strings; printed as Rich markup or with raw escape
    sequences they could hide or redraw lines in front of the person auditing them.
    """
    # Let the terminal wrap: inserted line breaks would split commands and paths.
    console.print(Text(visible_lines(text)), highlight=False, soft_wrap=True)


def _print_outcome(run_dir: Path, exit_code: ExitCode, *, checks_configured: bool) -> None:
    try:
        text = outcome_text(run_dir, checks_configured=checks_configured)
    except (OSError, ValueError) as exc:
        # The log can exceed read limits or be damaged by a command; the exit code stands.
        text = f"Run ended with exit code {exit_code.value} (summary unavailable: {type(exc).__name__})"
    console.print()
    _print_log_text(text)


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
    done_checks: list[list[str]] | None = None,
    max_check_rounds: int = 3,
    tier: str | None = None,
    finalize_success: Callable[[], None] | None = None,
    max_context_tokens: int = BudgetConfig.max_context_tokens,
    max_output_tokens: int = BudgetConfig.max_output_tokens,
    prepare_check_workspace: Callable[[], Path] | None = None,
    copy_check_workspace: Callable[[], Path] | None = None,
    runner_type: str | None = None,
    source_workspace: Path | None = None,
) -> int:
    """Run the agent engine."""
    provider = None
    run_log = None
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
        if json_output:
            _reconfigure(sys.stdout, encoding="utf-8")
        reset_event_counter()
        run_id = _generate_run_id()
        # A model on a slow machine can take minutes per answer; the run's own limit applies.
        provider, model_name = create_provider(model=model, base_url=base_url, api_key=api_key,
                                               timeout=timeout, context_tokens=max_context_tokens)
        # Without a terminal nobody can answer a prompt (piped stdin, `run -`, CI).
        policy = PolicyEngine(mode=mode, interactive=not json_output and is_interactive())
        budget = BudgetConfig(max_steps=max_steps, max_wall_time_s=timeout,
                              max_context_tokens=max_context_tokens,
                              max_output_tokens=max_output_tokens)
        config = build_run_config(
            task=task, model=model, mode=mode, workspace=workspace, max_steps=max_steps,
            budget=budget, timeout=timeout, max_context_tokens=max_context_tokens,
            max_output_tokens=max_output_tokens, allow_sensitive=allow_sensitive,
            redact_artifacts=redact_artifacts, text_tool_fallback=text_tool_fallback,
            runner_type=runner_type, runner=runner, check_runner=check_runner,
            done_checks=done_checks, max_check_rounds=max_check_rounds, tier=tier,
            source_workspace=source_workspace,
        )

        progress = ProgressLines()

        def show_progress(event: BaseEvent) -> None:
            if line := progress.line_for(event):
                _print_log_text(line)

        run_log = RunLog(runs_dir=runs_dir, run_id=run_id, config=config,
                         echo=sys.stdout if json_output else None,
                         on_event=None if json_output else show_progress)

        engine = AgentEngine(
            provider=provider, workspace=workspace, run_log=run_log, policy=policy,
            budget=budget, model=model_name,
            confirmation_callback=_make_confirmation_callback(json_output, console),
            runner=runner, check_runner=check_runner, prepare_check_workspace=prepare_check_workspace,
            copy_check_workspace=copy_check_workspace,
            text_tool_fallback=text_tool_fallback,
            allow_sensitive=allow_sensitive, redact_artifacts=redact_artifacts,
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

        engine_started = True  # The engine now owns runner cleanup.
        exit_code = await engine.run(task)

        if not json_output:
            _print_outcome(run_log.run_dir, exit_code, checks_configured=bool(done_checks))

        return exit_code.value

    finally:
        active_exception = (sys.exc_info()[0] is not None or
                            (exit_code is not None and exit_code != ExitCode.SUCCESS))
        cleanup_cancelled = False
        # Before engine.run takes ownership, startup failures must close every
        # supplied resource. Preserve the startup error if cleanup also fails.
        if not engine_started:
            _, error, cleanup_cancelled = await await_cleanup(
                asyncio.to_thread(_close_unstarted_resources, check_runner, runner)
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


@app.command()
def run(
    task: str | None = typer.Argument(
        None, help="Task to execute (use '-' for stdin). With --issue: your own advice to the model"
    ),
    issue: str | None = typer.Option(
        None, "--issue",
        help="Link to a GitHub issue to fix. Selects --tier isolated: the report may come from a stranger",
    ),
    tier: str | None = typer.Option(
        None, "--tier",
        help="isolated: work on a copy and return a patch. "
             "Others edit the project directly: contained, standard, trusted",
    ),
    check: list[str] = typer.Option(
        [], "--check",
        help="Command that must pass before the run can succeed (repeatable). "
             "Quote it as on Linux; native runs on Windows use Windows quoting.",
    ),
    docker_image: str = typer.Option(
        DEFAULT_IMAGE, "--docker-image", help="Docker image with your test tools"
    ),
    workspace: Path | None = typer.Option(
        None, "--workspace", "-w", help="Project folder (default with --tier isolated: the current folder)"
    ),
    patch_out: Path | None = typer.Option(
        None, "--patch-out",
        help="New patch file outside the workspace; selects --tier isolated "
             "(default: beside the workspace)",
    ),
    model: str = typer.Option(
        DEFAULT_MODEL, "--model", "-m", help="Model to use"
    ),
    mode: str | None = typer.Option(
        None, "--mode",
        help="Approvals: normal (default), safe, or yolo (default with --tier isolated, else refused)",
        rich_help_panel="Approvals and limits",
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Confirm --mode yolo; dangerous commands still prompt",
        rich_help_panel="Approvals and limits",
    ),
    max_steps: int | None = typer.Option(
        None, "--max-steps", min=1, help="Maximum number of steps (default 50; 20 with --ci)",
        rich_help_panel="Approvals and limits",
    ),
    timeout: int | None = typer.Option(
        None, "--timeout", min=1, max=MAX_CLI_TIMEOUT_S,
        help="Wall time limit in seconds (default 600; 300 with --ci)",
        rich_help_panel="Approvals and limits",
    ),
    check_rounds: int = typer.Option(
        3, "--check-rounds", min=0,
        help="How many times a failed check sends the model back before the run ends as check_failed",
        rich_help_panel="Approvals and limits",
    ),
    max_context_tokens: int = typer.Option(
        BudgetConfig.max_context_tokens, "--context-tokens", min=1, max=MAX_CLI_TIMEOUT_S,
        help="Estimated context budget including response space",
        rich_help_panel="Approvals and limits",
    ),
    max_output_tokens: int = typer.Option(
        BudgetConfig.max_output_tokens, "--output-tokens", min=1, max=MAX_CLI_TIMEOUT_S,
        help="Response token cap; may be reduced to fit context",
        rich_help_panel="Approvals and limits",
    ),
    json_output: bool = typer.Option(
        False, "--json", help="JSONL output to stdout",
        rich_help_panel="Output",
    ),
    ci: bool = typer.Option(
        False, "--ci", help="JSON output, Docker, tight limits. Read-only unless combined with --tier isolated",
        rich_help_panel="Output",
    ),
    redact_artifacts: bool = typer.Option(
        False, "--redact-artifacts",
        help="Scrub credentials (PEM, AWS keys, tokens) from command output",
        rich_help_panel="Output",
    ),
    base_url: str | None = typer.Option(
        None, "--base-url", help="Override provider base URL (e.g., http://homelab:11434)",
        rich_help_panel="Model server",
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", help="API key (falls back to env: OPENAI_API_KEY, ANTHROPIC_API_KEY)",
        rich_help_panel="Model server",
    ),
    text_tool_fallback: str = typer.Option(
        "auto", "--text-tool-fallback",
        help="Parse tool calls from text content: off, on, auto",
        rich_help_panel="Model server",
    ),
    runner_type: str | None = typer.Option(
        None, "--runner",
        help="Command runner: native (default), wsl, or docker (default with --ci)",
        rich_help_panel="Where commands run",
    ),
    wsl_distro: str | None = typer.Option(
        None, "--wsl-distro", help="WSL distribution name (for --runner wsl)",
        rich_help_panel="Where commands run",
    ),
    docker_network: str = typer.Option(
        "none", "--docker-network", help="Docker network mode: none, bridge, host",
        rich_help_panel="Where commands run",
    ),
    docker_cpus: str | None = typer.Option(
        "2", "--docker-cpus", help="Docker CPU limit",
        rich_help_panel="Where commands run",
    ),
    docker_mem: str | None = typer.Option(
        "2g", "--docker-mem", help="Docker memory limit",
        rich_help_panel="Where commands run",
    ),
    docker_pids: int | None = typer.Option(
        512, "--docker-pids", help="Docker PID limit",
        rich_help_panel="Where commands run",
    ),
    docker_readonly: bool = typer.Option(
        True, "--docker-readonly/--no-docker-readonly", help="Read-only root filesystem",
        rich_help_panel="Where commands run",
    ),
    docker_allow_root: bool = typer.Option(
        False, "--docker-allow-root", help="Allow running as root inside container",
        rich_help_panel="Where commands run",
    ),
    allow_sensitive: bool = typer.Option(
        False, "--allow-sensitive",
        help="Allow access to sensitive files (.env, *.pem, etc.) and copy them into isolated runs",
        rich_help_panel="Sensitive files",
    ),
    continue_from: str | None = typer.Option(
        None, "--continue", help="Unsupported: start a new run instead",
        hidden=True,
    ),
) -> None:
    """Run a task with a coding agent.

    Recommended: --tier isolated --check "your test command" --docker-image your-image.
    The agent works on a copy and you get a patch to review. Without --tier isolated it
    edits the project directly.
    """
    if continue_from is not None:
        typer.echo("Error: --continue is not supported; start a new run instead", err=True)
        raise typer.Exit(code=1)
    try:
        validate_text_tool_fallback(text_tool_fallback)
    except ValueError:
        typer.echo("Error: --text-tool-fallback must be off, on, or auto", err=True)
        raise typer.Exit(code=1)
    if issue is not None:
        tier = "isolated" if tier is None else tier
        problem = ("--issue requires --tier isolated" if tier.lower() != "isolated"
                   else "--issue cannot be combined with --allow-sensitive" if allow_sensitive else None)
        if problem is not None:
            typer.echo(f"Error: {problem}", err=True)
            raise typer.Exit(code=1)
    elif task is None:
        typer.echo("Error: give a task, or --issue with a link", err=True)
        raise typer.Exit(code=2)
    # Handle stdin task
    actual_task = task or ""
    if task == "-":
        actual_task = sys.stdin.read().strip()
        if not actual_task:
            typer.echo("Error: No task provided via stdin", err=True)
            raise typer.Exit(code=1)

    max_steps_explicit = max_steps is not None
    timeout_explicit = timeout is not None
    max_steps = 50 if max_steps is None else max_steps
    timeout = 600 if timeout is None else timeout

    if patch_out is not None and tier is None:
        tier = "isolated"
    if patch_out is not None and tier.lower() != "isolated":
        typer.echo("Error: --patch-out requires --tier isolated", err=True)
        raise typer.Exit(code=1)
    settings = resolve_run_settings(
        ci=ci, runner_type=runner_type, mode=mode, yes=yes, json_output=json_output,
        max_steps=max_steps, timeout=timeout, max_steps_explicit=max_steps_explicit,
        timeout_explicit=timeout_explicit, tier=tier, docker_network=docker_network,
        docker_readonly=docker_readonly, docker_allow_root=docker_allow_root,
        check_count=len(check),
    )
    runner_type = settings.runner_type
    json_output = settings.json_output
    max_steps = settings.max_steps
    timeout = settings.timeout
    execution_mode = settings.execution_mode
    tier = settings.tier
    done_checks = parse_done_checks(check, runner_type)
    workspace, patch_out = resolve_isolated_paths(tier, workspace, patch_out)
    if issue is not None:
        try:
            title, report = fetch_issue(issue)
        except IssueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1)
        typer.echo(f"Issue: {visible_lines(title)}", err=True)
        actual_task = issue_task(title, report, actual_task)

    runner_type = runner_type or "native"

    docker_user = docker_user_for_tier(tier)

    # Create runner
    runner: Runner
    if runner_type.lower() == "native":
        runner = NativeRunner()
    else:
        runner = create_runner(
            runner_type, ci=ci, wsl_distro=wsl_distro, docker_image=docker_image,
            docker_network=docker_network, docker_cpus=docker_cpus, docker_mem=docker_mem,
            docker_pids=docker_pids, docker_readonly=docker_readonly,
            docker_allow_root=docker_allow_root, docker_user=docker_user,
        )

    isolated_mode = tier == "isolated"
    check_runner: Runner | None = None
    runner_handed_off = False
    try:
        # Earlier validation must not leave a timestamped workspace behind.
        ws = _create_workspace(workspace)
        context = (IsolatedWorkspace(ws, allow_sensitive=allow_sensitive) if isolated_mode
                   else nullcontext(None))
        with context as isolated:
            finalize_success = None
            proof = ""
            prepare_check_workspace = copy_check_workspace = None
            runs_dir = ws / ".runs"
            if isolated is not None:
                assert patch_out is not None
                from operator_core.runners.docker import DockerRunner

                runs_dir = patch_out.absolute().parent / ".operator-runs"

                def isolated_runner() -> DockerRunner:
                    return DockerRunner(
                        image=docker_image, network="none", cpus=docker_cpus, memory=docker_mem,
                        pids_limit=docker_pids, readonly_root=True, allow_root=False,
                        user=docker_user,
                    )

                def finalize_success() -> None:
                    nonlocal proof
                    if issue is not None:
                        proof = "\n" + prove_fix(isolated, isolated_runner(), done_checks, DEFAULT_CHECK_TIMEOUT_S)
                    isolated.finalize_patch(patch_out)
                prepare_check_workspace = isolated.snapshot_for_checks
                copy_check_workspace = isolated.copy_for_check
                ws = isolated.work
                if isolated.left_out:
                    shown = isolated.left_out[:5] + ["..."] * (len(isolated.left_out) > 5)
                    typer.echo("Note: not copied, may hold credentials: "
                               f"{visible_lines(', '.join(shown))} (--allow-sensitive copies them)", err=True)
                check_runner = isolated_runner()
            if done_checks and runner_type.lower() == "docker":
                problem = container_check_problem(runner, done_checks, ws, docker_image)
                if problem is not None:
                    typer.echo(f"Error: --check cannot run: {visible_lines(problem)}", err=True)
                    raise typer.Exit(code=1)
            if isolated is not None and missing_node_modules(runner, isolated.source, ws):
                typer.echo(
                    f"Note: node_modules is not copied, and {docker_image} has no /node_modules. "
                    "Install the project's dependencies there if the checks need them.",
                    err=True,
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
                    copy_check_workspace=copy_check_workspace,
                    base_url=base_url,
                    api_key=api_key,
                    text_tool_fallback=text_tool_fallback,
                    allow_sensitive=allow_sensitive,
                    redact_artifacts=redact_artifacts,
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
                typer.echo(
                    f"\n{visible_lines(isolated.summary) or 'No files changed'}{proof}\n"
                    f"Patch written to {patch_out}\nReview it, then: operator-harness "
                    f'apply-isolated-patch "{patch_out}" --workspace "{isolated.source}"',
                    err=True,
                )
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
    """Apply a reviewed patch from an isolated run."""
    try:
        apply_isolated_patch(workspace, patch)
    except (IsolationError, OSError, subprocess.SubprocessError) as exc:
        typer.echo(f"Error: {visible_lines(str(exc))}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo("Patch applied.")


def _find_run_dir(run_id: str, runs_dir: Path | None) -> Path:
    try:
        return (runs_dir or Path.cwd() / ".runs") / validate_run_id(run_id)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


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
    """Show the full log of a run, or check with --verify that it was not changed."""
    run_dir = _find_run_dir(run_id, runs_dir)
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
                # ensure_ascii: JSON leaves C1 controls and bidi overrides raw, and these events
                # hold model-chosen text.
                console.print_json(data=event, ensure_ascii=True)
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

    try:
        report = explain_run(_find_run_dir(run_id, runs_dir))
    except (FileNotFoundError, ValueError) as e:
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
    """Show what a run did: files, commands, failures and checks."""
    from operator_core.report import generate_report

    try:
        run_report = generate_report(_find_run_dir(run_id, runs_dir))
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
    run_dirs = sorted((path for path in runs_dir.iterdir() if path.is_dir()), reverse=True)[:limit]

    if not run_dirs:
        typer.echo("No runs found.")
        return

    for run_dir in run_dirs:
        _print_log_text(describe_run_dir(runs_dir, run_dir))


@app.command()
def config() -> None:
    """Show the default settings."""
    config_data = {
        "default_model": DEFAULT_MODEL,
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
    """Check Docker, the model server and the rest of your setup."""
    from rich.panel import Panel

    from operator_core.doctor import run_all_checks

    # Run all checks
    checks = asyncio.run(run_all_checks(workspace))

    content, failed = format_doctor_report(
        checks, verbose=verbose, encoding=getattr(console.file, "encoding", None)
    )
    panel = Panel(content, title="Operator Doctor", border_style="blue")
    console.print(panel)

    # Exit with error if any checks failed
    if failed:
        raise typer.Exit(code=1)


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
    rate_limit: float = typer.Option(
        10.0, "--rate-limit", help="Requests per second limit"
    ),
    sandbox_workspace: Path | None = typer.Option(
        None, "--sandbox-workspace",
        help="Workspace directory served by the sandbox tools (required)",
    ),
    sandbox_image: str = typer.Option(
        DEFAULT_IMAGE, "--sandbox-image", help="Docker image for sandbox"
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
    """Offer the sandbox tools to other agents over MCP (optional)."""
    try:
        from operator_core.mcp.server import LOOPBACK_HOSTS, MCPServer
    except ImportError as e:
        typer.echo(
            f"Error: MCP dependencies not installed. From a checkout, run: pipx install '.[mcp]'  (or: uv tool install '.[mcp]')\n{e}",
            err=True,
        )
        raise typer.Exit(code=1)

    import logging

    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    loopback = validate_mcp_serve_options(host, token, rate_limit)
    if not token:
        console.print(
            "[yellow]No bearer token: any local process can call this server.[/yellow]"
        )

    if sandbox_workspace is None:
        typer.echo(
            "Error: --sandbox-workspace is required (the MCP server serves only sandbox tools).",
            err=True,
        )
        raise typer.Exit(code=1)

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
    console.print(f"Sandbox workspace: {sandbox_workspace}")
    console.print(f"Sandbox image: {sandbox_image}")
    console.print(f"Auth: {'enabled' if token else 'disabled'}")
    console.print(f"Rate limit: {rate_limit} req/s")
    console.print(f"Endpoint: http://{host}:{port}/mcp")

    try:
        uvicorn.run(app_instance, host=host, port=port, log_level="info")
    finally:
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
) -> None:
    """Check whether a model handles tool calls correctly."""
    from operator_core.provider.validate import TestStatus, validate_provider

    effective_base_url = base_url or PROVIDER_URLS.get(provider)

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

    async def validate_and_close():
        # The HTTP client belongs to this event loop, so it must be closed in it.
        try:
            return await validate_provider(
                provider=llm_provider,
                model=model_name,
                provider_name=provider,
                base_url=effective_base_url or "",
                trials=trials,
                timeout=timeout,
                strict=strict,
                stream=stream,
            )
        finally:
            await llm_provider.close()

    try:
        report = asyncio.run(validate_and_close())
    except Exception as exc:
        if not json_output:
            console.print(Text(f"Provider unreachable: {visible_lines(str(exc))}", style="red"))
        raise typer.Exit(code=3)

    # Output
    if json_output:
        typer.echo(report.to_json())
    else:
        _print_log_text(report.format_text())

    # Exit code
    if report.overall == TestStatus.FAIL:
        raise typer.Exit(code=1)
    if report.overall == TestStatus.WARN:
        raise typer.Exit(code=2)
    raise typer.Exit(code=0)


if __name__ == "__main__":
    app()
