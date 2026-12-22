"""Run bookkeeping around the engine: ids, workspace, config, prompts, cleanup and sealing."""

from __future__ import annotations

import json
import logging
import os
import secrets
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.text import Text

from operator_core._async_cleanup import retry_cleanup
from operator_core.engine import BudgetConfig
from operator_core.engine.checks import DEFAULT_CHECK_TIMEOUT_S
from operator_core.policy import Mode
from operator_core.policy.display import visible_lines
from operator_core.run_log import RunLog
from operator_core.runners import Runner
from operator_core.workspace_guard import dangerous_workspace_reason

# Keep the CLI's logger so these warnings stay under the same logger name.
log = logging.getLogger("operator_core.cli")


def _generate_run_id() -> str:
    """Generate a unique run ID: timestamp plus a random suffix.

    The timestamp alone has one-second resolution, so two runs started in the same
    second (parallel CI jobs, a script looping over tasks) would share a run directory
    and interleave their run.jsonl.
    """
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"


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


def _close_unstarted_resources(*runners: object | None) -> None:
    """Close startup resources, retrying only unconfirmed cleanup."""
    seen: set[int] = set()
    retry_closers: list[Callable[[], object]] = []
    for resource in runners:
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
            log.warning("Startup resource cleanup could not be confirmed")
            continue
        try:
            result = close()
            if result is not True:
                log.warning("Startup resource cleanup could not be confirmed")
                retry_closers.append(close)
        except Exception as exc:
            log.warning("Startup resource cleanup failed: %s", type(exc).__name__)
            retry_closers.append(close)
    retry_cleanup(retry_closers)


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


def build_run_config(
    *,
    task: str,
    model: str,
    mode: Mode,
    workspace: Path,
    max_steps: int,
    budget: BudgetConfig,
    timeout: int,
    max_context_tokens: int,
    max_output_tokens: int,
    allow_sensitive: bool,
    redact_artifacts: bool,
    text_tool_fallback: str,
    runner_type: str | None,
    runner: Runner | None,
    check_runner: Runner | None,
    done_checks: list[list[str]] | None,
    max_check_rounds: int,
    tier: str | None,
    source_workspace: Path | None,
) -> dict[str, Any]:
    """The configuration recorded in the run log's config.json."""
    config: dict[str, Any] = {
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
    if tier:
        config["tier"] = tier
    if source_workspace is not None:
        config["source_workspace"] = str(source_workspace)
    if done_checks:
        # Do not persist check arguments, which may contain credentials.
        config["done_check_count"] = len(done_checks)
        config["max_check_rounds"] = max_check_rounds
        config["check_timeout_s"] = DEFAULT_CHECK_TIMEOUT_S
    return config
