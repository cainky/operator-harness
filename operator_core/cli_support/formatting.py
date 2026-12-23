"""Plain-text and Rich-markup formatting for CLI output."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from rich.markup import escape

from operator_core.policy.display import visible_lines
from operator_core.run_log import validate_run_id

if TYPE_CHECKING:
    from operator_core.doctor import CheckResult


def _status_glyphs(encoding: str | None) -> tuple[str, str, str]:
    """Check/cross/circle glyphs, or ASCII when the console can't encode them."""
    glyphs = ("\u2713", "\u2717", "\u25cb")
    try:
        "".join(glyphs).encode(encoding or "ascii")
    except (LookupError, UnicodeEncodeError):
        return ("+", "x", "-")
    return glyphs


def format_doctor_report(checks: Sequence[CheckResult], *, verbose: bool, encoding: str | None) -> tuple[str, int]:
    """Rich-markup body for the doctor panel, and the number of failed checks."""
    from operator_core.doctor import CheckStatus

    # Build display
    lines = []
    counts = dict.fromkeys(CheckStatus, 0)

    ok, fail, skip = _status_glyphs(encoding)
    status_symbols = {
        CheckStatus.OK: f"[green]{ok}[/green]",
        CheckStatus.WARN: "[yellow]![/yellow]",
        CheckStatus.FAIL: f"[red]{fail}[/red]",
        CheckStatus.SKIP: f"[dim]{skip}[/dim]",
    }

    for check in checks:
        symbol = status_symbols.get(check.status, "?")
        line = f"  {symbol} [bold]{check.name:12}[/bold] {escape(visible_lines(check.message))}"
        lines.append(line)

        if check.status in counts:
            counts[check.status] += 1

        # Show details in verbose mode
        if verbose and check.details:
            lines.append(f"               [dim]{escape(visible_lines(check.details))}[/dim]")

    lines.append("")
    warnings = counts[CheckStatus.WARN]
    lines.append(
        f"  {counts[CheckStatus.OK]} passed, {warnings} warning{'s' if warnings != 1 else ''}, "
        f"{counts[CheckStatus.FAIL]} failed, {counts[CheckStatus.SKIP]} skipped"
    )

    return "\n".join(lines), counts[CheckStatus.FAIL]


def describe_run_dir(runs_dir: Path, run_dir: Path) -> str:
    """One-line description of a run directory for `list` (plain text, not Rich markup)."""
    try:
        run_id = validate_run_id(run_dir.name)
    except ValueError:
        return f"{run_dir.name[:80]} - (invalid run ID)"
    config_file = run_dir / "config.json"
    if not config_file.exists():
        return f"{run_id} - (no config)"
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
        return f"{run_id} - (invalid config)"
    mode = config.get("mode")
    task = config.get("task")
    return (
        f"{run_id} - "
        f"{mode if isinstance(mode, str) else 'unknown'} mode - "
        f"{task[:50] if isinstance(task, str) else 'no task'}"
    )
