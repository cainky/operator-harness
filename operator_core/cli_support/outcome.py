"""What a person sees while a run is going and when it ends.

Everything here is derived from the run log, so it matches what `report` and
`explain` say later. Text is plain and escaped: the model chooses parts of it.
"""

from __future__ import annotations

from pathlib import Path

from operator_core.events import BaseEvent, ErrorEvent, ToolCallEvent, ToolResultEvent
from operator_core.explain import explain_run
from operator_core.report import generate_report

_MAX_LINE = 110
_CHANGES = {"write", "patch", "delete"}


def _one_line(text: str, limit: int = _MAX_LINE) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class ProgressLines:
    """Turn run events into one line per finished action."""

    def __init__(self) -> None:
        self._targets: dict[str, str] = {}

    def line_for(self, event: BaseEvent) -> str | None:
        if isinstance(event, ToolCallEvent):
            cmd = event.args_summary.get("cmd")
            target = " ".join(map(str, cmd)) if isinstance(cmd, list) else event.args_summary.get("path")
            self._targets[event.tool_call_id] = target if isinstance(target, str) else ""
        elif isinstance(event, ToolResultEvent):
            target = self._targets.pop(event.tool_call_id, "")
            if event.tool in ("finish", "need_input", "abort"):
                return None
            outcome = event.result_summary if event.success else (event.error_code or "failed")
            if not event.success and event.exit_code is not None:
                outcome = f"exit code {event.exit_code}"
            return f"  {event.step_id:>3}  " + _one_line(f"{event.tool} {target}".strip(), 72) + f"  -> {_one_line(outcome, 40)}"
        elif isinstance(event, ErrorEvent) and event.error_type == "done_check_failed":
            return "       checks failed" + ("; back to the model" if event.recoverable else "")
        return None


def outcome_text(run_dir: Path, *, checks_configured: bool) -> str:
    """Summarize a finished run and what to do next."""
    explained = explain_run(run_dir)
    report = generate_report(run_dir)
    changed = list(dict.fromkeys(
        f.path for f in report.files if f.action in _CHANGES and f.success is not False
    ))
    lines = []
    steps = explained.total_steps
    effort = f"{steps} step{'' if steps == 1 else 's'}, {explained.wall_time_s:.0f}s"
    if explained.status == "success":
        lines.append(f"Done ({effort})")
        if explained.final_message:
            lines.append(f"Model's summary: {explained.final_message.strip()}")
        lines.append("Checks: passed" if checks_configured
                     else "Checks: none configured, so nothing verified this result")
    else:
        lines.append(f"Stopped: {explained.reason} ({effort}, exit code {explained.exit_code})")
    if explained.status == "check_failed" and explained.last_error:
        lines.append("Last check output:")
        lines.extend(f"  | {line}" for line in explained.last_error.error_message.strip().splitlines()[-15:])
    if changed:
        shown = ", ".join(changed[:10]) + (f" and {len(changed) - 10} more" if len(changed) > 10 else "")
        lines.append(f"Files changed: {shown}")
    elif explained.status != "success":
        lines.append("Files changed: none")
    lines.extend(f"  - {recommendation}" for recommendation in explained.recommendations)
    lines.append(f'Full report: operator-harness report {run_dir.name} --runs-dir "{run_dir.parent}"')
    return "\n".join(lines)
