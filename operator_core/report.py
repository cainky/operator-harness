"""Run report: deterministic, zero-LLM summary of a completed run.

Reads only from the JSONL event log.  No model calls, no heuristics.
Produces a structured report suitable for CI artifacts, PR attachments,
or MCP client return values.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from operator_core import chain
from operator_core.tools._anchored_fs import anchored_path

MAX_RUN_CONFIG_BYTES = 1024 * 1024


@dataclass
class FileAction:
    """A file operation attempted during the run."""

    path: str
    action: str  # read, write, delete, patch
    success: bool | None = None


@dataclass
class CommandRecord:
    """A command execution recorded during the run."""

    command: str
    exit_code: int | None = None
    duration_ms: float = 0
    success: bool | None = None


@dataclass
class Failure:
    """A failure event during the run."""

    step: int | None
    kind: str  # POLICY_DENIED, ERROR, TOOL_ERROR
    detail: str


@dataclass
class RunReport:
    """Complete report for a single run."""

    run_id: str

    # Run metadata
    mode: str = ""
    model: str = ""
    workspace: str = ""
    source_workspace: str | None = None
    core_api_version: int | None = None

    # Outcome
    status: str = ""  # success, budget, error, loop, etc.
    checks: str | None = None
    budget_reason: str | None = None
    duration_s: float = 0
    total_steps: int = 0
    total_tool_calls: int = 0
    total_tokens: int = 0

    # Budget limits (from config if available)
    max_steps: int | None = None
    max_tool_calls: int | None = None
    max_wall_time_s: int | None = None
    max_spend_usd: float | None = None

    # Spend (from `spend` events; empty for runs without a wallet)
    spend: list[dict[str, Any]] = field(default_factory=list)
    total_spend_usd: float | None = None

    # Details
    files: list[FileAction] = field(default_factory=list)
    commands: list[CommandRecord] = field(default_factory=list)
    failures: list[Failure] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dict."""
        d: dict[str, Any] = {
            "run_id": self.run_id,
            "status": self.status,
            "mode": self.mode,
            "model": self.model,
            "workspace": self.workspace,
            "duration_s": round(self.duration_s, 1),
            "total_steps": self.total_steps,
            "total_tool_calls": self.total_tool_calls,
            "total_tokens": self.total_tokens,
        }
        if self.core_api_version is not None:
            d["core_api_version"] = self.core_api_version
        if self.source_workspace is not None:
            d["source_workspace"] = self.source_workspace
        if self.checks is not None:
            d["checks"] = self.checks
        if self.budget_reason:
            d["budget_reason"] = self.budget_reason
        if self.files:
            d["files"] = [{"path": f.path, "action": f.action, "success": f.success} for f in self.files]
        if self.commands:
            d["commands"] = [
                {
                    "command": c.command,
                    "exit_code": c.exit_code,
                    "duration_ms": round(c.duration_ms, 1),
                    "success": c.success,
                }
                for c in self.commands
            ]
        if self.failures:
            d["failures"] = [
                {"step": f.step, "kind": f.kind, "detail": f.detail}
                for f in self.failures
            ]
        if self.errors:
            d["errors"] = self.errors
        if self.spend or self.max_spend_usd is not None:
            d["spend"] = {
                "total_usd": self.total_spend_usd or 0.0,
                "max_usd": self.max_spend_usd,
                "payments": self.spend,
            }
        budget: dict[str, str] = {}
        if self.max_steps is not None:
            budget["steps"] = f"{self.total_steps} / {self.max_steps}"
        if self.max_tool_calls is not None:
            budget["tool_calls"] = f"{self.total_tool_calls} / {self.max_tool_calls}"
        if self.max_wall_time_s is not None:
            budget["wall_time"] = f"{self.duration_s:.0f}s / {self.max_wall_time_s}s"
        if budget:
            d["budget"] = budget
        return d

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    def format_text(self) -> str:
        """Format as human-readable report."""
        lines = []

        lines.append(f"Run: {self.run_id}")
        lines.append(f"Status:   {self.status.upper()}")
        if self.checks is not None:
            lines.append(f"Checks:   {self.checks.replace('_', ' ').upper()}")
        lines.append(f"Mode:     {self.mode}")
        lines.append(f"Model:    {self.model}")
        if self.source_workspace is not None:
            lines.append(f"Source workspace: {self.source_workspace}")
        lines.append(f"Duration: {self.duration_s:.1f}s")
        lines.append("")

        # Files touched
        if self.files:
            lines.append("FILE OPERATIONS")
            seen: set[tuple[str, str, bool | None]] = set()
            for f in self.files:
                key = (f.path, f.action, f.success)
                if key not in seen:
                    seen.add(key)
                    outcome = "" if f.success is True else ", failed" if f.success is False else ", result unavailable"
                    lines.append(f"  {f.path} ({f.action}{outcome})")
            lines.append("")

        # Commands run
        if self.commands:
            lines.append("COMMAND ATTEMPTS")
            for c in self.commands:
                details = []
                if c.exit_code is not None:
                    details.append(f"exit {c.exit_code}")
                if c.success is not True:
                    details.append("failed" if c.success is False else "result unavailable")
                if c.duration_ms:
                    details.append(f"{c.duration_ms / 1000:.1f}s")
                lines.append(f"  {c.command} ({', '.join(details) or 'completed'})")
            lines.append("")

        # Failures
        if self.failures:
            lines.append("FAILURES")
            for f in self.failures:
                step_str = f"step {f.step}" if f.step is not None else "?"
                lines.append(f"  {step_str}: {f.kind} {f.detail}")
            lines.append("")

        # Errors
        if self.errors:
            lines.append("ERRORS")
            for e in self.errors:
                lines.append(f"  {e}")
            lines.append("")

        # Budget usage
        lines.append("BUDGET USAGE")
        lines.append(f"  steps:      {self.total_steps}"
                      + (f" / {self.max_steps}" if self.max_steps is not None else ""))
        lines.append(f"  tool calls: {self.total_tool_calls}"
                      + (f" / {self.max_tool_calls}" if self.max_tool_calls is not None else ""))
        lines.append(f"  wall time:  {self.duration_s:.0f}s"
                      + (f" / {self.max_wall_time_s}s" if self.max_wall_time_s is not None else ""))
        lines.append(f"  tokens:     {self.total_tokens}")
        if self.spend or self.max_spend_usd is not None:
            total = self.total_spend_usd or 0.0
            paid = sum(1 for p in self.spend if p.get("settled_usd"))
            lines.append(f"  spend:      ${total:.4f}"
                          + (f" / ${self.max_spend_usd:.4f}" if self.max_spend_usd is not None else "")
                          + f" ({paid} paid, {len(self.spend) - paid} denied/failed)")
            for p in self.spend:
                lines.append(f"    {p.get('settlement_status')}: {p.get('url')} "
                             f"quoted ${p.get('quoted_usd', 0):.4f} [{p.get('verdict')}, "
                             f"{p.get('policy_decision')}]")

        return "\n".join(lines)


# Tool names that represent file operations
_FILE_TOOLS: dict[str, str] = {
    "read_file": "read",
    "write_file": "write",
    "delete_file": "delete",
    "apply_patch": "patch",
}


def generate_report(run_dir: Path) -> RunReport:
    """Generate a report from a run directory.

    Args:
        run_dir: Path to the run directory (containing run.jsonl and optionally config.json).

    Returns:
        RunReport with extracted facts.

    Raises:
        FileNotFoundError: If run.jsonl doesn't exist.
    """
    run_dir = Path(os.path.abspath(run_dir))
    log_path = run_dir / "run.jsonl"
    if not log_path.exists():
        raise FileNotFoundError(f"Run log not found: {log_path}")

    report = RunReport(run_id=run_dir.name)

    # Load config if available (for budget limits)
    config_path = run_dir / "config.json"
    if config_path.exists():
        try:
            with anchored_path(run_dir, config_path) as safe_config:
                raw_config = safe_config.read(MAX_RUN_CONFIG_BYTES)
            chain.check_json_complexity(raw_config)
            config = json.loads(raw_config.decode("utf-8"))
            if isinstance(config, dict):
                report.max_steps = config.get("max_steps")
                report.max_tool_calls = config.get("max_tool_calls")
                report.max_wall_time_s = config.get("max_wall_time_s", config.get("timeout"))
                report.max_spend_usd = config.get("max_spend_usd")
        except (json.JSONDecodeError, OSError, UnicodeError, ValueError, RecursionError):
            pass

    # Track attempts by ID so missing or out-of-order results stay distinguishable.
    pending_calls: dict[str, tuple[str, FileAction | CommandRecord | None]] = {}

    for _, raw_line in chain.iter_log_lines(log_path):
        stripped = raw_line.decode("utf-8").strip()
        if not stripped:
            continue
        try:
            chain.check_json_complexity(raw_line)
            ev = json.loads(stripped)
        except (json.JSONDecodeError, chain.RunLogJsonComplexityError):
            report.errors.append("Run log contains an invalid or over-complex JSON event")
            continue

        if not isinstance(ev, dict):
            continue
        event_type = ev.get("event")

        if event_type == "run_start":
            report.mode = ev.get("mode", "")
            report.model = ev.get("model", "")
            report.workspace = ev.get("workspace_root", "")
            source_workspace = ev.get("source_workspace")
            report.source_workspace = source_workspace if isinstance(source_workspace, str) and source_workspace else None
            report.core_api_version = ev.get("core_api_version")

        elif event_type == "run_end":
            report.status = ev.get("stop_reason", "")
            checks = ev.get("checks")
            report.checks = checks if isinstance(checks, str) and checks else None
            report.total_steps = ev.get("total_steps", 0)
            report.total_tool_calls = ev.get("total_tool_calls", 0)
            report.total_tokens = ev.get("total_tokens", 0)
            report.duration_s = ev.get("wall_time_s", 0)
            report.budget_reason = ev.get("budget_reason")
            report.total_spend_usd = ev.get("total_spend_usd")

        elif event_type == "tool_call":
            tool = ev.get("tool", "")
            args = ev.get("args_summary", {})
            if not isinstance(args, dict):
                args = {}
            tc_id = ev.get("tool_call_id", "")
            record: FileAction | CommandRecord | None = None

            # File operations
            if tool in _FILE_TOOLS:
                path = args.get("path", "")
                if path:
                    record = FileAction(path=path, action=_FILE_TOOLS[tool])
                    report.files.append(record)

            # Commands
            elif tool == "run_cmd":
                cmd_parts = args.get("cmd", [])
                cmd_str = (
                    " ".join(str(c) for c in cmd_parts)
                    if isinstance(cmd_parts, list) else str(cmd_parts)
                ) or "[empty command]"
                record = CommandRecord(command=cmd_str)
                report.commands.append(record)
            pending_calls[tc_id] = (tool, record)

        elif event_type == "tool_result":
            tc_id = ev.get("tool_call_id", "")
            tool = ev.get("tool", "")
            success = ev.get("success")
            step_id = ev.get("step_id")

            pending = pending_calls.pop(tc_id, None)
            if pending is not None and pending[0] == tool and pending[1] is not None:
                record = pending[1]
                record.success = success if isinstance(success, bool) else None
                if isinstance(record, CommandRecord):
                    record.exit_code = ev.get("exit_code")
                    record.duration_ms = ev.get("duration_ms", 0)

            # Record failures
            if success is False:
                error_code = ev.get("error_code", "")
                result_summary = ev.get("result_summary", "")
                report.failures.append(Failure(
                    step=step_id,
                    kind=error_code or "TOOL_ERROR",
                    detail=f"{tool}: {result_summary}",
                ))

        elif event_type == "policy_decision":
            decision = ev.get("decision", "")
            # "prompt" only means the user was asked; a refusal shows up as USER_DENIED
            # on the tool_result, so only real denials are failures here.
            if decision in ("deny", "hard_deny"):
                tool = ev.get("tool", "")
                reasons = ev.get("reason_codes", [])
                step_id = ev.get("step_id")
                report.failures.append(Failure(
                    step=step_id,
                    kind="POLICY_DENIED",
                    detail=f"{tool} ({', '.join(reasons)})",
                ))

        elif event_type == "spend":
            report.spend.append({
                k: ev.get(k) for k in (
                    "url", "verdict", "policy_decision", "quoted_usd", "settled_usd",
                    "network", "pay_to", "tx_hash", "settlement_status", "step_id",
                ) if ev.get(k) is not None
            })

        elif event_type == "error":
            error_type = ev.get("error_type", "")
            error_msg = ev.get("error_message", "")
            if ev.get("recoverable") is True:
                error_type = f"{error_type} (retryable)"
            report.errors.append(f"{error_type}: {error_msg}")

    return report
