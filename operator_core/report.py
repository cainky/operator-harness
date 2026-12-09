"""Run report: deterministic, zero-LLM summary of a completed run.

Reads only from the JSONL event log.  No model calls, no heuristics.
Produces a structured report suitable for CI artifacts, PR attachments,
or MCP client return values.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class FileAction:
    """A file operation recorded during the run."""

    path: str
    action: str  # read, write, delete, patch


@dataclass
class CommandRecord:
    """A command execution recorded during the run."""

    command: str
    exit_code: int | None = None
    duration_ms: float = 0
    success: bool = True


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
    core_api_version: int | None = None

    # Outcome
    status: str = ""  # success, budget, error, loop, etc.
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
        if self.budget_reason:
            d["budget_reason"] = self.budget_reason
        if self.files:
            d["files"] = [{"path": f.path, "action": f.action} for f in self.files]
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
        lines.append(f"Mode:     {self.mode}")
        lines.append(f"Model:    {self.model}")
        lines.append(f"Duration: {self.duration_s:.1f}s")
        lines.append("")

        # Files touched
        if self.files:
            lines.append("FILES TOUCHED")
            seen: set[str] = set()
            for f in self.files:
                key = f"{f.path}:{f.action}"
                if key not in seen:
                    seen.add(key)
                    lines.append(f"  {f.path} ({f.action})")
            lines.append("")

        # Commands run
        if self.commands:
            lines.append("COMMANDS RUN")
            for c in self.commands:
                exit_str = f"exit {c.exit_code}" if c.exit_code is not None else "?"
                dur_str = f"{c.duration_ms / 1000:.1f}s" if c.duration_ms else ""
                lines.append(f"  {c.command} ({exit_str}, {dur_str})")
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
    log_path = run_dir / "run.jsonl"
    if not log_path.exists():
        raise FileNotFoundError(f"Run log not found: {log_path}")

    report = RunReport(run_id=run_dir.name)

    # Load config if available (for budget limits)
    config_path = run_dir / "config.json"
    if config_path.exists():
        try:
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
            report.max_steps = config.get("max_steps")
            report.max_tool_calls = config.get("max_tool_calls")
            report.max_wall_time_s = config.get("max_wall_time_s")
            report.max_spend_usd = config.get("max_spend_usd")
        except (json.JSONDecodeError, OSError):
            pass

    # Track tool_call_id → tool_call event for correlating results
    pending_calls: dict[str, dict[str, Any]] = {}

    with open(log_path, encoding="utf-8") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                ev = json.loads(stripped)
            except json.JSONDecodeError:
                continue

            if not isinstance(ev, dict):
                continue
            event_type = ev.get("event")

            if event_type == "run_start":
                report.mode = ev.get("mode", "")
                report.model = ev.get("model", "")
                report.workspace = ev.get("workspace_root", "")
                report.core_api_version = ev.get("core_api_version")

            elif event_type == "run_end":
                report.status = ev.get("stop_reason", "")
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
                step_id = ev.get("step_id")
                pending_calls[tc_id] = ev

                # File operations
                if tool in _FILE_TOOLS:
                    path = args.get("path", "")
                    if path:
                        report.files.append(FileAction(path=path, action=_FILE_TOOLS[tool]))

                # Commands
                elif tool == "run_cmd":
                    cmd_parts = args.get("cmd", [])
                    cmd_str = (
                        " ".join(str(c) for c in cmd_parts)
                        if isinstance(cmd_parts, list) else str(cmd_parts)
                    )
                    # Will be updated when tool_result arrives
                    report.commands.append(CommandRecord(command=cmd_str))

            elif event_type == "tool_result":
                tc_id = ev.get("tool_call_id", "")
                tool = ev.get("tool", "")
                success = ev.get("success", True)
                step_id = ev.get("step_id")

                # Update command records with exit code and duration
                if tool == "run_cmd" and report.commands:
                    # Find the most recent command without an exit code
                    for cmd in reversed(report.commands):
                        if cmd.exit_code is None:
                            cmd.exit_code = ev.get("exit_code")
                            cmd.duration_ms = ev.get("duration_ms", 0)
                            cmd.success = success
                            break

                # Record failures
                if not success:
                    error_code = ev.get("error_code", "")
                    result_summary = ev.get("result_summary", "")
                    report.failures.append(Failure(
                        step=step_id,
                        kind=error_code or "TOOL_ERROR",
                        detail=f"{tool}: {result_summary}",
                    ))

                pending_calls.pop(tc_id, None)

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
                report.errors.append(f"{error_type}: {error_msg}")

    return report
