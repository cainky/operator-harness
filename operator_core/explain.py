"""Run explanation: deterministic diagnosis from event logs.

Parses a run.jsonl and produces a structured ExplainReport with:
- What stopped the run (stop reason + exit code)
- Where it failed (last tool call, last error)
- Why (specific budget, error_code)
- What to do next (deterministic recommendation mapping)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from operator_core.engine.state import STOP_REASONS
from operator_core.policy.engine import USER_NOT_AVAILABLE

_EXIT_CODES = {reason.value: code.value for code, reason in STOP_REASONS.items()}


@dataclass
class LastTool:
    """Last tool call info for explain."""

    step: int | None
    tool: str
    tool_call_id: str
    success: bool
    error_code: str | None = None
    exit_code: int | None = None
    duration_ms: float = 0
    result_summary: str = ""


@dataclass
class LastError:
    """Last error event info."""

    step: int | None
    error_type: str
    error_message: str
    recoverable: bool


@dataclass
class LastPolicy:
    """Last policy decision info."""

    step: int | None
    tool: str
    decision: str
    reason_codes: list[str] = field(default_factory=list)


@dataclass
class ExplainReport:
    """Deterministic diagnosis of a run."""

    run_id: str
    status: str  # stop_reason value
    exit_code: int
    reason: str  # Human-readable reason
    budget_reason: str | None = None
    final_message: str | None = None
    model: str = ""
    provider: str = ""
    denied_operations: int = 0

    # Last actionable context
    last_tool: LastTool | None = None
    last_error: LastError | None = None
    last_policy: LastPolicy | None = None
    last_successful_tool: LastTool | None = None

    # Stats
    total_steps: int = 0
    total_tool_calls: int = 0
    total_tokens: int = 0
    wall_time_s: float = 0.0

    # Recommendations
    recommendations: list[str] = field(default_factory=list)

    @property
    def failed_check(self) -> bool:
        """Whether an operator check was still failing when the run stopped."""
        return (self.status != "success" and self.last_error is not None
                and self.last_error.error_type == "done_check_failed")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        d: dict[str, Any] = {
            "run_id": self.run_id,
            "status": self.status,
            "exit_code": self.exit_code,
            "reason": self.reason,
        }
        if self.budget_reason:
            d["budget_reason"] = self.budget_reason
        if self.last_tool:
            d["last_tool"] = {
                "step": self.last_tool.step,
                "tool": self.last_tool.tool,
                "tool_call_id": self.last_tool.tool_call_id,
                "success": self.last_tool.success,
                "error_code": self.last_tool.error_code,
                "exit_code": self.last_tool.exit_code,
                "duration_ms": self.last_tool.duration_ms,
            }
        if self.last_error:
            d["last_error"] = {
                "step": self.last_error.step,
                "error_type": self.last_error.error_type,
                "error_message": self.last_error.error_message,
                "recoverable": self.last_error.recoverable,
            }
        if self.last_policy:
            d["last_policy"] = {
                "step": self.last_policy.step,
                "tool": self.last_policy.tool,
                "decision": self.last_policy.decision,
            }
        d["total_steps"] = self.total_steps
        d["total_tool_calls"] = self.total_tool_calls
        d["wall_time_s"] = self.wall_time_s
        d["recommendations"] = self.recommendations
        return d

    def format_text(self) -> str:
        """Format as human-readable text."""
        lines = [
            f"Run {self.run_id}",
            f"Status: {self.status.upper()} (exit {self.exit_code})",
            f"Reason: {self.reason}",
            "",
        ]

        if self.last_tool:
            lines.append("Last tool call:")
            lines.append(
                f"  step {self.last_tool.step}  {self.last_tool.tool}  "
                f"tc_{self.last_tool.tool_call_id[:8]}"
            )
            if self.last_tool.error_code:
                lines.append(f"  error_code={self.last_tool.error_code}")
            if self.last_tool.exit_code is not None:
                lines.append(f"  exit_code={self.last_tool.exit_code}")
            lines.append(
                f"  duration={self.last_tool.duration_ms:.0f}ms"
            )
            lines.append("")

        lines.append("Context:")
        if self.last_successful_tool:
            lines.append(
                f"  last successful tool: {self.last_successful_tool.tool} "
                f"({self.last_successful_tool.result_summary[:60]})"
            )
        if self.last_policy:
            lines.append(
                f"  last policy decision: {self.last_policy.decision} "
                f"({self.last_policy.tool})"
            )
        lines.append(
            f"  steps: {self.total_steps}  tool_calls: {self.total_tool_calls}  "
            f"wall_time: {self.wall_time_s:.1f}s"
        )
        lines.append("")

        if self.recommendations:
            lines.append("Next actions:")
            for rec in self.recommendations:
                lines.append(f"  - {rec}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Deterministic recommendation mapping
# ---------------------------------------------------------------------------


_RERUN_CHECK = "Run your --check command yourself, with the same runner and image: it may be the check that is broken"


def _budget_recommendations(budget_reason: str | None, report: ExplainReport) -> list[str]:
    """Generate recommendations for budget exceeded runs."""
    recs = []
    if budget_reason == "max_wall_time_s":
        recs.append(
            f"Increase timeout (--timeout) or reduce task scope "
            f"(elapsed {report.wall_time_s:.1f}s)"
        )
    elif budget_reason == "max_steps":
        recs.append(
            f"Increase max steps (--max-steps) or simplify the task "
            f"(used {report.total_steps} steps)"
        )
    elif budget_reason == "max_tool_calls":
        recs.append(
            f"Break the task into smaller runs to reduce tool calls "
            f"(used {report.total_tool_calls} calls)"
        )
    elif budget_reason == "max_consecutive_failures":
        recs.append("Inspect the last tool error: the same operation failed repeatedly")
        if report.last_tool and report.last_tool.error_code:
            recs.append(f"Last error: {report.last_tool.error_code}")
        recs.append("Try --mode safe to get prompted before risky operations")
    elif budget_reason == "max_total_failures":
        recs.append("Too many total failures; review run log for patterns")
        recs.append("Try --mode safe or use --runner docker for isolation")
    else:
        recs.append("A budget limit was exceeded; check run config")

    recs.append("Start a new run with an updated task; review the previous run log first")
    return recs


def _provider_recommendations(report: ExplainReport, message: str) -> list[str]:
    """What to do when the model server could not be used."""
    local = report.provider == "ollama"
    if message.startswith("HTTP 404"):
        return [f"Download the model with: ollama pull {report.model}" if local
                else "Check the model name (--model) and --base-url",
                "Or choose another model with --model"]
    if message.startswith(("HTTP 401", "HTTP 403")):
        return ["Check the API key (--api-key, OPENAI_API_KEY or ANTHROPIC_API_KEY)"]
    if message.startswith(("HTTP", "Rate limit", "Server error")):
        return ["The server refused the request; check its status and limits, then try again"]
    return ["Start Ollama with: ollama serve" if local
            else "Check that the model server is running and --base-url is right",
            "Run operator-harness doctor to test the connection"]


def _recommendations(report: ExplainReport) -> list[str]:
    """Build deterministic recommendation list from report state."""
    recs = _status_recommendations(report)
    if report.failed_check and report.status != "check_failed":
        recs.insert(0, _RERUN_CHECK)
    if report.denied_operations and report.status in ("budget", "loop", "protocol_violation", "abort"):
        noun = "command was" if report.denied_operations == 1 else "commands were"
        recs.insert(0, f"{report.denied_operations} {noun} denied because nobody was there to approve. Run it in "
                       "a terminal, or use --tier isolated")
    return recs


def _status_recommendations(report: ExplainReport) -> list[str]:
    status = report.status

    if status == "success":
        return []

    if status == "budget":
        return _budget_recommendations(report.budget_reason, report)

    if status == "protocol_violation":
        recs = [
            "Try a different/larger model (--model)",
        ]
        if report.last_error:
            recs.insert(0, f"Last error: {report.last_error.error_message[:100]}")
        return recs

    if status == "check_failed":
        return [
            _RERUN_CHECK,
            "Try a stronger model (--model) or raise the round limit (--check-rounds)",
        ]

    if status == "needs_input":
        return ["Runs are not interactive: start a new run with the answer in the task"]

    if status == "loop":
        recs = [
            "The task may need more specific instructions",
            "Try breaking the task into smaller steps",
        ]
        return recs

    if status == "user_abort":
        return []

    if status == "abort":
        recs = ["The model chose to abort the run"]
        if report.last_tool and report.last_tool.result_summary:
            recs.append(f"Abort reason: {report.last_tool.result_summary[:100]}")
        return recs

    if status == "error":
        recs = []
        if report.last_error and report.last_error.error_type == "provider_response_truncated":
            return ["The model's answer was longer than allowed: raise --output-tokens and --context-tokens",
                    "Or choose another model with --model"]
        if report.last_error and report.last_error.error_type == "provider_error":
            return _provider_recommendations(report, report.last_error.error_message)
        if report.last_error:
            recs.append(f"Error: {report.last_error.error_message[:120]}")
        if report.last_tool and report.last_tool.error_code == "TIMEOUT":
            recs.append("A command timed out; increase command timeout or use --runner docker")
        elif report.last_tool and report.last_tool.error_code == "KILL_FAILED":
            recs.append("A process could not be killed; use --runner docker for isolation")
        elif report.last_tool and report.last_tool.error_code:
            recs.append(f"Last tool error: {report.last_tool.error_code}")
        recs.append("Start a new run with an updated task; review the previous run log first")
        return recs

    return [f"Unknown stop reason: {status}"]


# ---------------------------------------------------------------------------
# Core explain function
# ---------------------------------------------------------------------------


_REASONS = {
    "success": "Run completed successfully",
    "budget": "Budget exceeded (specific budget not recorded)",
    "protocol_violation": "The model kept answering without a valid tool call",
    "check_failed": "Model called finish but the operator checks kept failing",
    "loop": "Loop detected: the model repeated the same tool calls",
    "user_abort": "Run cancelled by user",
}


def _reason(run_end: dict[str, Any], last_error: dict[str, Any] | None) -> str:
    """One line saying why the run stopped."""
    status = run_end.get("stop_reason", "error")
    message = run_end.get("final_message")
    budget = run_end.get("budget_reason")
    if status == "budget" and budget:
        used = ""
        if budget == "max_wall_time_s":
            used = f" (elapsed {run_end.get('wall_time_s', 0):.1f}s)"
        elif budget == "max_steps":
            used = f" (used {run_end.get('total_steps', 0)} steps)"
        elif budget == "max_tool_calls":
            used = f" (used {run_end.get('total_tool_calls', 0)} calls)"
        return f"{budget} exceeded{used}"
    if status == "needs_input":
        return "The model needs an answer before it can continue" + (f": {message[:300]}" if message else "")
    if status == "abort":
        return "Model chose to abort" + (f": {message[:100]}" if message else "")
    if status in _REASONS:
        return _REASONS[status]
    reason = message or "Run ended with an error"
    if last_error and last_error.get("error_type") == "provider_error":
        reason += f": {last_error.get('error_message', '')[:300].strip()}"
    return reason


def _read_events(log_path: Path) -> list[dict[str, Any]]:
    from operator_core import chain

    if not log_path.exists():
        raise FileNotFoundError(f"Run log not found: {log_path}")
    events = []
    for _, raw_line in chain.iter_log_lines(log_path):
        chain.check_json_complexity(raw_line)
        stripped = raw_line.decode("utf-8").strip()
        if stripped:
            event = json.loads(stripped)
            if not isinstance(event, dict):
                raise ValueError("Run log event must be a JSON object")
            events.append(event)
    if not events:
        raise ValueError(f"Run log is empty: {log_path}")
    return events


def _last_tool(event: dict[str, Any]) -> LastTool:
    return LastTool(
        step=event.get("step_id"),
        tool=event.get("tool", ""),
        tool_call_id=event.get("tool_call_id", ""),
        success=event.get("success", False),
        error_code=event.get("error_code"),
        exit_code=event.get("exit_code"),
        duration_ms=event.get("duration_ms", 0),
        result_summary=event.get("result_summary", ""),
    )


def _last_error(event: dict[str, Any]) -> LastError:
    return LastError(
        step=event.get("step_id"),
        error_type=event.get("error_type", ""),
        error_message=event.get("error_message", ""),
        recoverable=event.get("recoverable", False),
    )


def explain_run(run_dir: Path) -> ExplainReport:
    """Say why a run stopped and what to do next.

    Raises FileNotFoundError without a run.jsonl, and ValueError for an empty or invalid one.
    """
    events = _read_events(run_dir / "run.jsonl")
    # The last event of each type; a damaged log can hold any JSON value as the type.
    last = {event["event"]: event for event in events if isinstance(event.get("event"), str)}
    run_end, error, policy = last.get("run_end"), last.get("error"), last.get("policy_decision")
    first_or_end = last.get("run_start") or run_end
    run_id = first_or_end.get("run_id", "") if first_or_end else run_dir.name

    if run_end is None:
        return ExplainReport(
            run_id=run_id,
            status="error",
            exit_code=1,
            reason="Run log has no run_end event; the run may have crashed or is still running",
            last_error=_last_error(error) if error else None,
            recommendations=[
                "Check if the process is still running",
                "If crashed, inspect last events in run.jsonl for cause",
            ],
        )

    request = last.get("model_request", {})
    tool = last.get("tool_result")
    succeeded = next((event for event in reversed(events)
                      if event.get("event") == "tool_result" and event.get("success")), None)
    status = run_end.get("stop_reason", "error")
    report = ExplainReport(
        run_id=run_id,
        status=status,
        exit_code=_EXIT_CODES.get(status, 1),
        reason=_reason(run_end, error),
        budget_reason=run_end.get("budget_reason"),
        final_message=run_end.get("final_message"),
        model=str(request.get("model") or ""),
        provider=str(request.get("provider") or ""),
        denied_operations=sum(
            event.get("event") == "policy_decision" and USER_NOT_AVAILABLE in (event.get("reason_codes") or [])
            for event in events
        ),
        last_tool=_last_tool(tool) if tool else None,
        last_successful_tool=_last_tool(succeeded) if succeeded and succeeded is not tool else None,
        last_error=_last_error(error) if error else None,
        last_policy=LastPolicy(
            step=policy.get("step_id"),
            tool=policy.get("tool", ""),
            decision=policy.get("decision", ""),
            reason_codes=policy.get("reason_codes", []),
        ) if policy else None,
        total_steps=run_end.get("total_steps", 0),
        total_tool_calls=run_end.get("total_tool_calls", 0),
        total_tokens=run_end.get("total_tokens", 0),
        wall_time_s=run_end.get("wall_time_s", 0.0),
    )
    report.recommendations = _recommendations(report)
    return report
