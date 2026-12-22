"""Tests for operator-harness explain: deterministic diagnosis from run logs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from operator_core.explain import explain_run

# ---------------------------------------------------------------------------
# Fixture helpers: write synthetic run.jsonl files
# ---------------------------------------------------------------------------


def _write_jsonl(run_dir: Path, events: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.jsonl"
    with open(log_path, "w") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")


def _base_start(run_id: str = "test_run") -> dict:
    return {
        "event": "run_start",
        "event_id": 1,
        "run_id": run_id,
        "timestamp": "2025-01-01T00:00:00Z",
        "schema_version": "1",
        "workspace_root": "/tmp/ws",
        "mode": "normal",
        "model": "test-model",
    }


def _base_end(
    run_id: str = "test_run",
    stop_reason: str = "success",
    budget_reason: str | None = None,
    steps: int = 5,
    tool_calls: int = 10,
    tokens: int = 1000,
    wall_time: float = 30.0,
    final_message: str | None = None,
) -> dict:
    d = {
        "event": "run_end",
        "event_id": 100,
        "run_id": run_id,
        "timestamp": "2025-01-01T00:01:00Z",
        "stop_reason": stop_reason,
        "total_steps": steps,
        "total_tool_calls": tool_calls,
        "total_tokens": tokens,
        "wall_time_s": wall_time,
    }
    if budget_reason:
        d["budget_reason"] = budget_reason
    if final_message:
        d["final_message"] = final_message
    return d


def _tool_result(
    tool: str = "run_cmd",
    success: bool = True,
    error_code: str | None = None,
    exit_code: int | None = 0,
    event_id: int = 50,
    step_id: int = 3,
    tool_call_id: str = "tc_abc123",
) -> dict:
    d = {
        "event": "tool_result",
        "event_id": event_id,
        "run_id": "test_run",
        "timestamp": "2025-01-01T00:00:30Z",
        "step_id": step_id,
        "tool_call_id": tool_call_id,
        "tool": tool,
        "success": success,
        "result_summary": f"{tool} completed",
        "duration_ms": 150.0,
        "truncated": False,
    }
    if error_code:
        d["error_code"] = error_code
    if exit_code is not None:
        d["exit_code"] = exit_code
    return d


def _error_event(
    error_type: str = "general",
    error_message: str = "something went wrong",
    event_id: int = 55,
) -> dict:
    return {
        "event": "error",
        "event_id": event_id,
        "run_id": "test_run",
        "timestamp": "2025-01-01T00:00:35Z",
        "error_type": error_type,
        "error_message": error_message,
        "recoverable": True,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestExplainBudgetExceeded:
    """Budget exceeded runs should identify which budget tripped."""

    def test_wall_time_exceeded(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _tool_result(),
            _base_end(stop_reason="budget", budget_reason="max_wall_time_s", wall_time=612.4),
        ])
        report = explain_run(run_dir)
        assert report.status == "budget"
        assert report.exit_code == 4
        assert report.budget_reason == "max_wall_time_s"
        assert "max_wall_time_s" in report.reason
        assert "612.4" in report.reason
        assert any("timeout" in r.lower() for r in report.recommendations)

    def test_max_steps_exceeded(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _base_end(stop_reason="budget", budget_reason="max_steps", steps=50),
        ])
        report = explain_run(run_dir)
        assert report.budget_reason == "max_steps"
        assert "50 steps" in report.reason
        assert any("max-steps" in r for r in report.recommendations)

    def test_max_tool_calls_exceeded(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _base_end(stop_reason="budget", budget_reason="max_tool_calls", tool_calls=100),
        ])
        report = explain_run(run_dir)
        assert report.budget_reason == "max_tool_calls"
        assert "100 calls" in report.reason
        assert not any("--max-tool-calls" in r or "--continue" in r for r in report.recommendations)

    def test_error_recommendation_does_not_claim_resume(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [_base_start(), _base_end(stop_reason="error")])
        report = explain_run(run_dir)
        assert any("new run" in r for r in report.recommendations)
        assert not any("--continue" in r for r in report.recommendations)

    def test_consecutive_failures(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _tool_result(success=False, error_code="COMMAND_FAILED"),
            _base_end(stop_reason="budget", budget_reason="max_consecutive_failures"),
        ])
        report = explain_run(run_dir)
        assert report.budget_reason == "max_consecutive_failures"
        assert any("same operation failed" in r for r in report.recommendations)

    def test_budget_without_reason(self, tmp_path):
        """Older run logs without budget_reason should still work."""
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _base_end(stop_reason="budget"),
        ])
        report = explain_run(run_dir)
        assert report.status == "budget"
        assert "not recorded" in report.reason


class TestExplainTimeout:
    """Timeout tool errors should be identified and diagnosed."""

    def test_tool_timeout(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _tool_result(
                tool="run_cmd", success=False, error_code="TIMEOUT",
                exit_code=None, tool_call_id="tc_timeout1"
            ),
            _base_end(stop_reason="budget", budget_reason="max_consecutive_failures"),
        ])
        report = explain_run(run_dir)
        assert report.last_tool is not None
        assert report.last_tool.error_code == "TIMEOUT"
        assert report.last_tool.tool == "run_cmd"


class TestExplainProtocolViolation:
    """Protocol violations should suggest model change."""

    def test_protocol_violation(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _error_event(error_type="protocol_violation", error_message="Malformed JSON"),
            _error_event(error_type="protocol_violation", error_message="Bad tool name", event_id=56),
            _base_end(stop_reason="protocol_violation"),
        ])
        report = explain_run(run_dir)
        assert report.status == "protocol_violation"
        assert report.exit_code == 6
        assert report.protocol_violations == 2
        assert any("model" in r.lower() for r in report.recommendations)


class TestExplainNeedsInput:
    """needs_input runs should suggest interactive rerun."""

    def test_needs_input(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _base_end(stop_reason="needs_input"),
        ])
        report = explain_run(run_dir)
        assert report.status == "needs_input"
        assert report.exit_code == 2
        assert any("interactive" in r.lower() for r in report.recommendations)


class TestExplainSuccess:
    """Successful runs should have no recommendations."""

    def test_success(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _tool_result(),
            _base_end(stop_reason="success"),
        ])
        report = explain_run(run_dir)
        assert report.status == "success"
        assert report.exit_code == 0
        assert report.recommendations == []


class TestExplainLoop:
    def test_loop(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _base_end(stop_reason="loop"),
        ])
        report = explain_run(run_dir)
        assert report.status == "loop"
        assert report.exit_code == 3
        assert any("loop" in r.lower() for r in report.recommendations)


class TestExplainCrash:
    """Run without run_end should be diagnosed as crash."""

    def test_no_run_end(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _tool_result(),
        ])
        report = explain_run(run_dir)
        assert report.status == "error"
        assert "crashed" in report.reason.lower() or "no run_end" in report.reason.lower()

    def test_empty_log(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [])
        with pytest.raises(ValueError, match="empty"):
            explain_run(run_dir)

    def test_missing_log(self, tmp_path):
        run_dir = tmp_path / "nonexistent"
        with pytest.raises(FileNotFoundError):
            explain_run(run_dir)


class TestExplainJsonOutput:
    """to_dict should produce valid JSON-compatible output."""

    def test_to_dict(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _tool_result(success=False, error_code="TIMEOUT"),
            _base_end(stop_reason="budget", budget_reason="max_wall_time_s", wall_time=612.4),
        ])
        report = explain_run(run_dir)
        d = report.to_dict()
        # Should be JSON-serializable
        json.dumps(d)
        assert d["run_id"] == "test_run"
        assert d["status"] == "budget"
        assert d["budget_reason"] == "max_wall_time_s"
        assert "last_tool" in d
        assert d["last_tool"]["error_code"] == "TIMEOUT"


class TestExplainTextFormat:
    """format_text should produce readable output."""

    def test_format_text_contains_key_info(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_jsonl(run_dir, [
            _base_start(),
            _tool_result(),
            _base_end(stop_reason="budget", budget_reason="max_steps", steps=50),
        ])
        report = explain_run(run_dir)
        text = report.format_text()
        assert "test_run" in text
        assert "BUDGET" in text
        assert "max_steps" in text
        assert "Next actions:" in text
