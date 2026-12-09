"""Tests for operator-harness report: deterministic run summary generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from operator_core.report import (
    generate_report,
)

# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _write_run(
    run_dir: Path,
    events: list[dict],
    config: dict | None = None,
) -> None:
    """Write a synthetic run directory."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "artifacts").mkdir(exist_ok=True)

    with open(run_dir / "run.jsonl", "w") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")

    if config is not None:
        with open(run_dir / "config.json", "w") as f:
            json.dump(config, f)


def _run_start(**kwargs) -> dict:
    base = {
        "event": "run_start",
        "event_id": 1,
        "run_id": "test_run",
        "timestamp": "2025-01-01T00:00:00Z",
        "schema_version": "1.0",
        "core_api_version": 1,
        "workspace_root": "/tmp/ws",
        "mode": "normal",
        "model": "test-model",
    }
    base.update(kwargs)
    return base


def _run_end(**kwargs) -> dict:
    base = {
        "event": "run_end",
        "event_id": 100,
        "run_id": "test_run",
        "timestamp": "2025-01-01T00:01:00Z",
        "stop_reason": "success",
        "total_steps": 3,
        "total_tool_calls": 5,
        "total_tokens": 1500,
        "wall_time_s": 42.5,
    }
    base.update(kwargs)
    return base


def _tool_call(event_id: int, tool: str, args: dict, step_id: int = 1) -> dict:
    return {
        "event": "tool_call",
        "event_id": event_id,
        "run_id": "test_run",
        "timestamp": "2025-01-01T00:00:10Z",
        "tool_call_id": f"tc_{event_id}",
        "tool": tool,
        "args_summary": args,
        "step_id": step_id,
    }


def _tool_result(
    event_id: int,
    tc_id: int,
    tool: str,
    success: bool = True,
    exit_code: int | None = None,
    duration_ms: float = 100,
    result_summary: str = "ok",
    error_code: str | None = None,
    step_id: int = 1,
) -> dict:
    d = {
        "event": "tool_result",
        "event_id": event_id,
        "run_id": "test_run",
        "timestamp": "2025-01-01T00:00:11Z",
        "tool_call_id": f"tc_{tc_id}",
        "tool": tool,
        "success": success,
        "result_summary": result_summary,
        "duration_ms": duration_ms,
        "truncated": False,
        "step_id": step_id,
    }
    if exit_code is not None:
        d["exit_code"] = exit_code
    if error_code is not None:
        d["error_code"] = error_code
    return d


# ---------------------------------------------------------------------------
# Tests: generate_report
# ---------------------------------------------------------------------------


class TestGenerateReportBasic:
    """Basic report generation from minimal run."""

    def test_minimal_run(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_run(run_dir, [_run_start(), _run_end()])

        report = generate_report(run_dir)
        assert report.run_id == "test_run"
        assert report.status == "success"
        assert report.mode == "normal"
        assert report.model == "test-model"
        assert report.duration_s == 42.5
        assert report.total_steps == 3
        assert report.total_tool_calls == 5
        assert report.total_tokens == 1500
        assert report.core_api_version == 1

    def test_missing_log_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            generate_report(tmp_path / "nonexistent")


class TestGenerateReportFiles:
    """File operations are tracked."""

    def test_file_read(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            _tool_call(2, "read_file", {"path": "src/main.py"}),
            _tool_result(3, 2, "read_file"),
            _run_end(),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        assert len(report.files) == 1
        assert report.files[0].path == "src/main.py"
        assert report.files[0].action == "read"

    def test_file_write(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            _tool_call(2, "write_file", {"path": "out.txt", "content": "hello"}),
            _tool_result(3, 2, "write_file"),
            _run_end(),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        assert len(report.files) == 1
        assert report.files[0].action == "write"

    def test_file_delete(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            _tool_call(2, "delete_file", {"path": "temp.txt"}),
            _tool_result(3, 2, "delete_file"),
            _run_end(),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        assert len(report.files) == 1
        assert report.files[0].action == "delete"

    def test_file_patch(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            _tool_call(2, "apply_patch", {"path": "main.py", "old_text": "a", "new_text": "b"}),
            _tool_result(3, 2, "apply_patch"),
            _run_end(),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        assert len(report.files) == 1
        assert report.files[0].action == "patch"

    def test_multiple_files(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            _tool_call(2, "read_file", {"path": "a.py"}),
            _tool_result(3, 2, "read_file"),
            _tool_call(4, "write_file", {"path": "b.py", "content": "x"}),
            _tool_result(5, 4, "write_file"),
            _run_end(),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        assert len(report.files) == 2


class TestGenerateReportCommands:
    """Command execution is tracked."""

    def test_command_with_exit_code(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            _tool_call(2, "run_cmd", {"cmd": ["pytest", "tests/"]}),
            _tool_result(3, 2, "run_cmd", exit_code=0, duration_ms=2300),
            _run_end(),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        assert len(report.commands) == 1
        assert report.commands[0].command == "pytest tests/"
        assert report.commands[0].exit_code == 0
        assert report.commands[0].duration_ms == 2300

    def test_failed_command(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            _tool_call(2, "run_cmd", {"cmd": ["make", "build"]}),
            _tool_result(3, 2, "run_cmd", success=False, exit_code=2, duration_ms=500,
                         result_summary="Error: TIMEOUT: command timed out",
                         error_code="TIMEOUT"),
            _run_end(),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        assert len(report.commands) == 1
        assert report.commands[0].exit_code == 2
        assert not report.commands[0].success
        assert len(report.failures) == 1
        assert report.failures[0].kind == "TIMEOUT"


class TestGenerateReportFailures:
    """Failures and policy denials are tracked."""

    def test_tool_failure(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            _tool_call(2, "write_file", {"path": ".env", "content": "secret"}),
            _tool_result(3, 2, "write_file", success=False,
                         error_code="SENSITIVE_PATH_DENIED",
                         result_summary="Error: SENSITIVE_PATH_DENIED: access denied",
                         step_id=1),
            _run_end(),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        assert len(report.failures) == 1
        assert report.failures[0].kind == "SENSITIVE_PATH_DENIED"

    def test_policy_denial(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            {
                "event": "policy_decision",
                "event_id": 2,
                "run_id": "test_run",
                "timestamp": "2025-01-01T00:00:10Z",
                "tool": "run_cmd",
                "decision": "deny",
                "reason_codes": ["DANGEROUS_COMMAND"],
                "step_id": 1,
            },
            _run_end(),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        assert len(report.failures) == 1
        assert report.failures[0].kind == "POLICY_DENIED"
        assert "DANGEROUS_COMMAND" in report.failures[0].detail

    def test_error_events(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            {
                "event": "error",
                "event_id": 2,
                "run_id": "test_run",
                "timestamp": "2025-01-01T00:00:10Z",
                "error_type": "ProviderError",
                "error_message": "Connection refused",
                "recoverable": False,
            },
            _run_end(stop_reason="error"),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        assert len(report.errors) == 1
        assert "ProviderError" in report.errors[0]
        assert report.status == "error"


class TestGenerateReportBudget:
    """Budget info from config."""

    def test_budget_from_config(self, tmp_path):
        run_dir = tmp_path / "test_run"
        config = {
            "max_steps": 50,
            "max_tool_calls": 100,
            "max_wall_time_s": 600,
        }
        _write_run(run_dir, [_run_start(), _run_end()], config=config)
        report = generate_report(run_dir)
        assert report.max_steps == 50
        assert report.max_tool_calls == 100
        assert report.max_wall_time_s == 600

    def test_budget_exceeded(self, tmp_path):
        run_dir = tmp_path / "test_run"
        config = {"max_steps": 50}
        events = [
            _run_start(),
            _run_end(stop_reason="budget", budget_reason="max_steps exceeded"),
        ]
        _write_run(run_dir, events, config=config)
        report = generate_report(run_dir)
        assert report.status == "budget"
        assert report.budget_reason == "max_steps exceeded"

    def test_no_config(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_run(run_dir, [_run_start(), _run_end()])
        report = generate_report(run_dir)
        assert report.max_steps is None


# ---------------------------------------------------------------------------
# Tests: output formats
# ---------------------------------------------------------------------------


class TestReportFormatText:
    """Human-readable text output."""

    def test_minimal_text(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_run(run_dir, [_run_start(), _run_end()])
        report = generate_report(run_dir)
        text = report.format_text()
        assert "test_run" in text
        assert "SUCCESS" in text
        assert "normal" in text
        assert "BUDGET USAGE" in text
        assert "42.5s" in text

    def test_text_with_files_and_commands(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            _tool_call(2, "read_file", {"path": "main.py"}),
            _tool_result(3, 2, "read_file"),
            _tool_call(4, "run_cmd", {"cmd": ["pytest"]}),
            _tool_result(5, 4, "run_cmd", exit_code=0, duration_ms=5000),
            _run_end(),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        text = report.format_text()
        assert "FILES TOUCHED" in text
        assert "main.py" in text
        assert "COMMANDS RUN" in text
        assert "pytest" in text

    def test_text_deduplicates_files(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            _tool_call(2, "read_file", {"path": "a.py"}),
            _tool_result(3, 2, "read_file"),
            _tool_call(4, "read_file", {"path": "a.py"}),
            _tool_result(5, 4, "read_file"),
            _run_end(),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        text = report.format_text()
        # Same file+action should appear only once in text
        assert text.count("a.py (read)") == 1


class TestReportFormatJson:
    """JSON output."""

    def test_json_minimal(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_run(run_dir, [_run_start(), _run_end()])
        report = generate_report(run_dir)
        data = json.loads(report.to_json())
        assert data["run_id"] == "test_run"
        assert data["status"] == "success"
        assert data["duration_s"] == 42.5
        assert data["core_api_version"] == 1

    def test_json_with_budget(self, tmp_path):
        run_dir = tmp_path / "test_run"
        config = {"max_steps": 50, "max_tool_calls": 100, "max_wall_time_s": 600}
        _write_run(run_dir, [_run_start(), _run_end()], config=config)
        report = generate_report(run_dir)
        data = json.loads(report.to_json())
        assert "budget" in data
        assert data["budget"]["steps"] == "3 / 50"

    def test_json_omits_empty_lists(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_run(run_dir, [_run_start(), _run_end()])
        report = generate_report(run_dir)
        data = json.loads(report.to_json())
        assert "files" not in data
        assert "commands" not in data
        assert "failures" not in data
        assert "errors" not in data

    def test_json_includes_populated_lists(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = [
            _run_start(),
            _tool_call(2, "read_file", {"path": "a.py"}),
            _tool_result(3, 2, "read_file"),
            _run_end(),
        ]
        _write_run(run_dir, events)
        report = generate_report(run_dir)
        data = json.loads(report.to_json())
        assert "files" in data
        assert data["files"][0]["path"] == "a.py"
        assert data["files"][0]["action"] == "read"
