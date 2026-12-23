"""Golden fixture tests: Core API v1 contract enforcement.

These tests MUST pass on every commit. Any failure indicates a breaking
change to the Core API stable surface.
"""

from __future__ import annotations

import json

from operator_core.report import generate_report
from operator_core.verify import verify_run
from operator_core.version import CORE_API_VERSION, PACKAGE_VERSION, SUPPORTED_API_VERSIONS
from tests.fixtures.golden_v1 import (
    GOLDEN_EVENTS,
    GOLDEN_RUN_ID,
    write_golden_run,
)

# ---------------------------------------------------------------------------
# Core API version contract
# ---------------------------------------------------------------------------


class TestCoreApiVersion:
    """Core API version must be 1 for v1.x releases."""

    def test_core_api_version_is_1(self):
        assert CORE_API_VERSION == 1

    def test_version_1_supported(self):
        assert 1 in SUPPORTED_API_VERSIONS

    def test_package_version_is_1x(self):
        assert PACKAGE_VERSION.startswith("1.")


# ---------------------------------------------------------------------------
# Golden run: verify --strict
# ---------------------------------------------------------------------------


class TestGoldenVerifyStrict:
    """Golden v1 run must always pass verify --strict."""

    def test_verify_strict_passes(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = verify_run(run_dir, strict=True)
        assert report.ok, f"Golden run failed verify --strict: {report.errors}"

    def test_verify_has_correct_event_count(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = verify_run(run_dir, strict=True)
        assert report.total_events == len(GOLDEN_EVENTS)

    def test_verify_has_run_start_and_end(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = verify_run(run_dir, strict=True)
        assert report.has_run_start
        assert report.has_run_end

    def test_verify_core_api_version(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = verify_run(run_dir, strict=True)
        assert report.core_api_version == 1

    def test_verify_artifact_integrity(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = verify_run(run_dir, strict=True)
        assert report.artifacts_checked == 1
        assert report.artifacts_ok == 1
        assert report.artifacts_missing == 0
        assert report.artifacts_corrupted == 0

    def test_verify_no_warnings(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = verify_run(run_dir, strict=True)
        assert len(report.warnings) == 0, f"Unexpected warnings: {report.warnings}"

    def test_verify_no_errors(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = verify_run(run_dir, strict=True)
        assert len(report.errors) == 0, f"Unexpected errors: {report.errors}"


# ---------------------------------------------------------------------------
# Golden run: report
# ---------------------------------------------------------------------------


class TestGoldenReport:
    """Golden v1 run must produce a correct deterministic report."""

    def test_report_metadata(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = generate_report(run_dir)
        assert report.run_id == GOLDEN_RUN_ID
        assert report.status == "success"
        assert report.mode == "normal"
        assert report.model == "test-model"
        assert report.core_api_version == 1

    def test_report_budget(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = generate_report(run_dir)
        assert report.total_steps == 3
        assert report.total_tool_calls == 3
        assert report.total_tokens == 2500
        assert report.duration_s == 60.0
        assert report.max_steps == 50
        assert report.max_tool_calls == 100
        assert report.max_wall_time_s == 600

    def test_report_files(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = generate_report(run_dir)
        assert len(report.files) == 2
        paths = {f.path for f in report.files}
        assert "main.py" in paths
        assert "output.txt" in paths

    def test_report_commands(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = generate_report(run_dir)
        assert len(report.commands) == 1
        assert report.commands[0].command == "echo done"
        assert report.commands[0].exit_code == 0
        assert report.commands[0].success

    def test_report_no_failures(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = generate_report(run_dir)
        assert len(report.failures) == 0
        assert len(report.errors) == 0

    def test_report_json_roundtrip(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = generate_report(run_dir)
        data = json.loads(report.to_json())
        assert data["run_id"] == GOLDEN_RUN_ID
        assert data["status"] == "success"
        assert data["core_api_version"] == 1
        assert "budget" in data
        assert data["budget"]["steps"] == "3 / 50"

    def test_report_text_format(self, tmp_path):
        run_dir = write_golden_run(tmp_path)
        report = generate_report(run_dir)
        text = report.format_text()
        assert GOLDEN_RUN_ID in text
        assert "SUCCESS" in text
        assert "BUDGET USAGE" in text


# ---------------------------------------------------------------------------
# Event schema stability
# ---------------------------------------------------------------------------


class TestGoldenEventSchema:
    """Golden v1 events must contain all required fields."""

    def test_run_start_fields(self):
        ev = GOLDEN_EVENTS[0]
        assert ev["event"] == "run_start"
        required = [
            "event_id", "run_id", "timestamp", "schema_version",
            "core_api_version", "workspace_root", "mode", "model",
        ]
        for field in required:
            assert field in ev, f"Missing required field: {field}"

    def test_run_end_fields(self):
        ev = GOLDEN_EVENTS[-1]
        assert ev["event"] == "run_end"
        required = [
            "event_id", "run_id", "timestamp", "stop_reason",
            "total_steps", "total_tool_calls", "total_tokens", "wall_time_s",
        ]
        for field in required:
            assert field in ev, f"Missing required field: {field}"

    def test_tool_call_fields(self):
        ev = GOLDEN_EVENTS[1]
        assert ev["event"] == "tool_call"
        required = [
            "event_id", "run_id", "timestamp", "tool_call_id", "tool", "args_summary",
        ]
        for field in required:
            assert field in ev, f"Missing required field: {field}"

    def test_tool_result_fields(self):
        ev = GOLDEN_EVENTS[2]
        assert ev["event"] == "tool_result"
        required = [
            "event_id", "run_id", "timestamp", "tool_call_id", "tool",
            "success", "result_summary", "duration_ms", "truncated",
        ]
        for field in required:
            assert field in ev, f"Missing required field: {field}"

    def test_event_ids_monotonic(self):
        ids = [ev["event_id"] for ev in GOLDEN_EVENTS]
        for i in range(1, len(ids)):
            assert ids[i] > ids[i - 1], f"event_id not monotonic at index {i}"

    def test_all_events_have_run_id(self):
        for ev in GOLDEN_EVENTS:
            assert ev["run_id"] == GOLDEN_RUN_ID
