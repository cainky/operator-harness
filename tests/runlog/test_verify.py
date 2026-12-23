"""Tests for operator-harness replay --verify: run log integrity checking."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from operator_core import verify as verify_module
from operator_core.chain import chain_of_file
from operator_core.verify import verify_run

# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _write_run(
    run_dir: Path,
    events: list[dict],
    artifacts: dict[str, bytes] | None = None,
) -> None:
    """Write a synthetic run directory with JSONL and optional artifacts."""
    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    log_path = run_dir / "run.jsonl"
    with open(log_path, "w") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")

    if artifacts:
        for name, data in artifacts.items():
            (artifacts_dir / name).write_bytes(data)


def _hash12(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def _minimal_events() -> list[dict]:
    """Minimal valid run log with run_start + run_end."""
    return [
        {
            "event": "run_start",
            "event_id": 1,
            "run_id": "test_run",
            "timestamp": "2025-01-01T00:00:00Z",
            "schema_version": "1",
            "workspace_root": "/tmp/ws",
            "mode": "normal",
            "model": "test-model",
        },
        {
            "event": "tool_call",
            "event_id": 2,
            "run_id": "test_run",
            "timestamp": "2025-01-01T00:00:10Z",
            "tool_call_id": "tc_1",
            "tool": "read_file",
            "args_summary": {"path": "test.txt"},
        },
        {
            "event": "tool_result",
            "event_id": 3,
            "run_id": "test_run",
            "timestamp": "2025-01-01T00:00:11Z",
            "tool_call_id": "tc_1",
            "tool": "read_file",
            "success": True,
            "result_summary": "read 100 bytes",
            "duration_ms": 5.0,
            "truncated": False,
        },
        {
            "event": "run_end",
            "event_id": 4,
            "run_id": "test_run",
            "timestamp": "2025-01-01T00:01:00Z",
            "stop_reason": "success",
            "total_steps": 1,
            "total_tool_calls": 1,
            "total_tokens": 500,
            "wall_time_s": 60.0,
        },
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestVerifyValidRun:
    """Valid run log should pass verification."""

    def test_valid_run_passes(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_run(run_dir, _minimal_events())
        report = verify_run(run_dir)
        assert report.ok
        assert report.total_events == 4
        assert report.has_run_start
        assert report.has_run_end
        assert len(report.errors) == 0

    def test_valid_with_artifacts(self, tmp_path):
        run_dir = tmp_path / "test_run"
        artifact_data = b"hello world"
        events = _minimal_events()
        # Add artifact reference to tool_result
        events[2]["result_artifact"] = "result_tc1.txt"
        events[2]["sha256"] = _hash12(artifact_data)

        _write_run(run_dir, events, artifacts={"result_tc1.txt": artifact_data})
        report = verify_run(run_dir)
        assert report.ok
        assert report.artifacts_checked == 1
        assert report.artifacts_ok == 1


class TestVerifyMissingArtifact:
    """Missing artifacts should warn (or error in strict)."""

    def test_missing_artifact_non_strict(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        events[2]["result_artifact"] = "missing.txt"

        _write_run(run_dir, events)
        report = verify_run(run_dir, strict=False)
        assert report.ok  # Warning only in non-strict
        assert report.artifacts_missing == 1
        assert len(report.warnings) >= 1

    def test_missing_artifact_strict(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        events[2]["result_artifact"] = "missing.txt"

        _write_run(run_dir, events)
        report = verify_run(run_dir, strict=True)
        assert not report.ok  # Error in strict
        assert report.artifacts_missing == 1


class TestVerifyArtifactCorruption:
    """Hash mismatch should fail."""

    def test_hash_mismatch(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        events[2]["result_artifact"] = "result.txt"
        events[2]["sha256"] = "000000000000"  # Wrong hash

        _write_run(run_dir, events, artifacts={"result.txt": b"real data"})
        report = verify_run(run_dir)
        assert not report.ok
        assert report.artifacts_corrupted == 1
        assert any("hash mismatch" in str(i).lower() for i in report.errors)

    def test_hard_linked_artifact_is_not_verified_as_workspace_content(self, tmp_path):
        run_dir = tmp_path / "test_run"
        artifact_data = b"outside content"
        events = _minimal_events()
        events[2]["result_artifact"] = "linked.txt"
        events[2]["sha256"] = _hash12(artifact_data)
        _write_run(run_dir, events, artifacts={"linked.txt": artifact_data})
        outside = tmp_path / "outside.txt"
        outside.write_bytes(artifact_data)
        artifact = run_dir / "artifacts" / "linked.txt"
        artifact.unlink()
        try:
            os.link(outside, artifact)
        except OSError as exc:
            pytest.skip(f"Cannot create hard link: {exc}")

        report = verify_run(run_dir)

        assert not report.ok
        assert report.artifacts_ok == 0
        assert report.artifacts_corrupted == 1
        assert any("Hard-linked" in issue.message for issue in report.errors)

    def test_oversized_artifact_fails_without_unbounded_hashing(self, tmp_path, monkeypatch):
        run_dir = tmp_path / "test_run"
        data = b"12345"
        events = _minimal_events()
        events[2]["result_artifact"] = "large.bin"
        events[2]["sha256"] = _hash12(data)
        _write_run(run_dir, events, artifacts={"large.bin": data})
        monkeypatch.setattr(verify_module, "MAX_ARTIFACT_BYTES", 4)

        report = verify_run(run_dir)

        assert not report.ok
        assert report.artifacts_checked == 1
        assert report.artifacts_ok == 0
        assert any("verification byte limit" in issue.message for issue in report.errors)

    def test_total_artifact_hash_budget_stops_later_reads(self, tmp_path, monkeypatch):
        run_dir = tmp_path / "test_run"
        first = b"1234"
        second = b"5678"
        events = _minimal_events()
        events[2]["result_artifact"] = "first.bin"
        events[2]["args_artifact"] = "second.bin"
        events[2]["sha256"] = _hash12(first)
        _write_run(
            run_dir,
            events,
            artifacts={"first.bin": first, "second.bin": second},
        )
        monkeypatch.setattr(verify_module, "MAX_ARTIFACT_BYTES", 4)
        monkeypatch.setattr(verify_module, "MAX_TOTAL_ARTIFACT_BYTES", 5)

        report = verify_run(run_dir)

        assert not report.ok
        assert report.artifacts_checked == 2
        assert report.artifacts_ok == 1
        assert any("verification byte limit" in issue.message for issue in report.errors)


class TestVerifyEventIdMonotonicity:
    """event_id must be monotonically increasing."""

    def test_non_monotonic_event_id(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        events[2]["event_id"] = 1  # Duplicate of run_start

        _write_run(run_dir, events)
        report = verify_run(run_dir)
        assert not report.ok
        assert any("monotonic" in str(i).lower() for i in report.errors)

    def test_decreasing_event_id(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        events[1]["event_id"] = 10
        events[2]["event_id"] = 5  # Decreased

        _write_run(run_dir, events)
        report = verify_run(run_dir)
        assert not report.ok


class TestVerifyMalformedJsonl:
    """Invalid JSON lines should be flagged."""

    def test_invalid_json(self, tmp_path):
        run_dir = tmp_path / "test_run"
        run_dir.mkdir(parents=True)
        log_path = run_dir / "run.jsonl"
        log_path.write_text('{"event":"run_start","event_id":1,"run_id":"x","timestamp":"t","schema_version":"1","workspace_root":"/","mode":"n","model":"m"}\nnot json\n')

        report = verify_run(run_dir)
        assert not report.ok
        assert any("invalid json" in str(i).lower() for i in report.errors)


class TestVerifyMissingFields:
    """Missing required fields should be flagged."""

    def test_missing_tool_call_id(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        del events[1]["tool_call_id"]  # Remove required field

        _write_run(run_dir, events)
        report = verify_run(run_dir)
        assert not report.ok
        assert any("tool_call_id" in str(i) for i in report.errors)

    def test_missing_stop_reason(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        del events[3]["stop_reason"]

        _write_run(run_dir, events)
        report = verify_run(run_dir)
        assert not report.ok


class TestVerifyMissingRunEvents:
    """Missing run_start/run_end should be flagged."""

    def test_no_run_start(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        events = [e for e in events if e["event"] != "run_start"]

        _write_run(run_dir, events)
        report = verify_run(run_dir, strict=True)
        assert not report.ok
        assert not report.has_run_start

    def test_no_run_end(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        events = [e for e in events if e["event"] != "run_end"]

        _write_run(run_dir, events)
        report = verify_run(run_dir, strict=True)
        assert not report.ok
        assert not report.has_run_end

    def test_no_run_start_non_strict(self, tmp_path):
        """Non-strict should warn, not error."""
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        events = [e for e in events if e["event"] != "run_start"]

        _write_run(run_dir, events)
        report = verify_run(run_dir, strict=False)
        assert report.ok  # Only warning
        assert len(report.warnings) >= 1


class TestVerifyMissingLog:
    def test_missing_jsonl(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            verify_run(tmp_path / "nonexistent")


class TestVerifyApiVersion:
    """core_api_version compat checking."""

    def test_supported_version_passes(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        events[0]["core_api_version"] = 1
        _write_run(run_dir, events)
        head, _ = chain_of_file(run_dir / "run.jsonl", run_dir.name)
        report = verify_run(run_dir, strict=True, expect_head=head)
        assert report.ok
        assert report.core_api_version == 1

    def test_unsupported_version_warns_non_strict(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        events[0]["core_api_version"] = 99
        _write_run(run_dir, events)
        report = verify_run(run_dir, strict=False)
        assert report.ok  # Warning only
        assert report.core_api_version == 99
        assert any("core_api_version=99" in str(i) for i in report.warnings)

    def test_unsupported_version_fails_strict(self, tmp_path):
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        events[0]["core_api_version"] = 99
        _write_run(run_dir, events)
        report = verify_run(run_dir, strict=True)
        assert not report.ok
        assert any("core_api_version=99" in str(i) for i in report.errors)

    def test_missing_version_ok(self, tmp_path):
        """Old logs without core_api_version should still pass."""
        run_dir = tmp_path / "test_run"
        events = _minimal_events()
        # No core_api_version field
        _write_run(run_dir, events)
        head, _ = chain_of_file(run_dir / "run.jsonl", run_dir.name)
        report = verify_run(run_dir, strict=True, expect_head=head)
        assert report.ok
        assert report.core_api_version is None


class TestVerifyFormatText:
    def test_ok_format(self, tmp_path):
        run_dir = tmp_path / "test_run"
        _write_run(run_dir, _minimal_events())
        report = verify_run(run_dir)
        text = report.format_text()
        assert "OK" in text
        assert "4 events" in text

    def test_failed_format(self, tmp_path):
        run_dir = tmp_path / "test_run"
        run_dir.mkdir(parents=True)
        (run_dir / "run.jsonl").write_text("not json\n")
        report = verify_run(run_dir)
        text = report.format_text()
        assert "FAILED" in text
