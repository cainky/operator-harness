"""Tests for run log writer."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from operator_core.events import RunStartEvent, reset_event_counter
from operator_core.run_log import RunLog


@pytest.fixture
def runs_dir(tmp_path: Path) -> Path:
    """Create a runs directory."""
    return tmp_path / "runs"


def test_run_log_creates_directory(runs_dir: Path):
    reset_event_counter()
    log = RunLog(runs_dir=runs_dir, run_id="test123")

    assert log.run_dir.exists()
    assert (log.run_dir / "run.jsonl").exists()
    assert (log.run_dir / "artifacts").is_dir()


def test_run_log_rejects_preexisting_run_directory_link_without_writing_outside(
    runs_dir: Path, tmp_path: Path
):
    runs_dir.mkdir(parents=True)
    outside = tmp_path / "outside-run"
    outside.mkdir()
    run_link = runs_dir / "linked-run"
    try:
        if os.name == "nt":
            result = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(run_link), str(outside)],
                capture_output=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode:
                pytest.skip("Cannot create Windows junction")
        else:
            run_link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Cannot create directory link: {exc}")

    with pytest.raises(OSError):
        RunLog(runs_dir=runs_dir, run_id="linked-run", config={"private": "value"})

    assert not (outside / "run.jsonl").exists()
    assert not (outside / "config.json").exists()
    assert not (outside / "artifacts").exists()


@pytest.mark.parametrize("run_id", ["../outside", "nested/run", r"C:\outside"])
def test_run_log_rejects_run_ids_that_are_not_plain_names(runs_dir: Path, run_id: str):
    with pytest.raises(ValueError, match="plain directory name"):
        RunLog(runs_dir=runs_dir, run_id=run_id)

    assert not runs_dir.exists()


def test_run_log_writes_events(runs_dir: Path):
    reset_event_counter()
    log = RunLog(runs_dir=runs_dir, run_id="test123")

    event = RunStartEvent(
        run_id="test123",
        schema_version="1.0",
        workspace_root="./workspace",
        mode="normal",
        model="test/model",
    )
    log.write(event)

    # Read back
    with open(log.run_dir / "run.jsonl") as f:
        line = f.readline()
        data = json.loads(line)

    assert data["event"] == "run_start"
    assert data["run_id"] == "test123"


def test_run_log_refuses_symlink_replacement(runs_dir: Path, tmp_path: Path):
    reset_event_counter()
    log = RunLog(runs_dir=runs_dir, run_id="symlink")
    outside = tmp_path / "outside.jsonl"
    outside.write_text("keep me\n", encoding="utf-8")
    log_path = log.run_dir / "run.jsonl"
    log_path.unlink()
    try:
        log_path.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    event = RunStartEvent(
        run_id="symlink",
        schema_version="1.0",
        workspace_root="./workspace",
        mode="normal",
        model="test/model",
    )
    with pytest.raises(OSError):
        log.write(event)
    assert outside.read_text(encoding="utf-8") == "keep me\n"
    assert log._chained == 0


def test_run_log_refuses_hard_linked_file(runs_dir: Path, tmp_path: Path):
    reset_event_counter()
    log = RunLog(runs_dir=runs_dir, run_id="hardlink")
    outside = tmp_path / "outside.jsonl"
    log_path = log.run_dir / "run.jsonl"
    try:
        os.link(log_path, outside)
    except OSError as exc:
        pytest.skip(f"hard links are unavailable: {exc}")

    event = RunStartEvent(
        run_id="hardlink",
        schema_version="1.0",
        workspace_root="./workspace",
        mode="normal",
        model="test/model",
    )
    with pytest.raises(OSError):
        log.write(event)
    assert log._chained == 0


def test_run_log_writes_config(runs_dir: Path):
    reset_event_counter()
    config = {"model": "test", "mode": "normal", "max_steps": 50}
    log = RunLog(runs_dir=runs_dir, run_id="test123", config=config)

    config_path = log.run_dir / "config.json"
    assert config_path.exists()

    with open(config_path) as f:
        saved = json.load(f)

    assert saved["model"] == "test"


def test_run_log_creates_artifact(runs_dir: Path):
    reset_event_counter()
    log = RunLog(runs_dir=runs_dir, run_id="test123")

    content = b"hello world"
    path = log.write_artifact("step1-call001-read_file-stdout.txt", content)

    assert path.exists()
    assert path.read_bytes() == content


@pytest.mark.parametrize("name", ["../outside.txt", "../../outside.txt", r"..\\outside.txt", "C:outside.txt"])
def test_run_log_rejects_artifact_path_names(runs_dir: Path, name: str):
    log = RunLog(runs_dir=runs_dir, run_id="artifact-path")

    with pytest.raises(ValueError, match="plain file name"):
        log.write_artifact(name, b"must not escape")

    with pytest.raises(ValueError, match="plain file name"):
        log.artifact_path(name)
    assert not (runs_dir.parent / "outside.txt").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory symlink swap")
def test_run_log_artifact_write_rejects_swapped_artifacts_directory(runs_dir: Path, tmp_path: Path):
    log = RunLog(runs_dir=runs_dir, run_id="artifact-swap")
    outside = tmp_path / "outside"
    outside.mkdir()
    old_artifacts = log.run_dir / "artifacts_before_swap"
    log.artifacts_dir.rename(old_artifacts)
    log.artifacts_dir.symlink_to(outside, target_is_directory=True)

    with pytest.raises(OSError):
        log.write_artifact("evidence.txt", b"must remain inside")

    assert not (outside / "evidence.txt").exists()
    assert not (old_artifacts / "evidence.txt").exists()


def test_run_log_read_events(runs_dir: Path):
    reset_event_counter()
    log = RunLog(runs_dir=runs_dir, run_id="test123")

    event1 = RunStartEvent(
        run_id="test123",
        schema_version="1.0",
        workspace_root="./workspace",
        mode="normal",
        model="test/model",
    )
    log.write(event1)

    events = log.read_events()
    assert len(events) == 1
    assert events[0]["event"] == "run_start"


def test_run_log_read_events_rejects_a_hard_link_to_an_outside_file(
    runs_dir: Path, tmp_path: Path
):
    log = RunLog(runs_dir=runs_dir, run_id="read-hardlink")
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"event":"outside"}\n', encoding="utf-8")
    log_path = log.run_dir / "run.jsonl"
    log_path.unlink()
    try:
        os.link(outside, log_path)
    except OSError as exc:
        pytest.skip(f"Cannot create hard link: {exc}")

    with pytest.raises(OSError, match="Hard-linked"):
        log.read_events()


def test_run_log_read_events_enforces_total_byte_limit(runs_dir: Path, monkeypatch):
    from operator_core import run_log as run_log_module

    log = RunLog(runs_dir=runs_dir, run_id="read-byte-limit")
    log._log_path.write_bytes(b"{" * 5)
    monkeypatch.setattr(run_log_module._chain, "MAX_RUN_LOG_BYTES", 4)

    with pytest.raises(OSError, match="max 4"):
        log.read_events()


def test_run_log_read_events_bounds_total_json_complexity(runs_dir: Path, monkeypatch):
    from operator_core import run_log as run_log_module

    log = RunLog(runs_dir=runs_dir, run_id="read-json-limit")
    log._log_path.write_text('{"a":[]}\n', encoding="utf-8")
    monkeypatch.setattr(
        run_log_module._chain, "MAX_RUN_LOG_TOTAL_JSON_STRUCTURAL_CHARS", 4
    )

    with pytest.raises(run_log_module._chain.RunLogJsonComplexityError, match="total read limit"):
        log.read_events()
