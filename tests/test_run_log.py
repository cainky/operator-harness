"""Tests for run log writer."""

import json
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
