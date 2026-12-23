"""Tests for event types."""

import json

from operator_core.events import (
    RunEndEvent,
    RunStartEvent,
    StopReason,
    ToolCallEvent,
    reset_event_counter,
)


def test_run_start_event_serializes():
    reset_event_counter()
    event = RunStartEvent(
        run_id="abc123",
        schema_version="1.0",
        workspace_root="./workspace",
        mode="normal",
        model="ollama/qwen2.5-coder:14b",
    )
    data = event.to_jsonl()
    parsed = json.loads(data)

    assert parsed["event"] == "run_start"
    assert parsed["run_id"] == "abc123"
    assert parsed["schema_version"] == "1.0"
    assert "timestamp" in parsed
    assert parsed["event_id"] == 1


def test_run_end_event_serializes():
    reset_event_counter()
    event = RunEndEvent(
        run_id="abc123",
        stop_reason=StopReason.SUCCESS,
        total_steps=5,
        total_tool_calls=10,
        total_tokens=1500,
        wall_time_s=45.2,
    )
    data = event.to_jsonl()
    parsed = json.loads(data)

    assert parsed["event"] == "run_end"
    assert parsed["stop_reason"] == "success"


def test_tool_call_event_serializes():
    reset_event_counter()
    event = ToolCallEvent(
        run_id="abc123",
        step_id=1,
        tool_call_id="call_001",
        tool="read_file",
        args_summary={"path": "src/main.py"},
    )
    data = event.to_jsonl()
    parsed = json.loads(data)

    assert parsed["event"] == "tool_call"
    assert parsed["tool"] == "read_file"
    assert parsed["step_id"] == 1
    assert parsed["event_id"] == 1


def test_stop_reason_enum_serializes_to_string():
    """Verify StopReason enum serializes to its string value."""
    reset_event_counter()
    for reason in StopReason:
        event = RunEndEvent(
            run_id="test",
            stop_reason=reason,
            total_steps=1,
            total_tool_calls=1,
            total_tokens=100,
            wall_time_s=1.0,
        )
        data = event.to_jsonl()
        parsed = json.loads(data)
        assert parsed["stop_reason"] == reason.value
