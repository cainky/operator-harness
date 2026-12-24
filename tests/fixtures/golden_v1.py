"""Golden fixture for Core API v1.

This defines a canonical v1 run that MUST always pass verify --strict.
Any change that breaks this fixture is a breaking change to the Core API.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

GOLDEN_RUN_ID = "golden_v1"

# Artifact content (deterministic)
ARTIFACT_CONTENT = b"Hello from golden run\n"
ARTIFACT_HASH = hashlib.sha256(ARTIFACT_CONTENT).hexdigest()[:12]

GOLDEN_EVENTS: list[dict] = [
    # 1) run_start - all required fields for v1
    {
        "event": "run_start",
        "event_id": 1,
        "run_id": GOLDEN_RUN_ID,
        "timestamp": "2025-06-01T00:00:00Z",
        "schema_version": "1.0",
        "core_api_version": 1,
        "workspace_root": "/tmp/golden",
        "mode": "normal",
        "model": "test-model",
    },
    # 2) tool_call - read_file
    {
        "event": "tool_call",
        "event_id": 2,
        "run_id": GOLDEN_RUN_ID,
        "timestamp": "2025-06-01T00:00:05Z",
        "tool_call_id": "tc_1",
        "tool": "read_file",
        "args_summary": {"path": "main.py"},
        "step_id": 1,
    },
    # 3) tool_result - read_file success
    {
        "event": "tool_result",
        "event_id": 3,
        "run_id": GOLDEN_RUN_ID,
        "timestamp": "2025-06-01T00:00:06Z",
        "tool_call_id": "tc_1",
        "tool": "read_file",
        "success": True,
        "result_summary": "read 42 bytes",
        "duration_ms": 5.0,
        "truncated": False,
        "step_id": 1,
    },
    # 4) tool_call - write_file
    {
        "event": "tool_call",
        "event_id": 4,
        "run_id": GOLDEN_RUN_ID,
        "timestamp": "2025-06-01T00:00:10Z",
        "tool_call_id": "tc_2",
        "tool": "write_file",
        "args_summary": {"path": "output.txt", "content": "hello"},
        "step_id": 2,
    },
    # 5) tool_result - write_file success with artifact
    {
        "event": "tool_result",
        "event_id": 5,
        "run_id": GOLDEN_RUN_ID,
        "timestamp": "2025-06-01T00:00:11Z",
        "tool_call_id": "tc_2",
        "tool": "write_file",
        "success": True,
        "result_summary": "wrote 21 bytes",
        "result_artifact": "result_tc2.txt",
        "sha256": ARTIFACT_HASH,
        "duration_ms": 8.0,
        "truncated": False,
        "step_id": 2,
    },
    # 6) tool_call - run_cmd
    {
        "event": "tool_call",
        "event_id": 6,
        "run_id": GOLDEN_RUN_ID,
        "timestamp": "2025-06-01T00:00:15Z",
        "tool_call_id": "tc_3",
        "tool": "run_cmd",
        "args_summary": {"cmd": ["echo", "done"]},
        "step_id": 3,
    },
    # 7) tool_result - run_cmd success
    {
        "event": "tool_result",
        "event_id": 7,
        "run_id": GOLDEN_RUN_ID,
        "timestamp": "2025-06-01T00:00:16Z",
        "tool_call_id": "tc_3",
        "tool": "run_cmd",
        "success": True,
        "exit_code": 0,
        "result_summary": "done",
        "duration_ms": 150.0,
        "truncated": False,
        "step_id": 3,
    },
    # 8) run_end - all required fields for v1
    {
        "event": "run_end",
        "event_id": 8,
        "run_id": GOLDEN_RUN_ID,
        "timestamp": "2025-06-01T00:01:00Z",
        "stop_reason": "success",
        "total_steps": 3,
        "total_tool_calls": 3,
        "total_tokens": 2500,
        "wall_time_s": 60.0,
    },
]

GOLDEN_CONFIG: dict = {
    "max_steps": 50,
    "max_tool_calls": 100,
    "max_wall_time_s": 600,
}


def write_golden_run(base_dir: Path) -> Path:
    """Write the golden v1 run fixture to disk.

    Args:
        base_dir: Parent directory (run dir will be base_dir/golden_v1/).

    Returns:
        Path to the created run directory.
    """
    run_dir = base_dir / GOLDEN_RUN_ID
    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    # Write JSONL log
    with open(run_dir / "run.jsonl", "w") as f:
        for ev in GOLDEN_EVENTS:
            f.write(json.dumps(ev) + "\n")

    # Anchor it the way a sealed run is (into the test's isolated anchor dir).
    from operator_core import chain
    from tests.scripted import chain_of_file

    head, count = chain_of_file(run_dir / "run.jsonl", GOLDEN_RUN_ID)
    chain.write_anchor(GOLDEN_RUN_ID, head, count, run_dir / "run.jsonl")

    # Write config
    with open(run_dir / "config.json", "w") as f:
        json.dump(GOLDEN_CONFIG, f)

    # Write artifact
    (artifacts_dir / "result_tc2.txt").write_bytes(ARTIFACT_CONTENT)

    return run_dir
