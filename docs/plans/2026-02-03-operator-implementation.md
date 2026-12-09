# Operator Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a local-first AI agent runtime with CLI interface, Ollama support, and strict safety guardrails.

**Architecture:** Five-layer architecture (CLI → Engine → Provider → Tools → Runner) with event-sourced logging, workspace jail, and policy-gated tool execution. Sequential tool execution with explicit stop contract.

**Tech Stack:** Python 3.11+, typer (CLI), httpx (async HTTP), pydantic (validation), jsonschema (tool args), pytest (testing), uv (package management)

---

## Phase 0: Project Skeleton

### Task 0.1: Initialize Python Project

**Files:**
- Create: `pyproject.toml`
- Create: `operator/__init__.py`
- Create: `operator/cli.py`
- Create: `tests/__init__.py`

**Step 1: Create pyproject.toml**

```toml
[project]
name = "operator"
version = "0.1.0"
description = "Local-first AI agent runtime"
readme = "README.md"
license = { text = "MIT" }
requires-python = ">=3.11"
dependencies = [
    "typer>=0.9.0",
    "httpx>=0.27.0",
    "pydantic>=2.0.0",
    "jsonschema>=4.21.0",
    "rich>=13.0.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-asyncio>=0.23.0",
    "ruff>=0.2.0",
]

[project.scripts]
agent = "operator.cli:app"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "UP"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

**Step 2: Create package init**

```python
# operator/__init__.py
"""Operator: Local-first AI agent runtime."""

__version__ = "0.1.0"
```

**Step 3: Create minimal CLI**

```python
# operator/cli.py
"""CLI entry point for operator."""

import typer

app = typer.Typer(
    name="agent",
    help="Local-first AI agent runtime",
    no_args_is_help=True,
)


@app.command()
def run(
    task: str = typer.Argument(..., help="Task to execute"),
) -> None:
    """Execute a task."""
    typer.echo(f"Task: {task}")
    typer.echo("Not implemented yet")


@app.command()
def replay(
    run_id: str = typer.Argument(..., help="Run ID to replay"),
) -> None:
    """Replay a previous run."""
    typer.echo(f"Replay: {run_id}")
    typer.echo("Not implemented yet")


@app.command(name="list")
def list_runs() -> None:
    """List recent runs."""
    typer.echo("Not implemented yet")


if __name__ == "__main__":
    app()
```

**Step 4: Create tests init**

```python
# tests/__init__.py
"""Tests for operator."""
```

**Step 5: Install and verify**

Run: `uv sync && uv run operator-harness --help`
Expected: Help output showing run, replay, list commands

**Step 6: Commit**

```bash
git add pyproject.toml operator/ tests/
git commit -m "init project skeleton with typer cli"
```

---

### Task 0.2: Event Types and Schema

**Files:**
- Create: `operator/events.py`
- Create: `tests/test_events.py`

**Step 1: Write failing test for event serialization**

```python
# tests/test_events.py
"""Tests for event types."""

import json
from operator.events import RunStartEvent, RunEndEvent, ToolCallEvent


def test_run_start_event_serializes():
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
    assert "event_id" in parsed


def test_run_end_event_serializes():
    event = RunEndEvent(
        run_id="abc123",
        stop_reason="success",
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
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_events.py -v`
Expected: FAIL with import error

**Step 3: Implement event types**

```python
# operator/events.py
"""Event types for run logging."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field

_event_counter = 0


def _next_event_id() -> int:
    global _event_counter
    _event_counter += 1
    return _event_counter


def reset_event_counter() -> None:
    """Reset counter (for testing)."""
    global _event_counter
    _event_counter = 0


class StopReason(str, Enum):
    SUCCESS = "success"
    NEEDS_INPUT = "needs_input"
    ABORT = "abort"
    LOOP = "loop"
    BUDGET = "budget"
    PROTOCOL_VIOLATION = "protocol_violation"
    ERROR = "error"
    USER_ABORT = "user_abort"


class BaseEvent(BaseModel):
    """Base class for all events."""

    event: str
    event_id: int = Field(default_factory=_next_event_id)
    run_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    step_id: int | None = None
    span_id: str | None = None
    parent_span_id: str | None = None

    def to_jsonl(self) -> str:
        """Serialize to JSON line."""
        return json.dumps(self.model_dump(exclude_none=True), separators=(",", ":"))


class RunStartEvent(BaseEvent):
    """Emitted when a run begins."""

    event: str = "run_start"
    schema_version: str
    workspace_root: str
    mode: str
    model: str
    tool_schema_hash: str | None = None
    continued_from: str | None = None


class RunEndEvent(BaseEvent):
    """Emitted when a run ends."""

    event: str = "run_end"
    stop_reason: StopReason | str
    total_steps: int
    total_tool_calls: int
    total_tokens: int
    wall_time_s: float
    final_message: str | None = None


class ModelRequestEvent(BaseEvent):
    """Emitted when sending request to LLM."""

    event: str = "model_request"
    model: str
    provider: str
    message_count: int
    context_bytes: int
    tools_provided: list[str]
    messages_artifact: str | None = None


class ModelResponseEvent(BaseEvent):
    """Emitted when LLM responds."""

    event: str = "model_response"
    finish_reason: str
    provider_finish_reason: str
    tool_calls: list[dict[str, Any]]
    content_length: int
    usage_prompt_tokens: int | None = None
    usage_completion_tokens: int | None = None
    latency_ms: int
    raw_response_artifact: str | None = None


class ToolCallEvent(BaseEvent):
    """Emitted when a tool is invoked."""

    event: str = "tool_call"
    tool_call_id: str
    tool: str
    args_summary: dict[str, Any]
    args_artifact: str | None = None


class ToolResultEvent(BaseEvent):
    """Emitted when a tool completes."""

    event: str = "tool_result"
    tool_call_id: str
    tool: str
    success: bool
    error_code: str | None = None
    exit_code: int | None = None
    result_summary: str
    result_artifact: str | None = None
    bytes_read: int | None = None
    bytes_written: int | None = None
    duration_ms: int
    truncated: bool = False


class PolicyDecisionEvent(BaseEvent):
    """Emitted when policy gate is triggered."""

    event: str = "policy_decision"
    tool: str
    decision: str  # allow, prompt, deny, hard_deny
    reason_codes: list[str]
    resolved_executable: str | None = None


class UserPromptEvent(BaseEvent):
    """Emitted when user is prompted."""

    event: str = "user_prompt"
    prompt_kind: str
    tool: str | None = None
    default_action: str


class UserResponseEvent(BaseEvent):
    """Emitted when user responds to prompt."""

    event: str = "user_response"
    response: str  # allow, deny, abort
    prompt_kind: str


class ErrorEvent(BaseEvent):
    """Emitted on errors."""

    event: str = "error"
    error_type: str
    error_message: str
    recoverable: bool = False
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_events.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add operator/events.py tests/test_events.py
git commit -m "add event types with pydantic models"
```

---

### Task 0.3: Run Directory and JSONL Writer

**Files:**
- Create: `operator/run_log.py`
- Create: `tests/test_run_log.py`

**Step 1: Write failing test**

```python
# tests/test_run_log.py
"""Tests for run log writer."""

import json
import tempfile
from pathlib import Path

from operator.run_log import RunLog
from operator.events import RunStartEvent, ToolCallEvent, reset_event_counter


def test_run_log_creates_directory(tmp_path: Path):
    reset_event_counter()
    runs_dir = tmp_path / "runs"
    log = RunLog(runs_dir=runs_dir, run_id="test123")

    assert log.run_dir.exists()
    assert (log.run_dir / "run.jsonl").exists()
    assert (log.run_dir / "artifacts").is_dir()


def test_run_log_writes_events(tmp_path: Path):
    reset_event_counter()
    runs_dir = tmp_path / "runs"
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


def test_run_log_writes_config(tmp_path: Path):
    reset_event_counter()
    runs_dir = tmp_path / "runs"
    config = {"model": "test", "mode": "normal", "max_steps": 50}
    log = RunLog(runs_dir=runs_dir, run_id="test123", config=config)

    config_path = log.run_dir / "config.json"
    assert config_path.exists()

    with open(config_path) as f:
        saved = json.load(f)

    assert saved["model"] == "test"


def test_run_log_creates_artifact(tmp_path: Path):
    reset_event_counter()
    runs_dir = tmp_path / "runs"
    log = RunLog(runs_dir=runs_dir, run_id="test123")

    content = b"hello world"
    path = log.write_artifact("step1-call001-read_file-stdout.txt", content)

    assert path.exists()
    assert path.read_bytes() == content
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_run_log.py -v`
Expected: FAIL with import error

**Step 3: Implement run log**

```python
# operator/run_log.py
"""Run log and artifact management."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from operator.events import BaseEvent


class RunLog:
    """Manages run directory, event log, and artifacts."""

    def __init__(
        self,
        runs_dir: Path,
        run_id: str,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self.run_id = run_id
        self.run_dir = self.runs_dir / run_id
        self.artifacts_dir = self.run_dir / "artifacts"
        self._log_file: Any = None

        # Create directories
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(exist_ok=True)

        # Create empty log file
        self._log_path = self.run_dir / "run.jsonl"
        self._log_path.touch()

        # Write config if provided
        if config is not None:
            self._write_config(config)

    def _write_config(self, config: dict[str, Any]) -> None:
        """Write frozen config to run directory."""
        config_path = self.run_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

    def write(self, event: BaseEvent) -> None:
        """Append event to log file."""
        line = event.to_jsonl()
        with open(self._log_path, "a") as f:
            f.write(line + "\n")
            f.flush()

    def write_artifact(self, name: str, content: bytes) -> Path:
        """Write artifact file and return path."""
        path = self.artifacts_dir / name
        path.write_bytes(content)
        return path

    def artifact_path(self, name: str) -> Path:
        """Get path for artifact (may not exist yet)."""
        return self.artifacts_dir / name

    def read_events(self) -> list[dict[str, Any]]:
        """Read all events from log file."""
        events = []
        with open(self._log_path) as f:
            for line in f:
                if line.strip():
                    events.append(json.loads(line))
        return events
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_run_log.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add operator/run_log.py tests/test_run_log.py
git commit -m "add run log and artifact writer"
```

---

## Phase 1: Path Jail and Filesystem Tools

### Task 1.1: Path Jail Implementation

**Files:**
- Create: `operator/path_jail.py`
- Create: `tests/test_path_jail.py`

**Step 1: Write failing tests**

```python
# tests/test_path_jail.py
"""Tests for path jail."""

import os
import sys
import tempfile
from pathlib import Path

import pytest

from operator.path_jail import validate_path, PathJailError


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Create a workspace directory."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


def test_valid_relative_path(workspace: Path):
    result = validate_path("src/main.py", workspace)
    assert result == workspace / "src" / "main.py"


def test_valid_nested_path(workspace: Path):
    result = validate_path("a/b/c/d.txt", workspace)
    assert result == workspace / "a" / "b" / "c" / "d.txt"


def test_valid_dot_path(workspace: Path):
    # Single dot meaning "current" should work via normalization
    # But we reject explicit "." in parts per design
    with pytest.raises(PathJailError, match="not allowed"):
        validate_path("./file.txt", workspace)


def test_reject_parent_traversal(workspace: Path):
    with pytest.raises(PathJailError, match="Parent traversal"):
        validate_path("../outside.txt", workspace)


def test_reject_nested_parent_traversal(workspace: Path):
    with pytest.raises(PathJailError, match="Parent traversal"):
        validate_path("a/b/../../c.txt", workspace)


def test_reject_colon(workspace: Path):
    with pytest.raises(PathJailError, match="Colon"):
        validate_path("file:stream.txt", workspace)


def test_reject_unc_path(workspace: Path):
    with pytest.raises(PathJailError, match="prefix"):
        validate_path("\\\\server\\share\\file.txt", workspace)


def test_reject_forward_slash_unc(workspace: Path):
    with pytest.raises(PathJailError, match="prefix"):
        validate_path("//server/share/file.txt", workspace)


def test_reject_extended_path(workspace: Path):
    with pytest.raises(PathJailError, match="prefix"):
        validate_path("\\\\?\\C:\\file.txt", workspace)


def test_reject_device_path(workspace: Path):
    with pytest.raises(PathJailError, match="prefix"):
        validate_path("\\\\.\\device", workspace)


def test_reject_root_relative(workspace: Path):
    with pytest.raises(PathJailError, match="prefix"):
        validate_path("\\Windows\\System32", workspace)


def test_reject_drive_qualified(workspace: Path):
    with pytest.raises(PathJailError, match="Colon"):
        validate_path("C:\\Windows", workspace)


def test_reject_drive_relative(workspace: Path):
    with pytest.raises(PathJailError, match="Colon"):
        validate_path("C:file.txt", workspace)


def test_reject_empty_path(workspace: Path):
    with pytest.raises(PathJailError, match="Empty"):
        validate_path("", workspace)


def test_reject_nul_byte(workspace: Path):
    with pytest.raises(PathJailError, match="NUL"):
        validate_path("file\x00.txt", workspace)


def test_reject_too_deep(workspace: Path):
    deep_path = "/".join(["a"] * 60)
    with pytest.raises(PathJailError, match="too deep"):
        validate_path(deep_path, workspace)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-specific")
def test_reject_reparse_point_symlink(workspace: Path):
    """Test that symlinks pointing outside are rejected."""
    # Create a symlink pointing outside workspace
    outside = workspace.parent / "outside"
    outside.mkdir()
    link = workspace / "link"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Cannot create symlinks (need admin or dev mode)")

    with pytest.raises(PathJailError, match="[Rr]eparse"):
        validate_path("link/file.txt", workspace)
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_path_jail.py -v`
Expected: FAIL with import error

**Step 3: Implement path jail**

```python
# operator/path_jail.py
"""Workspace path jail for safe file operations."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path, PurePath


class PathJailError(Exception):
    """Raised when path validation fails."""
    pass


# Dangerous path prefixes (Windows-focused)
DANGEROUS_PREFIX = re.compile(
    r"^("
    r"\\\\\?\\|"     # \\?\
    r"\\\\\.\\|"     # \\.\
    r"\\\\|"         # UNC \\
    r"//|"           # Forward-slash UNC
    r"\\|"           # Root-relative \
    r"[A-Za-z]:"     # Drive letter
    r")",
    re.IGNORECASE,
)

MAX_PATH_DEPTH = 50


def is_reparse_point(path: Path) -> bool:
    """Check if path is a symlink, junction, or other reparse point."""
    if sys.platform != "win32":
        return path.is_symlink()

    try:
        attrs = os.lstat(path).st_file_attributes  # type: ignore[attr-defined]
        FILE_ATTRIBUTE_REPARSE_POINT = 0x400
        return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)
    except (OSError, AttributeError):
        return path.is_symlink()


def validate_path(requested: str, workspace_root: Path) -> Path:
    """
    Validate that requested path is safely within workspace.

    Returns the validated absolute path.
    Raises PathJailError if path escapes workspace or uses dangerous patterns.
    """
    # Step 0: Reject dangerous inputs
    if not requested:
        raise PathJailError("Empty path not allowed")

    if "\x00" in requested:
        raise PathJailError("NUL byte not allowed in path")

    if ":" in requested:
        raise PathJailError("Colon not allowed (blocks ADS and drive paths)")

    if DANGEROUS_PREFIX.match(requested):
        raise PathJailError("Dangerous path prefix not allowed")

    # Step 1: Parse as pure relative path
    rel = PurePath(requested)

    if rel.is_absolute():
        raise PathJailError("Absolute paths not allowed")

    # Reject .. and . components
    for part in rel.parts:
        if part == "..":
            raise PathJailError("Parent traversal (..) not allowed")
        if part == ".":
            raise PathJailError("Dot component (.) not allowed")

    # Cap depth
    if len(rel.parts) > MAX_PATH_DEPTH:
        raise PathJailError(f"Path too deep (max {MAX_PATH_DEPTH} components)")

    # Step 2: Resolve workspace root
    workspace_resolved = workspace_root.resolve()

    if is_reparse_point(workspace_resolved):
        raise PathJailError("Workspace root is a reparse point")

    # Step 3: Incremental traversal - check reparse points
    cur = workspace_resolved
    for component in rel.parts:
        cur = cur / component
        if cur.exists() and is_reparse_point(cur):
            raise PathJailError(f"Reparse point in path: {cur}")

    # Step 4: Resolve final path and check containment
    candidate = workspace_resolved / rel
    final = candidate.resolve()

    # Case-insensitive containment check (important on Windows)
    final_norm = os.path.normcase(os.path.normpath(str(final)))
    workspace_norm = os.path.normcase(os.path.normpath(str(workspace_resolved)))

    try:
        common = os.path.commonpath([final_norm, workspace_norm])
    except ValueError:
        # Different drives on Windows
        raise PathJailError("Path escapes workspace (different drive)")

    if common != workspace_norm:
        raise PathJailError(f"Path escapes workspace: {final}")

    return final
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_path_jail.py -v`
Expected: Most tests PASS (symlink test may skip on non-Windows or without admin)

**Step 5: Commit**

```bash
git add operator/path_jail.py tests/test_path_jail.py
git commit -m "add windows path jail with reparse point detection"
```

---

### Task 1.2: Filesystem Tools - read_file

**Files:**
- Create: `operator/tools/__init__.py`
- Create: `operator/tools/base.py`
- Create: `operator/tools/filesystem.py`
- Create: `tests/test_tools_filesystem.py`

**Step 1: Write failing tests**

```python
# tests/test_tools_filesystem.py
"""Tests for filesystem tools."""

import hashlib
from pathlib import Path

import pytest

from operator.tools.filesystem import (
    read_file,
    write_file,
    list_dir,
    delete_file,
    ReadResult,
    WriteResult,
    ListDirResult,
)
from operator.path_jail import PathJailError


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


class TestReadFile:
    def test_read_simple_file(self, workspace: Path):
        # Setup
        test_file = workspace / "test.txt"
        test_file.write_text("line 1\nline 2\nline 3\n")

        result = read_file("test.txt", workspace)

        assert result.success
        assert result.is_binary is False
        assert result.lines_in_excerpt == 3
        assert "line 1" in result.content
        assert "line 2" in result.content

    def test_read_with_line_range(self, workspace: Path):
        # Setup: 10 lines
        test_file = workspace / "test.txt"
        lines = [f"line {i}\n" for i in range(1, 11)]
        test_file.write_text("".join(lines))

        result = read_file("test.txt", workspace, start_line=3, max_lines=2)

        assert result.success
        assert result.start_line == 3
        assert result.end_line == 4
        assert "line 3" in result.content
        assert "line 4" in result.content
        assert "line 5" not in result.content

    def test_read_detects_binary(self, workspace: Path):
        # Setup: file with NUL bytes
        test_file = workspace / "binary.bin"
        test_file.write_bytes(b"hello\x00world")

        result = read_file("binary.bin", workspace)

        assert result.success
        assert result.is_binary is True
        assert result.content is None

    def test_read_computes_hash(self, workspace: Path):
        content = "test content"
        test_file = workspace / "test.txt"
        test_file.write_text(content)

        expected_hash = hashlib.sha256(content.encode()).hexdigest()[:12]
        result = read_file("test.txt", workspace)

        assert result.content_hash == expected_hash

    def test_read_detects_line_endings(self, workspace: Path):
        # CRLF file
        test_file = workspace / "crlf.txt"
        test_file.write_bytes(b"line1\r\nline2\r\n")

        result = read_file("crlf.txt", workspace)
        assert result.line_endings == "CRLF"

        # LF file
        test_file2 = workspace / "lf.txt"
        test_file2.write_bytes(b"line1\nline2\n")

        result2 = read_file("lf.txt", workspace)
        assert result2.line_endings == "LF"

    def test_read_rejects_path_escape(self, workspace: Path):
        with pytest.raises(PathJailError):
            read_file("../outside.txt", workspace)

    def test_read_nonexistent_file(self, workspace: Path):
        result = read_file("nonexistent.txt", workspace)

        assert result.success is False
        assert result.error_code == "NOT_FOUND"


class TestWriteFile:
    def test_write_new_file(self, workspace: Path):
        result = write_file("new.txt", "hello world", workspace)

        assert result.success
        assert (workspace / "new.txt").exists()
        assert (workspace / "new.txt").read_text() == "hello world"

    def test_write_creates_parent_dirs(self, workspace: Path):
        result = write_file("a/b/c/deep.txt", "content", workspace)

        assert result.success
        assert (workspace / "a/b/c/deep.txt").read_text() == "content"

    def test_write_overwrites_existing(self, workspace: Path):
        test_file = workspace / "existing.txt"
        test_file.write_text("old content")

        result = write_file("existing.txt", "new content", workspace)

        assert result.success
        assert test_file.read_text() == "new content"

    def test_write_returns_hash(self, workspace: Path):
        content = "test content"
        expected_hash = hashlib.sha256(content.encode()).hexdigest()[:12]

        result = write_file("test.txt", content, workspace)

        assert result.new_hash == expected_hash


class TestListDir:
    def test_list_empty_dir(self, workspace: Path):
        result = list_dir(".", workspace)

        assert result.success
        assert result.entries == []

    def test_list_with_files(self, workspace: Path):
        (workspace / "a.txt").write_text("a")
        (workspace / "b.txt").write_text("bb")
        (workspace / "subdir").mkdir()

        result = list_dir(".", workspace)

        assert result.success
        assert len(result.entries) == 3

        names = [e.name for e in result.entries]
        assert "a.txt" in names
        assert "b.txt" in names
        assert "subdir" in names

    def test_list_max_entries(self, workspace: Path):
        # Create many files
        for i in range(100):
            (workspace / f"file{i:03d}.txt").write_text("x")

        result = list_dir(".", workspace, max_entries=10)

        assert len(result.entries) == 10
        assert result.truncated is True
        assert result.total_count == 100


class TestDeleteFile:
    def test_delete_existing_file(self, workspace: Path):
        test_file = workspace / "to_delete.txt"
        test_file.write_text("content")

        from operator.tools.filesystem import delete_file
        result = delete_file("to_delete.txt", workspace)

        assert result.success
        assert not test_file.exists()

    def test_delete_nonexistent_file(self, workspace: Path):
        from operator.tools.filesystem import delete_file
        result = delete_file("nonexistent.txt", workspace)

        assert result.success is False
        assert result.error_code == "NOT_FOUND"
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_tools_filesystem.py -v`
Expected: FAIL with import error

**Step 3: Create tools package and base**

```python
# operator/tools/__init__.py
"""Tools package."""

from operator.tools.base import ToolResult

__all__ = ["ToolResult"]
```

```python
# operator/tools/base.py
"""Base types for tools."""

from __future__ import annotations

from pydantic import BaseModel


class ToolResult(BaseModel):
    """Base result for all tools."""

    success: bool
    error_code: str | None = None
    error_message: str | None = None
```

**Step 4: Implement filesystem tools**

```python
# operator/tools/filesystem.py
"""Filesystem tools: read, write, list, delete."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from operator.path_jail import validate_path, PathJailError
from operator.tools.base import ToolResult


class DirEntry(BaseModel):
    """Directory entry."""

    name: str
    is_dir: bool
    size: int | None = None


class ReadResult(ToolResult):
    """Result of read_file."""

    is_binary: bool | None = None
    content: str | None = None
    content_hash: str | None = None
    total_bytes: int | None = None
    lines_in_excerpt: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    line_endings: str | None = None  # "CRLF", "LF", "mixed", "none"
    truncated: bool = False


class WriteResult(ToolResult):
    """Result of write_file."""

    bytes_written: int | None = None
    new_hash: str | None = None


class ListDirResult(ToolResult):
    """Result of list_dir."""

    entries: list[DirEntry] = []
    total_count: int = 0
    truncated: bool = False


class DeleteResult(ToolResult):
    """Result of delete_file."""
    pass


def _compute_hash(data: bytes) -> str:
    """Compute SHA-256 hash, truncated to 12 hex chars."""
    return hashlib.sha256(data).hexdigest()[:12]


def _detect_line_endings(data: bytes) -> str:
    """Detect line ending style."""
    has_crlf = b"\r\n" in data
    # Check for LF that's not part of CRLF
    data_without_crlf = data.replace(b"\r\n", b"")
    has_lf = b"\n" in data_without_crlf

    if has_crlf and has_lf:
        return "mixed"
    elif has_crlf:
        return "CRLF"
    elif has_lf:
        return "LF"
    else:
        return "none"


def read_file(
    path: str,
    workspace_root: Path,
    start_line: int = 1,
    max_lines: int = 200,
    max_bytes: int = 256 * 1024,
) -> ReadResult:
    """Read file contents with line range support."""
    try:
        validated_path = validate_path(path, workspace_root)
    except PathJailError as e:
        raise  # Re-raise jail errors

    if not validated_path.exists():
        return ReadResult(
            success=False,
            error_code="NOT_FOUND",
            error_message=f"File not found: {path}",
        )

    if not validated_path.is_file():
        return ReadResult(
            success=False,
            error_code="NOT_FILE",
            error_message=f"Not a file: {path}",
        )

    # Read file (stream hash for full file)
    try:
        raw = validated_path.read_bytes()
    except OSError as e:
        return ReadResult(
            success=False,
            error_code="READ_ERROR",
            error_message=str(e),
        )

    total_bytes = len(raw)
    content_hash = _compute_hash(raw)

    # Binary detection: NUL bytes in first 8KB
    sample = raw[:8192]
    if b"\x00" in sample:
        return ReadResult(
            success=True,
            is_binary=True,
            content=None,
            content_hash=content_hash,
            total_bytes=total_bytes,
        )

    # Detect line endings
    line_endings = _detect_line_endings(raw)

    # Decode
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ReadResult(
            success=True,
            is_binary=True,
            content=None,
            content_hash=content_hash,
            total_bytes=total_bytes,
            error_message="File is not valid UTF-8",
        )

    # Split into lines
    lines = text.splitlines(keepends=True)
    total_lines = len(lines)

    # Clamp range
    start_line = max(1, start_line)
    start_idx = start_line - 1
    end_idx = min(start_idx + max_lines, total_lines)

    excerpt_lines = lines[start_idx:end_idx]
    excerpt = "".join(excerpt_lines)

    # Truncate by bytes if needed
    truncated = False
    if len(excerpt.encode("utf-8")) > max_bytes:
        excerpt = excerpt[:max_bytes].rsplit("\n", 1)[0] + "\n"
        truncated = True

    if end_idx < total_lines:
        truncated = True

    return ReadResult(
        success=True,
        is_binary=False,
        content=excerpt,
        content_hash=content_hash,
        total_bytes=total_bytes,
        lines_in_excerpt=len(excerpt_lines),
        start_line=start_line,
        end_line=start_idx + len(excerpt_lines),
        line_endings=line_endings,
        truncated=truncated,
    )


def write_file(
    path: str,
    content: str,
    workspace_root: Path,
    max_bytes: int = 500 * 1024,
) -> WriteResult:
    """Write file atomically."""
    try:
        validated_path = validate_path(path, workspace_root)
    except PathJailError:
        raise

    data = content.encode("utf-8")

    if len(data) > max_bytes:
        return WriteResult(
            success=False,
            error_code="TOO_LARGE",
            error_message=f"Content exceeds {max_bytes} bytes",
        )

    # Create parent directories
    validated_path.parent.mkdir(parents=True, exist_ok=True)

    # Atomic write: temp file + replace
    temp_path = validated_path.with_suffix(validated_path.suffix + f".tmp.{uuid4().hex[:8]}")
    try:
        temp_path.write_bytes(data)
        temp_path.replace(validated_path)
    except OSError as e:
        if temp_path.exists():
            temp_path.unlink()
        return WriteResult(
            success=False,
            error_code="WRITE_ERROR",
            error_message=str(e),
        )

    return WriteResult(
        success=True,
        bytes_written=len(data),
        new_hash=_compute_hash(data),
    )


def list_dir(
    path: str,
    workspace_root: Path,
    max_entries: int = 50,
) -> ListDirResult:
    """List directory contents."""
    # Allow "." to mean workspace root
    if path == ".":
        validated_path = workspace_root
    else:
        try:
            validated_path = validate_path(path, workspace_root)
        except PathJailError:
            raise

    if not validated_path.exists():
        return ListDirResult(
            success=False,
            error_code="NOT_FOUND",
            error_message=f"Directory not found: {path}",
        )

    if not validated_path.is_dir():
        return ListDirResult(
            success=False,
            error_code="NOT_DIR",
            error_message=f"Not a directory: {path}",
        )

    try:
        all_entries = list(validated_path.iterdir())
    except OSError as e:
        return ListDirResult(
            success=False,
            error_code="READ_ERROR",
            error_message=str(e),
        )

    total_count = len(all_entries)
    truncated = total_count > max_entries

    entries = []
    for entry_path in sorted(all_entries)[:max_entries]:
        try:
            is_dir = entry_path.is_dir()
            size = entry_path.stat().st_size if not is_dir else None
        except OSError:
            is_dir = False
            size = None

        entries.append(DirEntry(
            name=entry_path.name,
            is_dir=is_dir,
            size=size,
        ))

    return ListDirResult(
        success=True,
        entries=entries,
        total_count=total_count,
        truncated=truncated,
    )


def delete_file(
    path: str,
    workspace_root: Path,
) -> DeleteResult:
    """Delete a single file."""
    try:
        validated_path = validate_path(path, workspace_root)
    except PathJailError:
        raise

    if not validated_path.exists():
        return DeleteResult(
            success=False,
            error_code="NOT_FOUND",
            error_message=f"File not found: {path}",
        )

    if not validated_path.is_file():
        return DeleteResult(
            success=False,
            error_code="NOT_FILE",
            error_message=f"Not a file (use rmdir for directories): {path}",
        )

    try:
        validated_path.unlink()
    except OSError as e:
        return DeleteResult(
            success=False,
            error_code="DELETE_ERROR",
            error_message=str(e),
        )

    return DeleteResult(success=True)
```

**Step 5: Run test to verify it passes**

Run: `uv run pytest tests/test_tools_filesystem.py -v`
Expected: PASS

**Step 6: Commit**

```bash
git add operator/tools/ tests/test_tools_filesystem.py
git commit -m "add filesystem tools with path jail"
```

---

### Task 1.3: apply_patch Tool

**Files:**
- Modify: `operator/tools/filesystem.py`
- Modify: `tests/test_tools_filesystem.py`

**Step 1: Write failing tests**

```python
# Add to tests/test_tools_filesystem.py

class TestApplyPatch:
    def test_apply_simple_patch(self, workspace: Path):
        # Setup
        test_file = workspace / "test.py"
        test_file.write_text("def hello():\n    return 'hello'\n")

        diff = """--- a/test.py
+++ b/test.py
@@ -1,2 +1,2 @@
 def hello():
-    return 'hello'
+    return 'hello world'
"""
        from operator.tools.filesystem import apply_patch
        result = apply_patch("test.py", diff, workspace)

        assert result.success
        assert "hello world" in test_file.read_text()

    def test_apply_patch_with_hash_check(self, workspace: Path):
        content = "original content\n"
        test_file = workspace / "test.txt"
        test_file.write_text(content)

        # Get the hash
        expected_hash = hashlib.sha256(content.encode()).hexdigest()[:12]

        diff = """--- a/test.txt
+++ b/test.txt
@@ -1 +1 @@
-original content
+modified content
"""
        from operator.tools.filesystem import apply_patch
        result = apply_patch("test.txt", diff, workspace, expected_hash=expected_hash)

        assert result.success

    def test_apply_patch_hash_mismatch(self, workspace: Path):
        test_file = workspace / "test.txt"
        test_file.write_text("content\n")

        diff = """--- a/test.txt
+++ b/test.txt
@@ -1 +1 @@
-content
+new
"""
        from operator.tools.filesystem import apply_patch
        result = apply_patch("test.txt", diff, workspace, expected_hash="wronghash123")

        assert result.success is False
        assert result.error_code == "HASH_MISMATCH"

    def test_apply_patch_preserves_crlf(self, workspace: Path):
        test_file = workspace / "test.txt"
        test_file.write_bytes(b"line1\r\nline2\r\n")

        diff = """--- a/test.txt
+++ b/test.txt
@@ -1,2 +1,2 @@
 line1
-line2
+line2 modified
"""
        from operator.tools.filesystem import apply_patch
        result = apply_patch("test.txt", diff, workspace)

        assert result.success
        # Check CRLF preserved
        content = test_file.read_bytes()
        assert b"\r\n" in content
```

**Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_tools_filesystem.py::TestApplyPatch -v`
Expected: FAIL with import error for apply_patch

**Step 3: Implement apply_patch**

```python
# Add to operator/tools/filesystem.py

import re
from typing import Tuple


class PatchResult(ToolResult):
    """Result of apply_patch."""

    old_hash: str | None = None
    new_hash: str | None = None
    lines_added: int = 0
    lines_removed: int = 0


def _parse_hunk_header(line: str) -> Tuple[int, int, int, int] | None:
    """Parse @@ -start,count +start,count @@ header."""
    match = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
    if not match:
        return None

    old_start = int(match.group(1))
    old_count = int(match.group(2)) if match.group(2) else 1
    new_start = int(match.group(3))
    new_count = int(match.group(4)) if match.group(4) else 1

    return old_start, old_count, new_start, new_count


def _apply_unified_diff(original: str, diff: str) -> str:
    """Apply unified diff to content. Raises ValueError on failure."""
    # Normalize to LF for patching
    original_lines = original.split("\n")
    if original_lines and original_lines[-1] == "":
        original_lines = original_lines[:-1]  # Remove trailing empty from final newline

    diff_lines = diff.split("\n")
    result_lines = []
    orig_idx = 0

    i = 0
    while i < len(diff_lines):
        line = diff_lines[i]

        # Skip header lines
        if line.startswith("---") or line.startswith("+++"):
            i += 1
            continue

        # Parse hunk header
        hunk = _parse_hunk_header(line)
        if hunk:
            old_start, old_count, new_start, new_count = hunk

            # Copy lines before this hunk
            while orig_idx < old_start - 1:
                if orig_idx < len(original_lines):
                    result_lines.append(original_lines[orig_idx])
                orig_idx += 1

            # Process hunk
            i += 1
            while i < len(diff_lines):
                hunk_line = diff_lines[i]
                if not hunk_line:
                    i += 1
                    continue
                if hunk_line.startswith("@@") or hunk_line.startswith("---") or hunk_line.startswith("+++"):
                    break

                if hunk_line.startswith(" "):
                    # Context line
                    result_lines.append(hunk_line[1:])
                    orig_idx += 1
                elif hunk_line.startswith("-"):
                    # Remove line
                    orig_idx += 1
                elif hunk_line.startswith("+"):
                    # Add line
                    result_lines.append(hunk_line[1:])
                elif hunk_line.startswith("\\"):
                    # "\ No newline at end of file" - skip
                    pass
                else:
                    # Treat as context
                    result_lines.append(hunk_line)
                    orig_idx += 1

                i += 1
            continue

        i += 1

    # Copy remaining lines
    while orig_idx < len(original_lines):
        result_lines.append(original_lines[orig_idx])
        orig_idx += 1

    return "\n".join(result_lines) + ("\n" if result_lines else "")


def apply_patch(
    path: str,
    diff: str,
    workspace_root: Path,
    expected_hash: str | None = None,
    max_bytes: int = 500 * 1024,
) -> PatchResult:
    """Apply unified diff to a file atomically."""
    try:
        validated_path = validate_path(path, workspace_root)
    except PathJailError:
        raise

    # Read current content
    if validated_path.exists():
        try:
            raw = validated_path.read_bytes()
        except OSError as e:
            return PatchResult(
                success=False,
                error_code="READ_ERROR",
                error_message=str(e),
            )

        current_hash = _compute_hash(raw)

        # Hash check
        if expected_hash and current_hash != expected_hash:
            return PatchResult(
                success=False,
                error_code="HASH_MISMATCH",
                error_message=f"File changed: expected {expected_hash}, got {current_hash}",
            )

        # Detect original line endings
        original_line_endings = _detect_line_endings(raw)

        # Decode
        try:
            current_text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return PatchResult(
                success=False,
                error_code="UNSUPPORTED_ENCODING",
                error_message="File is not valid UTF-8",
            )
    else:
        current_text = ""
        current_hash = None
        original_line_endings = "LF"

    # Normalize line endings for patching
    current_normalized = current_text.replace("\r\n", "\n")
    diff_normalized = diff.replace("\r\n", "\n")

    # Apply patch
    try:
        patched = _apply_unified_diff(current_normalized, diff_normalized)
    except Exception as e:
        return PatchResult(
            success=False,
            error_code="PATCH_FAILED",
            error_message=str(e),
        )

    # Restore original line endings
    if original_line_endings == "CRLF":
        patched = patched.replace("\n", "\r\n")

    # Encode and check size
    new_bytes = patched.encode("utf-8")
    if len(new_bytes) > max_bytes:
        return PatchResult(
            success=False,
            error_code="TOO_LARGE",
            error_message=f"Patched content exceeds {max_bytes} bytes",
        )

    # Count changes
    lines_added = diff_normalized.count("\n+") - 1  # -1 for +++ header
    lines_removed = diff_normalized.count("\n-") - 1  # -1 for --- header

    # Atomic write
    validated_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = validated_path.with_suffix(validated_path.suffix + f".tmp.{uuid4().hex[:8]}")
    try:
        temp_path.write_bytes(new_bytes)
        temp_path.replace(validated_path)
    except OSError as e:
        if temp_path.exists():
            temp_path.unlink()
        return PatchResult(
            success=False,
            error_code="WRITE_ERROR",
            error_message=str(e),
        )

    return PatchResult(
        success=True,
        old_hash=current_hash,
        new_hash=_compute_hash(new_bytes),
        lines_added=max(0, lines_added),
        lines_removed=max(0, lines_removed),
    )
```

**Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_tools_filesystem.py::TestApplyPatch -v`
Expected: PASS

**Step 5: Commit**

```bash
git add operator/tools/filesystem.py tests/test_tools_filesystem.py
git commit -m "add apply_patch tool with line ending preservation"
```

---

## Remaining Tasks (Summary)

The full implementation plan continues with these phases:

### Phase 2: Policy Engine (Tasks 2.1-2.3)
- Command classification (allowlist/denylist/dangerous)
- Policy matcher with mode matrix
- Prompt UI for approvals

### Phase 3: run_cmd Tool (Tasks 3.1-3.3)
- Streaming output capture (ring buffer)
- Process tree kill on Windows
- Environment scrubbing

### Phase 4: LLM Provider (Tasks 4.1-4.2)
- OpenAI-compatible client
- Ollama configuration
- Tool call normalization

### Phase 5: Engine Loop (Tasks 5.1-5.4)
- State machine implementation
- Stop contract enforcement
- Budget tracking
- Context management

### Phase 6: CLI Polish (Tasks 6.1-6.3)
- Full CLI implementation
- JSON output mode
- Replay command

### Phase 7: Integration (Tasks 7.1-7.2)
- End-to-end tests
- Documentation

---

Plan complete and saved to `docs/plans/2026-02-03-operator-implementation.md`.

**Two execution options:**

1. **Subagent-Driven (this session)** - I dispatch fresh subagent per task, review between tasks, fast iteration

2. **Parallel Session (separate)** - Open new session with executing-plans, batch execution with checkpoints

**Which approach?**
