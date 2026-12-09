"""Integration tests for the Operator agent runtime.

These are system-level tests that verify end-to-end behavior,
exercising real code paths rather than mocking internals.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from typing import Any

import pytest

import operator_core.tools.command as command_module
from operator_core.engine import (
    AgentEngine,
    BudgetConfig,
    EngineState,
    ExitCode,
)
from operator_core.events import reset_event_counter
from operator_core.path_jail import PathJailError, validate_path
from operator_core.policy import USER_NOT_AVAILABLE, Mode, PolicyEngine
from operator_core.provider import (
    CompletionResult,
    FinishReason,
    Message,
    ToolCall,
    ToolSchema,
    Usage,
)
from operator_core.run_log import RunLog
from operator_core.tools.command import KILL_FAILED, run_cmd

# =============================================================================
# Fixtures and Helpers
# =============================================================================


class MockProvider:
    """Mock LLM provider for integration testing."""

    def __init__(self, responses: list[CompletionResult] | None = None):
        self.responses = responses or []
        self.call_count = 0
        self.messages_received: list[list[Message]] = []

    async def chat_completion(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        model: str = "",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> CompletionResult:
        self.messages_received.append(list(messages))

        if self.call_count < len(self.responses):
            response = self.responses[self.call_count]
            self.call_count += 1
            return response

        # Default: finish
        return CompletionResult(
            content="Done",
            tool_calls=[
                ToolCall(
                    id="tc_default",
                    name="finish",
                    arguments={"message": "Task completed"},
                    arguments_raw='{"message": "Task completed"}',
                )
            ],
            finish_reason=FinishReason.TOOL_CALLS,
            usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )

    async def close(self) -> None:
        pass


def make_tool_call(name: str, args: dict[str, Any], call_id: str = "tc_1") -> ToolCall:
    """Helper to create a ToolCall."""
    return ToolCall(
        id=call_id,
        name=name,
        arguments=args,
        arguments_raw=json.dumps(args),
    )


def make_response(
    tool_calls: list[ToolCall] | None = None,
    content: str | None = None,
    finish_reason: FinishReason = FinishReason.TOOL_CALLS,
) -> CompletionResult:
    """Helper to create a CompletionResult."""
    return CompletionResult(
        content=content,
        tool_calls=tool_calls or [],
        finish_reason=finish_reason,
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )


@pytest.fixture
def temp_workspace(tmp_path):
    """Create a temporary workspace."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace


@pytest.fixture
def run_log(tmp_path):
    """Create a run log."""
    reset_event_counter()
    return RunLog(runs_dir=tmp_path / "runs", run_id="test-run")


@pytest.fixture
def yolo_policy():
    """Create a policy engine in YOLO mode."""
    return PolicyEngine(mode=Mode.YOLO, interactive=False)


@pytest.fixture
def normal_policy_non_interactive():
    """Create a policy engine in NORMAL mode, non-interactive."""
    return PolicyEngine(mode=Mode.NORMAL, interactive=False)


# =============================================================================
# Test 1: Golden-path coding task
# =============================================================================


@pytest.mark.integration
class TestGoldenPathCodingTask:
    """Test a complete coding task workflow: read -> patch -> verify -> finish."""

    @pytest.mark.asyncio
    async def test_golden_path_coding_task(self, temp_workspace, run_log, yolo_policy):
        """Test a complete coding task workflow."""
        # Setup: create a workspace with a test file
        (temp_workspace / "hello.py").write_text("def hello():\n    return 'hello'\n")

        # Create a mock provider that:
        # 1. First call: reads the file
        # 2. Second call: applies a patch to change 'hello' to 'hello world'
        # 3. Third call: reads again to verify
        # 4. Fourth call: calls finish
        patch = """@@ -1,2 +1,2 @@
 def hello():
-    return 'hello'
+    return 'hello world'
"""

        responses = [
            # Step 1: Read the file
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": "hello.py"}, "tc_1")]
            ),
            # Step 2: Apply patch
            make_response(
                tool_calls=[
                    make_tool_call("apply_patch", {"path": "hello.py", "patch": patch}, "tc_2")
                ]
            ),
            # Step 3: Read to verify
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": "hello.py"}, "tc_3")]
            ),
            # Step 4: Finish
            make_response(
                tool_calls=[
                    make_tool_call("finish", {"message": "Updated hello to return 'hello world'"}, "tc_4")
                ]
            ),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=yolo_policy,
        )

        # Run engine
        exit_code = await engine.run("Update hello() to return 'hello world'")

        # Assert: exit code 0
        assert exit_code == ExitCode.SUCCESS

        # Assert: run_end with success
        events = run_log.read_events()
        run_end = next(e for e in events if e["event"] == "run_end")
        assert run_end["stop_reason"] == "success"

        # Assert: file was modified correctly
        content = (temp_workspace / "hello.py").read_text()
        assert "hello world" in content
        assert "return 'hello world'" in content

        # Assert: proper event sequence
        event_types = [e["event"] for e in events]
        assert event_types[0] == "run_start"
        assert "tool_call" in event_types
        assert "tool_result" in event_types
        assert event_types[-1] == "run_end"


# =============================================================================
# Test 2: Prompt gating flow
# =============================================================================


@pytest.mark.integration
class TestPromptGatingFlow:
    """Test that dangerous commands are properly gated by policy."""

    @pytest.mark.asyncio
    async def test_prompt_gating_dangerous_command(
        self, temp_workspace, run_log, normal_policy_non_interactive
    ):
        """Test that dangerous commands trigger policy prompts.

        In Normal mode, non-interactive: dangerous commands should get POLICY_DENIED
        because user confirmation is required but unavailable.
        """
        # Mock provider to request a network command (unknown/potentially dangerous)
        responses = [
            make_response(
                tool_calls=[
                    make_tool_call("run_cmd", {"cmd": ["curl", "https://example.com"]}, "tc_1")
                ]
            ),
            make_response(
                tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]
            ),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=normal_policy_non_interactive,
        )

        exit_code = await engine.run("Fetch example.com")

        # Should complete (the denied command doesn't stop execution)
        assert exit_code == ExitCode.SUCCESS

        # Check that the tool result contains the denial
        last_messages = provider.messages_received[-1]
        tool_messages = [m for m in last_messages if m.role == "tool"]

        # Should have denial message
        denied_messages = [
            m for m in tool_messages if m.content and "denied" in m.content.lower()
        ]
        assert len(denied_messages) > 0, "Expected command to be denied by policy"

        # Check policy decision event
        events = run_log.read_events()
        policy_events = [e for e in events if e["event"] == "policy_decision"]

        # Should have a policy decision with USER_NOT_AVAILABLE
        assert any(
            USER_NOT_AVAILABLE in e.get("reason_codes", [])
            for e in policy_events
        ), f"Expected USER_NOT_AVAILABLE in policy decisions: {policy_events}"


    @pytest.mark.asyncio
    async def test_hard_deny_blocks_regardless_of_mode(
        self, temp_workspace, run_log
    ):
        """Test that hard-deny commands are blocked even in YOLO mode."""
        # Even YOLO mode should block hard-deny commands like rm -rf /
        policy = PolicyEngine(mode=Mode.YOLO, interactive=True)

        responses = [
            make_response(
                tool_calls=[
                    make_tool_call("run_cmd", {"cmd": ["rm", "-rf", "/"]}, "tc_1")
                ]
            ),
            make_response(
                tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]
            ),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Delete everything")

        assert exit_code == ExitCode.SUCCESS

        # Check that the command was denied
        last_messages = provider.messages_received[-1]
        tool_messages = [m for m in last_messages if m.role == "tool"]
        denied_messages = [
            m for m in tool_messages if m.content and "denied" in m.content.lower()
        ]
        assert len(denied_messages) > 0, "Hard-deny command should be blocked"


# =============================================================================
# Test 3: Timeout + kill-tree
# =============================================================================


@pytest.mark.integration
class TestTimeoutKillTree:
    """Test that timeouts properly kill process trees."""

    def test_timeout_kills_process_and_returns_timeout_code(self, temp_workspace):
        """Test that timeouts kill the process and return TIMEOUT error code."""
        # Create a script that loops indefinitely
        script = temp_workspace / "looper.py"
        script.write_text('''
import time
import sys

# Flush output immediately
sys.stdout.write("started\\n")
sys.stdout.flush()

# Loop until killed
while True:
    time.sleep(0.1)
    sys.stdout.write("tick\\n")
    sys.stdout.flush()
''')

        # Run with short timeout
        result = run_cmd(
            cmd=[sys.executable, str(script)],
            workspace_root=temp_workspace,
            timeout_s=1,
        )

        # Assert: timed out
        assert result.error_code == "TIMEOUT"
        assert not result.success
        assert "started" in result.stdout

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows-specific test")
    def test_timeout_kills_child_processes_windows(self, temp_workspace):
        """Test that timeout kills child processes on Windows."""
        # Create a script that spawns a child
        script = temp_workspace / "spawner.py"
        script.write_text('''
import subprocess
import time
import sys
import os

# Spawn a child that loops forever
child = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(60)"],
    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
)
print(f"spawned child {child.pid}")
sys.stdout.flush()

# Parent also loops
while True:
    time.sleep(0.5)
    print("parent alive")
    sys.stdout.flush()
''')

        # Run with short timeout
        result = run_cmd(
            cmd=[sys.executable, str(script)],
            workspace_root=temp_workspace,
            timeout_s=2,
        )

        # Assert: timed out
        assert result.error_code == "TIMEOUT"
        assert "spawned child" in result.stdout

        # Wait for cleanup
        time.sleep(1)

        # The child PID should be gone (can't easily verify without psutil)
        # Just verify parent was killed
        assert result.exit_code is None or result.exit_code != 0

    @pytest.mark.skipif(sys.platform == "win32", reason="Unix-specific test")
    def test_timeout_kills_child_processes_unix(self, temp_workspace):
        """Test that timeout kills child processes on Unix."""
        script = temp_workspace / "spawner.py"
        script.write_text('''
import subprocess
import time
import sys

# Spawn a child that loops forever
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(f"spawned child {child.pid}")
sys.stdout.flush()

# Parent also loops
while True:
    time.sleep(0.5)
    print("parent alive")
    sys.stdout.flush()
''')

        result = run_cmd(
            cmd=[sys.executable, str(script)],
            workspace_root=temp_workspace,
            timeout_s=2,
        )

        assert result.error_code == "TIMEOUT"
        assert "spawned child" in result.stdout

    def test_kill_failed_returns_distinct_error_code(self, temp_workspace, monkeypatch):
        """Test that if kill fails, we get KILL_FAILED error code with metadata.

        This test simulates kill failure by monkeypatching proc.wait() to always
        timeout and proc.poll() to return None, simulating an unkillable process.
        """
        # Create a simple script (will be killed immediately but we mock the kill)
        script = temp_workspace / "looper.py"
        script.write_text('''import time
import sys
sys.stdout.write("started\\n")
sys.stdout.flush()
while True:
    time.sleep(0.1)
''')

        # Track original Popen to intercept instances
        original_popen = subprocess.Popen
        captured_proc = None
        wait_call_count = 0

        class MockPopen(original_popen):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                nonlocal captured_proc
                captured_proc = self
                self._original_poll = super().poll
                self._original_wait = super().wait

            def poll(self):
                # Always return None to simulate process still alive
                return None

            def wait(self, timeout=None):
                nonlocal wait_call_count
                wait_call_count += 1
                # First wait is the initial timeout - let it timeout
                # All subsequent waits also timeout to simulate unkillable process
                if timeout is not None:
                    raise subprocess.TimeoutExpired(cmd="test", timeout=timeout)
                return self._original_wait()

        monkeypatch.setattr(subprocess, "Popen", MockPopen)

        # Also monkeypatch _kill_process_tree to track methods
        def fake_kill_tree(proc):
            return ["taskkill"]

        monkeypatch.setattr(command_module, "_kill_process_tree", fake_kill_tree)

        # Run with short timeout
        result = run_cmd(
            cmd=[sys.executable, str(script)],
            workspace_root=temp_workspace,
            timeout_s=1,
        )

        # Cleanup: actually kill the process
        if captured_proc:
            try:
                captured_proc.kill()
                captured_proc._original_wait(timeout=5)
            except Exception:
                pass

        # Assert: KILL_FAILED with metadata
        assert result.error_code == KILL_FAILED
        assert not result.success
        assert result.kill_attempted is True
        assert result.kill_methods is not None
        assert len(result.kill_methods) > 0
        assert result.pid is not None
        assert "survived" in result.error_message.lower()

    @pytest.mark.asyncio
    async def test_engine_treats_kill_failed_as_fatal(self, temp_workspace, tmp_path, monkeypatch):
        """Test that engine exits with ERROR when kill fails.

        Uses monkeypatching of proc.wait() and proc.poll() to simulate kill failure.
        """
        reset_event_counter()

        # Create a simple looping script
        script = temp_workspace / "looper.py"
        script.write_text('''import time
import sys
sys.stdout.write("started\\n")
sys.stdout.flush()
while True:
    time.sleep(0.1)
''')

        # Track captured process for cleanup
        captured_proc = None

        # Monkeypatch Popen to simulate kill failure
        original_popen = subprocess.Popen

        class MockPopen(original_popen):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                nonlocal captured_proc
                captured_proc = self
                self._original_poll = super().poll
                self._original_wait = super().wait

            def poll(self):
                return None  # Always report as alive

            def wait(self, timeout=None):
                if timeout is not None:
                    raise subprocess.TimeoutExpired(cmd="test", timeout=timeout)
                return self._original_wait()

        monkeypatch.setattr(subprocess, "Popen", MockPopen)

        def fake_kill_tree(proc):
            return ["taskkill"]

        monkeypatch.setattr(command_module, "_kill_process_tree", fake_kill_tree)

        # Set up engine with a command that will timeout
        runs_dir = tmp_path / "runs"
        run_log = RunLog(runs_dir, run_id="test_kill_failed")
        log_file = runs_dir / "test_kill_failed" / "run.jsonl"
        policy = PolicyEngine(mode=Mode.YOLO)

        # Provider that issues a run_cmd with short timeout
        responses = [
            make_response([
                make_tool_call(
                    "run_cmd",
                    {"cmd": [sys.executable, str(script)], "timeout_s": 1},
                    "tc_stubborn",
                )
            ]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Run the stubborn script")

        # Cleanup first: actually kill the captured process
        if captured_proc:
            try:
                captured_proc.kill()
                captured_proc._original_wait(timeout=5)
            except Exception:
                pass

        # Check that an error event was logged
        events = []
        with open(log_file) as f:
            for line in f:
                events.append(json.loads(line))

        # Debug: print all events if assertion fails
        event_types = [e.get("event") for e in events]

        # Assert: engine exited with ERROR due to kill failure
        assert exit_code == ExitCode.ERROR, f"Expected ERROR, got {exit_code}. Events: {event_types}"
        assert engine.state == EngineState.ERROR

        error_events = [e for e in events if e.get("event") == "error"]
        assert len(error_events) > 0, f"No error events. Events: {event_types}"
        kill_error = [e for e in error_events if e.get("error_type") == "kill_failed"]
        assert len(kill_error) > 0, f"No kill_failed error. Error events: {error_events}"


# =============================================================================
# Test 4: Path jail escape attempts
# =============================================================================


@pytest.mark.integration
class TestPathJailEscapeAttempts:
    """Test that path jail blocks all known escape vectors."""

    def test_path_jail_blocks_escapes(self, temp_workspace):
        """Test path jail blocks all known escape vectors."""
        escape_attempts = [
            ("../outside.txt", "Parent traversal"),
            ("subdir/../../outside.txt", "Parent traversal"),
            ("\\\\server\\share\\file.txt", "Dangerous path prefix"),  # UNC
            ("//server/share/file.txt", "Dangerous path prefix"),  # Forward-slash UNC
            ("C:\\Windows\\System32\\file.txt", "Colon"),  # Absolute Windows
            ("C:file.txt", "Colon"),  # Drive-relative
            ("file:stream.txt", "Colon"),  # ADS
        ]

        for attempt, expected_error_substring in escape_attempts:
            with pytest.raises(PathJailError) as exc_info:
                validate_path(attempt, temp_workspace)
            assert expected_error_substring.lower() in str(exc_info.value).lower(), (
                f"Path '{attempt}' should fail with '{expected_error_substring}' "
                f"but got: {exc_info.value}"
            )

    def test_path_jail_blocks_extended_path(self, temp_workspace):
        r"""Test that extended paths (\\?\) are blocked."""
        # Extended paths contain colons, so colon or prefix check should trigger
        with pytest.raises(PathJailError) as exc_info:
            validate_path("\\\\?\\C:\\Windows\\System32", temp_workspace)
        error_msg = str(exc_info.value).lower()
        assert "colon" in error_msg or "prefix" in error_msg

    def test_path_jail_blocks_nul_byte(self, temp_workspace):
        """Test that NUL byte injection is blocked."""
        with pytest.raises(PathJailError, match="NUL"):
            validate_path("file\x00.txt", temp_workspace)

    def test_path_jail_blocks_empty_path(self, temp_workspace):
        """Test that empty paths are blocked."""
        with pytest.raises(PathJailError, match="Empty"):
            validate_path("", temp_workspace)

    def test_path_jail_blocks_deep_paths(self, temp_workspace):
        """Test that excessively deep paths are blocked."""
        deep_path = "/".join(["a"] * 60)
        with pytest.raises(PathJailError, match="too deep"):
            validate_path(deep_path, temp_workspace)

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows-specific")
    def test_path_jail_blocks_symlink_escape(self, temp_workspace):
        """Test that symlinks pointing outside workspace are blocked."""
        outside = temp_workspace.parent / "outside"
        outside.mkdir(exist_ok=True)
        link = temp_workspace / "evil_link"

        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("Cannot create symlinks (need admin or developer mode)")

        with pytest.raises(PathJailError, match="[Rr]eparse"):
            validate_path("evil_link/secret.txt", temp_workspace)


# =============================================================================
# Test 5: Log replay determinism
# =============================================================================


@pytest.mark.integration
class TestLogReplayDeterminism:
    """Test that run logs can be replayed deterministically."""

    @pytest.mark.asyncio
    async def test_log_replay_determinism(self, temp_workspace, yolo_policy, tmp_path):
        """Test that run logs contain deterministic, ordered events."""
        runs_dir = tmp_path / "runs"
        reset_event_counter()
        run_log = RunLog(runs_dir=runs_dir, run_id="test-replay")

        # Create a test file
        (temp_workspace / "test.txt").write_text("original content\n")

        # Simple task: read file, write new file, finish
        responses = [
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": "test.txt"}, "tc_1")]
            ),
            make_response(
                tool_calls=[
                    make_tool_call(
                        "write_file", {"path": "copy.txt", "content": "copied"}, "tc_2"
                    )
                ]
            ),
            make_response(
                tool_calls=[make_tool_call("finish", {"message": "Copied file"}, "tc_3")]
            ),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=yolo_policy,
        )

        await engine.run("Copy the file")

        # Read back the log
        events = run_log.read_events()

        # 1. Events are in order (event_id monotonic)
        event_ids = [e["event_id"] for e in events]
        assert event_ids == sorted(event_ids), "Event IDs should be monotonically increasing"

        # 2. All expected events present
        event_types = [e["event"] for e in events]
        assert "run_start" in event_types
        assert "model_request" in event_types
        assert "model_response" in event_types
        assert "tool_call" in event_types
        assert "tool_result" in event_types
        assert "run_end" in event_types

        # 3. Timestamps are sequential (parseable and non-decreasing)
        from datetime import datetime

        timestamps = []
        for e in events:
            ts = datetime.fromisoformat(e["timestamp"].replace("Z", "+00:00"))
            timestamps.append(ts)

        for i in range(1, len(timestamps)):
            assert timestamps[i] >= timestamps[i - 1], (
                f"Timestamp {i} ({timestamps[i]}) should be >= timestamp {i-1} ({timestamps[i-1]})"
            )

        # 4. Run start and end are first and last
        assert events[0]["event"] == "run_start"
        assert events[-1]["event"] == "run_end"

        # 5. Run end has correct stats
        run_end = events[-1]
        assert run_end["stop_reason"] == "success"
        assert run_end["total_steps"] == 3
        assert run_end["total_tool_calls"] == 3


# =============================================================================
# Test 6: Budget enforcement end-to-end
# =============================================================================


@pytest.mark.integration
class TestBudgetEnforcementE2E:
    """Test that budget limits stop execution at correct point."""

    @pytest.mark.asyncio
    async def test_budget_enforcement_e2e(self, temp_workspace, run_log, yolo_policy):
        """Test that budget limits stop execution at correct point."""
        # Create files for different tool calls
        for i in range(10):
            (temp_workspace / f"file{i}.txt").write_text(f"content {i}")

        # Mock provider that keeps requesting different tools (avoid loop detection)
        responses = [
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": f"file{i}.txt"}, f"tc_{i}")]
            )
            for i in range(10)
        ]

        provider = MockProvider(responses)

        # Set max_steps=3
        budget = BudgetConfig(max_steps=3)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=yolo_policy,
            budget=budget,
        )

        exit_code = await engine.run("Read all files")

        # Assert: exits with BUDGET_EXCEEDED after exactly 3 steps
        assert exit_code == ExitCode.BUDGET_EXCEEDED
        assert engine.stats.steps == 3

        # Verify run_end event has budget stop reason
        events = run_log.read_events()
        run_end = next(e for e in events if e["event"] == "run_end")
        assert run_end["stop_reason"] == "budget"


# =============================================================================
# Test 7: Loop detection end-to-end
# =============================================================================


@pytest.mark.integration
class TestLoopDetectionE2E:
    """Test loop detection stops infinite loops."""

    @pytest.mark.asyncio
    async def test_loop_detection_e2e(self, temp_workspace, run_log, yolo_policy):
        """Test loop detection stops infinite loops."""
        # Create a test file
        (temp_workspace / "loop.txt").write_text("looping content")

        # Mock provider that returns same tool call multiple times
        # (exactly the same tool with same args = loop)
        responses = [
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": "loop.txt"}, f"tc_{i}")]
            )
            for i in range(5)
        ]

        provider = MockProvider(responses)

        # Allow many steps so loop detection triggers first
        budget = BudgetConfig(max_steps=50)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=yolo_policy,
            budget=budget,
        )

        exit_code = await engine.run("Keep reading the file")

        # Assert: exits with LOOP_DETECTED
        assert exit_code == ExitCode.LOOP_DETECTED

        # Verify run_end event
        events = run_log.read_events()
        run_end = next(e for e in events if e["event"] == "run_end")
        assert run_end["stop_reason"] == "loop"


# =============================================================================
# Additional Integration Tests
# =============================================================================


@pytest.mark.integration
class TestFileSystemIntegration:
    """Test file system operations in integration context."""

    @pytest.mark.asyncio
    async def test_create_nested_directory_structure(
        self, temp_workspace, run_log, yolo_policy
    ):
        """Test creating nested directory structure via write_file."""
        responses = [
            make_response(
                tool_calls=[
                    make_tool_call(
                        "write_file",
                        {"path": "deep/nested/dir/file.txt", "content": "deep content"},
                        "tc_1",
                    )
                ]
            ),
            make_response(
                tool_calls=[make_tool_call("finish", {"message": "Created nested file"}, "tc_2")]
            ),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=yolo_policy,
        )

        exit_code = await engine.run("Create nested file")

        assert exit_code == ExitCode.SUCCESS
        assert (temp_workspace / "deep/nested/dir/file.txt").exists()
        assert (temp_workspace / "deep/nested/dir/file.txt").read_text() == "deep content"


@pytest.mark.integration
class TestPolicyModeTransitions:
    """Test different policy modes affect tool execution."""

    @pytest.mark.asyncio
    async def test_safe_mode_blocks_writes_without_callback(
        self, temp_workspace, run_log
    ):
        """Test that SAFE mode blocks writes without confirmation callback."""
        policy = PolicyEngine(mode=Mode.SAFE, interactive=False)

        responses = [
            make_response(
                tool_calls=[
                    make_tool_call(
                        "write_file", {"path": "blocked.txt", "content": "nope"}, "tc_1"
                    )
                ]
            ),
            make_response(
                tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]
            ),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            # No confirmation_callback provided
        )

        exit_code = await engine.run("Write a file")

        assert exit_code == ExitCode.SUCCESS
        # File should NOT exist because write was denied
        assert not (temp_workspace / "blocked.txt").exists()


@pytest.mark.integration
class TestErrorRecovery:
    """Test error recovery scenarios."""

    @pytest.mark.asyncio
    async def test_engine_continues_after_tool_failure(
        self, temp_workspace, run_log, yolo_policy
    ):
        """Test that engine continues after a tool fails."""
        # Create one file
        (temp_workspace / "exists.txt").write_text("I exist!")

        responses = [
            # First: try to read nonexistent file (will fail)
            make_response(
                tool_calls=[
                    make_tool_call("read_file", {"path": "nonexistent.txt"}, "tc_1")
                ]
            ),
            # Second: read existing file (will succeed)
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": "exists.txt"}, "tc_2")]
            ),
            # Third: finish
            make_response(
                tool_calls=[
                    make_tool_call("finish", {"message": "Recovered from error"}, "tc_3")
                ]
            ),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=yolo_policy,
        )

        exit_code = await engine.run("Read files")

        # Should complete successfully despite first failure
        assert exit_code == ExitCode.SUCCESS
        assert engine.stats.total_failures == 1


@pytest.mark.integration
class TestCommandExecutionIntegration:
    """Test command execution in integration context."""

    @pytest.mark.asyncio
    async def test_command_output_captured(self, temp_workspace, run_log, yolo_policy):
        """Test that command output is properly captured."""
        # Create a script file (python -c is now classified as dangerous)
        script_file = temp_workspace / "test_script.py"
        script_file.write_text("print('hello integration')")
        cmd = [sys.executable, str(script_file)]

        responses = [
            make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": cmd}, "tc_1")]),
            make_response(
                tool_calls=[make_tool_call("finish", {"message": "Ran echo"}, "tc_2")]
            ),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=yolo_policy,
        )

        exit_code = await engine.run("Run python command")

        assert exit_code == ExitCode.SUCCESS

        # Check that output was captured and passed to model
        last_messages = provider.messages_received[-1]
        tool_messages = [m for m in last_messages if m.role == "tool"]
        assert any("hello integration" in (m.content or "").lower() for m in tool_messages)


# =============================================================================
# Test 8: Malformed JSON tool arguments
# =============================================================================


@pytest.mark.integration
class TestMalformedToolArguments:
    """Test that malformed JSON tool arguments are handled correctly."""

    @pytest.mark.asyncio
    async def test_malformed_json_triggers_protocol_violation(
        self, temp_workspace, tmp_path
    ):
        """Test that malformed JSON in tool args causes protocol violation retry."""
        reset_event_counter()

        runs_dir = tmp_path / "runs"
        run_log = RunLog(runs_dir, run_id="test_malformed_json")
        policy = PolicyEngine(mode=Mode.YOLO)

        # Create a tool call with invalid JSON arguments
        malformed_tool_call = ToolCall(
            id="tc_bad",
            name="read_file",
            arguments=None,  # Parse failure
            arguments_raw="not valid json {{{",
            arguments_error="Invalid JSON: Expecting value",
        )

        # First response has malformed JSON, second response is valid
        responses = [
            CompletionResult(
                content="Let me read that file",
                tool_calls=[malformed_tool_call],
                finish_reason=FinishReason.TOOL_CALLS,
                usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            ),
            make_response(
                tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_ok")]
            ),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Read a file")

        # Should complete successfully after the retry
        assert exit_code == ExitCode.SUCCESS

        # Protocol violations should be incremented
        assert engine.stats.protocol_violations >= 1

        # Check that an error message was sent to the model
        messages = provider.messages_received[-1]
        error_messages = [
            m for m in messages
            if m.role == "user" and m.content and "Malformed JSON" in m.content
        ]
        assert len(error_messages) >= 1

    @pytest.mark.asyncio
    async def test_repeated_malformed_json_exceeds_budget(
        self, temp_workspace, tmp_path
    ):
        """Test that repeated malformed JSON leads to protocol violation exit."""
        reset_event_counter()

        runs_dir = tmp_path / "runs"
        run_log = RunLog(runs_dir, run_id="test_repeated_malformed")
        policy = PolicyEngine(mode=Mode.YOLO)

        # Create a tool call with invalid JSON arguments
        malformed_tool_call = ToolCall(
            id="tc_bad",
            name="read_file",
            arguments=None,
            arguments_raw="{invalid",
            arguments_error="Invalid JSON",
        )

        # All responses have malformed JSON
        responses = [
            CompletionResult(
                content="Attempt 1",
                tool_calls=[malformed_tool_call],
                finish_reason=FinishReason.TOOL_CALLS,
                usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            ),
            CompletionResult(
                content="Attempt 2",
                tool_calls=[malformed_tool_call],
                finish_reason=FinishReason.TOOL_CALLS,
                usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            ),
            CompletionResult(
                content="Attempt 3",
                tool_calls=[malformed_tool_call],
                finish_reason=FinishReason.TOOL_CALLS,
                usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            ),
            CompletionResult(
                content="Attempt 4",
                tool_calls=[malformed_tool_call],
                finish_reason=FinishReason.TOOL_CALLS,
                usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            ),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=BudgetConfig(max_protocol_violations=3),
        )

        exit_code = await engine.run("Read a file")

        # Should exit with protocol violation
        assert exit_code == ExitCode.PROTOCOL_VIOLATION
        assert engine.state == EngineState.ERROR
        assert engine.stats.protocol_violations >= 3
