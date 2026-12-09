"""Tests for the agent engine."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from operator_core.engine import (
    AgentEngine,
    BudgetConfig,
    EngineState,
    ExitCode,
)
from operator_core.events import reset_event_counter
from operator_core.policy.engine import Mode, PolicyEngine
from operator_core.provider import (
    CompletionResult,
    FinishReason,
    Message,
    ToolCall,
    ToolSchema,
    Usage,
)
from operator_core.run_log import RunLog


class MockProvider:
    """Mock LLM provider for testing."""

    def __init__(self, responses: list[CompletionResult] | None = None):
        """Initialize with optional list of responses to return in sequence."""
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
        """Return mocked completion result."""
        self.messages_received.append(list(messages))  # Copy messages

        if self.call_count < len(self.responses):
            response = self.responses[self.call_count]
            self.call_count += 1
            return response

        # Default response if no more responses configured
        return CompletionResult(
            content="I don't know what to do.",
            tool_calls=[
                ToolCall(
                    id="tc_finish",
                    name="finish",
                    arguments={"message": "Task completed"},
                    arguments_raw='{"message": "Task completed"}',
                )
            ],
            finish_reason=FinishReason.TOOL_CALLS,
            usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )

    async def close(self) -> None:
        """Close the provider."""
        pass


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
def policy():
    """Create a policy engine in YOLO mode."""
    return PolicyEngine(mode=Mode.YOLO, interactive=False)


def make_tool_call(name: str, args: dict[str, Any], call_id: str = "tc_1") -> ToolCall:
    """Helper to create a ToolCall."""
    import json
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


class TestBudgetMaxSteps:
    """Tests for max_steps budget."""

    @pytest.mark.asyncio
    async def test_max_steps_exceeded(self, temp_workspace, run_log, policy):
        """Engine should stop when max_steps is exceeded."""
        # Create responses that use DIFFERENT files each step to avoid loop detection
        for i in range(10):
            (temp_workspace / f"file{i}.txt").write_text(f"content{i}")

        responses = [
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": f"file{i}.txt"}, f"tc_{i}")]
            )
            for i in range(10)
        ]

        provider = MockProvider(responses)
        budget = BudgetConfig(max_steps=3)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        exit_code = await engine.run("Read files")

        assert exit_code == ExitCode.BUDGET_EXCEEDED
        assert engine.stats.steps == 3


class TestBudgetMaxToolCalls:
    """Tests for max_tool_calls budget."""

    @pytest.mark.asyncio
    async def test_max_tool_calls_exceeded(self, temp_workspace, run_log, policy):
        """Engine should stop when max_tool_calls is exceeded."""
        # Create test files with different names
        for i in range(20):
            (temp_workspace / f"file{i}.txt").write_text(f"content{i}")

        # Create responses with multiple tool calls using DIFFERENT paths each step
        responses = []
        for step in range(10):
            base = step * 2
            responses.append(
                make_response(
                    tool_calls=[
                        make_tool_call("read_file", {"path": f"file{base}.txt"}, f"tc_{step}_1"),
                        make_tool_call("read_file", {"path": f"file{base+1}.txt"}, f"tc_{step}_2"),
                    ]
                )
            )

        provider = MockProvider(responses)
        budget = BudgetConfig(max_tool_calls=5)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        exit_code = await engine.run("Do some file operations")

        assert exit_code == ExitCode.BUDGET_EXCEEDED
        assert engine.stats.tool_calls >= 5


class TestBudgetMaxWallTime:
    """Tests for max_wall_time_s budget."""

    @pytest.mark.asyncio
    async def test_max_wall_time_exceeded(self, temp_workspace, run_log, policy):
        """Engine should stop when max_wall_time is exceeded."""
        call_count = [0]

        # Create a slow mock provider
        class SlowProvider(MockProvider):
            async def chat_completion(self, *args, **kwargs):
                await asyncio.sleep(0.2)  # Slow response
                call_count[0] += 1
                return make_response(
                    tool_calls=[make_tool_call("list_dir", {"path": "."}, f"tc_{call_count[0]}")]
                )

        provider = SlowProvider()
        budget = BudgetConfig(max_wall_time_s=0.3)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        exit_code = await engine.run("Do something slow")

        assert exit_code == ExitCode.BUDGET_EXCEEDED


class TestLoopDetection:
    """Tests for loop detection."""

    @pytest.mark.asyncio
    async def test_loop_detected(self, temp_workspace, run_log, policy):
        """Engine should detect tool call loops."""
        # Create a test file
        (temp_workspace / "test.txt").write_text("hello")

        # Same tool call with same arguments 3 times in a row
        responses = [
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": "test.txt"}, f"tc_{i}")]
            )
            for i in range(5)
        ]

        provider = MockProvider(responses)
        budget = BudgetConfig(max_steps=10)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        exit_code = await engine.run("Read a file")

        assert exit_code == ExitCode.LOOP_DETECTED


    @pytest.mark.asyncio
    async def test_no_loop_with_different_calls(self, temp_workspace, run_log, policy):
        """Engine should not detect loop with different tool calls."""
        # Create test files
        (temp_workspace / "a.txt").write_text("a")
        (temp_workspace / "b.txt").write_text("b")
        (temp_workspace / "c.txt").write_text("c")

        # Different tool calls each time, then finish
        responses = [
            make_response(tool_calls=[make_tool_call("read_file", {"path": "a.txt"}, "tc_1")]),
            make_response(tool_calls=[make_tool_call("read_file", {"path": "b.txt"}, "tc_2")]),
            make_response(tool_calls=[make_tool_call("read_file", {"path": "c.txt"}, "tc_3")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_4")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Read some files")

        assert exit_code == ExitCode.SUCCESS


class TestFinishTool:
    """Tests for finish tool."""

    @pytest.mark.asyncio
    async def test_finish_tool_stops_engine(self, temp_workspace, run_log, policy):
        """Finish tool should stop the engine with success."""
        responses = [
            make_response(
                tool_calls=[make_tool_call("finish", {"message": "All done!"}, "tc_1")]
            )
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Do something")

        assert exit_code == ExitCode.SUCCESS
        assert engine.state == EngineState.DONE


    @pytest.mark.asyncio
    async def test_finish_must_be_only_tool(self, temp_workspace, run_log, policy):
        """Finish tool must be the only tool call."""
        # Create test file
        (temp_workspace / "test.txt").write_text("hello")

        # First response has finish + another tool (protocol violation)
        # Second response has just finish
        responses = [
            make_response(
                tool_calls=[
                    make_tool_call("read_file", {"path": "test.txt"}, "tc_1"),
                    make_tool_call("finish", {"message": "Done"}, "tc_2"),
                ]
            ),
            make_response(
                tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_3")]
            ),
        ]

        provider = MockProvider(responses)
        budget = BudgetConfig(max_protocol_violations=5)  # Allow retries

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        exit_code = await engine.run("Do something")

        assert exit_code == ExitCode.SUCCESS
        assert engine.stats.protocol_violations == 1


class TestNeedInputTool:
    """Tests for need_input tool."""

    @pytest.mark.asyncio
    async def test_need_input_stops_engine(self, temp_workspace, run_log, policy):
        """Need_input tool should stop with NEEDS_INPUT code."""
        responses = [
            make_response(
                tool_calls=[make_tool_call("need_input", {"question": "What file?"}, "tc_1")]
            )
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Do something")

        assert exit_code == ExitCode.NEEDS_INPUT
        assert engine.state == EngineState.NEEDS_INPUT


class TestAbortTool:
    """Tests for abort tool."""

    @pytest.mark.asyncio
    async def test_abort_tool_stops_engine(self, temp_workspace, run_log, policy):
        """Abort tool should stop with MODEL_ABORT code."""
        responses = [
            make_response(
                tool_calls=[make_tool_call("abort", {"reason": "Cannot proceed"}, "tc_1")]
            )
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Do something impossible")

        assert exit_code == ExitCode.MODEL_ABORT
        assert engine.state == EngineState.ERROR


class TestConsecutiveFailures:
    """Tests for consecutive failure tracking."""

    @pytest.mark.asyncio
    async def test_consecutive_failures_budget(self, temp_workspace, run_log, policy):
        """Engine should stop after too many consecutive failures."""
        # Tool calls that will all fail (file doesn't exist) - use different paths
        responses = [
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": f"nonexistent{i}.txt"}, f"tc_{i}")]
            )
            for i in range(10)
        ]

        provider = MockProvider(responses)
        budget = BudgetConfig(max_consecutive_failures=3)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        exit_code = await engine.run("Read a nonexistent file")

        assert exit_code == ExitCode.BUDGET_EXCEEDED
        assert engine.stats.consecutive_failures >= 3


    @pytest.mark.asyncio
    async def test_consecutive_failures_reset(self, temp_workspace, run_log, policy):
        """Consecutive failures should reset after a success."""
        # Create a file for successful read
        (temp_workspace / "exists.txt").write_text("hello")

        # Fail, fail, succeed, fail, fail, finish
        responses = [
            make_response(tool_calls=[make_tool_call("read_file", {"path": "no1.txt"}, "tc_1")]),
            make_response(tool_calls=[make_tool_call("read_file", {"path": "no2.txt"}, "tc_2")]),
            make_response(tool_calls=[make_tool_call("read_file", {"path": "exists.txt"}, "tc_3")]),
            make_response(tool_calls=[make_tool_call("read_file", {"path": "no3.txt"}, "tc_4")]),
            make_response(tool_calls=[make_tool_call("read_file", {"path": "no4.txt"}, "tc_5")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_6")]),
        ]

        provider = MockProvider(responses)
        budget = BudgetConfig(max_consecutive_failures=3)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        exit_code = await engine.run("Read files")

        # Should complete because consecutive failures reset after success
        assert exit_code == ExitCode.SUCCESS


class TestProtocolViolations:
    """Tests for protocol violation tracking."""

    @pytest.mark.asyncio
    async def test_protocol_violations_budget(self, temp_workspace, run_log, policy):
        """Engine should stop after too many protocol violations."""
        # Responses without tool calls (protocol violation - should use finish)
        responses = [
            make_response(content="I'm done", finish_reason=FinishReason.STOP)
            for _ in range(5)
        ]

        provider = MockProvider(responses)
        budget = BudgetConfig(max_protocol_violations=2)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        exit_code = await engine.run("Do something")

        assert exit_code == ExitCode.PROTOCOL_VIOLATION
        assert engine.stats.protocol_violations >= 2


    @pytest.mark.asyncio
    async def test_too_many_tool_calls_per_step(self, temp_workspace, run_log, policy):
        """Engine should flag protocol violation for too many tool calls per step."""
        # Create test files
        for i in range(20):
            (temp_workspace / f"file{i}.txt").write_text(f"content{i}")

        # Response with too many tool calls
        responses = [
            make_response(
                tool_calls=[
                    make_tool_call("read_file", {"path": f"file{i}.txt"}, f"tc_{i}")
                    for i in range(10)  # More than default max of 8
                ]
            ),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_fin")]),
        ]

        provider = MockProvider(responses)
        budget = BudgetConfig(max_tool_calls_per_step=8, max_protocol_violations=5)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        exit_code = await engine.run("Read many files")

        assert exit_code == ExitCode.SUCCESS
        assert engine.stats.protocol_violations == 1


class TestToolExecution:
    """Tests for tool execution."""

    @pytest.mark.asyncio
    async def test_read_file_tool(self, temp_workspace, run_log, policy):
        """Test read_file tool execution."""
        (temp_workspace / "hello.txt").write_text("Hello, World!")

        responses = [
            make_response(tool_calls=[make_tool_call("read_file", {"path": "hello.txt"}, "tc_1")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Read file"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Read hello.txt")

        assert exit_code == ExitCode.SUCCESS
        # Check that the file content was in the message
        last_messages = provider.messages_received[-1]
        tool_messages = [m for m in last_messages if m.role == "tool"]
        assert any("Hello, World!" in (m.content or "") for m in tool_messages)


    @pytest.mark.asyncio
    async def test_write_file_tool(self, temp_workspace, run_log, policy):
        """Test write_file tool execution."""
        responses = [
            make_response(
                tool_calls=[
                    make_tool_call("write_file", {"path": "new.txt", "content": "New content"}, "tc_1")
                ]
            ),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Wrote file"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Write a file")

        assert exit_code == ExitCode.SUCCESS
        assert (temp_workspace / "new.txt").read_text() == "New content"


    @pytest.mark.asyncio
    async def test_list_dir_tool(self, temp_workspace, run_log, policy):
        """Test list_dir tool execution."""
        (temp_workspace / "file1.txt").write_text("1")
        (temp_workspace / "file2.txt").write_text("2")
        (temp_workspace / "subdir").mkdir()

        responses = [
            make_response(tool_calls=[make_tool_call("list_dir", {"path": "."}, "tc_1")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Listed dir"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("List directory")

        assert exit_code == ExitCode.SUCCESS


    @pytest.mark.asyncio
    async def test_run_cmd_tool(self, temp_workspace, run_log, policy):
        """Test run_cmd tool execution."""
        import sys

        # Use a simple command that works on both Windows and Unix
        if sys.platform == "win32":
            cmd = ["cmd", "/c", "echo", "hello"]
        else:
            cmd = ["echo", "hello"]

        responses = [
            make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": cmd}, "tc_1")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Ran command"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Run a command")

        assert exit_code == ExitCode.SUCCESS


    @pytest.mark.asyncio
    async def test_unknown_tool(self, temp_workspace, run_log, policy):
        """Test handling of unknown tool."""
        responses = [
            make_response(tool_calls=[make_tool_call("unknown_tool", {"arg": "value"}, "tc_1")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Call unknown tool")

        assert exit_code == ExitCode.SUCCESS
        # Should have error in tool response
        last_messages = provider.messages_received[-1]
        tool_messages = [m for m in last_messages if m.role == "tool"]
        assert any("Unknown tool" in (m.content or "") for m in tool_messages)


class TestProviderErrors:
    """Tests for provider error handling."""

    @pytest.mark.asyncio
    async def test_provider_exception(self, temp_workspace, run_log, policy):
        """Engine should handle provider exceptions."""
        class FailingProvider(MockProvider):
            async def chat_completion(self, *args, **kwargs):
                raise Exception("Provider failed!")

        provider = FailingProvider()

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Do something")

        assert exit_code == ExitCode.ERROR


class TestEventLogging:
    """Tests for event logging."""

    @pytest.mark.asyncio
    async def test_run_events_logged(self, temp_workspace, run_log, policy):
        """Test that run start and end events are logged."""
        responses = [
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_1")])
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        await engine.run("Simple task")

        events = run_log.read_events()
        event_types = [e["event"] for e in events]

        assert "run_start" in event_types
        assert "run_end" in event_types


    @pytest.mark.asyncio
    async def test_tool_events_logged(self, temp_workspace, run_log, policy):
        """Test that tool call and result events are logged."""
        (temp_workspace / "test.txt").write_text("content")

        responses = [
            make_response(tool_calls=[make_tool_call("read_file", {"path": "test.txt"}, "tc_1")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        await engine.run("Read and finish")

        events = run_log.read_events()
        event_types = [e["event"] for e in events]

        assert "tool_call" in event_types
        assert "tool_result" in event_types


class TestStateTransitions:
    """Tests for state machine transitions."""

    @pytest.mark.asyncio
    async def test_state_ends_at_done(self, temp_workspace, run_log, policy):
        """Test that engine ends in DONE state on success."""
        responses = [
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_1")])
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        await engine.run("Simple task")

        assert engine.state == EngineState.DONE


    @pytest.mark.asyncio
    async def test_state_ends_at_error(self, temp_workspace, run_log, policy):
        """Test that engine ends in ERROR state on budget exceeded."""
        # Use different files to avoid loop detection
        for i in range(10):
            (temp_workspace / f"f{i}.txt").write_text(f"c{i}")

        responses = [
            make_response(tool_calls=[make_tool_call("list_dir", {"path": "."}, f"tc_{i}")])
            for i in range(5)
        ]

        provider = MockProvider(responses)
        budget = BudgetConfig(max_steps=2)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        await engine.run("Do many things")

        assert engine.state == EngineState.ERROR


    @pytest.mark.asyncio
    async def test_state_ends_at_needs_input(self, temp_workspace, run_log, policy):
        """Test that engine ends in NEEDS_INPUT state."""
        responses = [
            make_response(tool_calls=[make_tool_call("need_input", {"question": "What next?"}, "tc_1")])
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        await engine.run("Ask for input")

        assert engine.state == EngineState.NEEDS_INPUT


class TestPolicyIntegration:
    """Tests for policy engine integration."""

    @pytest.mark.asyncio
    async def test_dangerous_command_denied_in_normal_mode(self, temp_workspace, run_log):
        """Dangerous commands should be denied without confirmation callback."""
        policy = PolicyEngine(mode=Mode.NORMAL, interactive=False)

        responses = [
            make_response(
                tool_calls=[make_tool_call("run_cmd", {"cmd": ["rm", "-rf", "/"]}, "tc_1")]
            ),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]),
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
        # Command should have been denied
        last_messages = provider.messages_received[-1]
        tool_messages = [m for m in last_messages if m.role == "tool"]
        assert any("denied" in (m.content or "").lower() for m in tool_messages)


    @pytest.mark.asyncio
    async def test_confirmation_callback_allows(self, temp_workspace, run_log):
        """Test that confirmation callback can allow operations."""
        policy = PolicyEngine(mode=Mode.SAFE, interactive=True)

        responses = [
            make_response(
                tool_calls=[make_tool_call("write_file", {"path": "test.txt", "content": "hi"}, "tc_1")]
            ),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        # Confirmation callback that always allows
        async def always_allow(tool: str, message: str) -> bool:
            return True

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            confirmation_callback=always_allow,
        )

        exit_code = await engine.run("Write a file")

        assert exit_code == ExitCode.SUCCESS
        assert (temp_workspace / "test.txt").exists()


    @pytest.mark.asyncio
    async def test_confirmation_callback_denies(self, temp_workspace, run_log):
        """Test that confirmation callback can deny operations."""
        policy = PolicyEngine(mode=Mode.SAFE, interactive=True)

        responses = [
            make_response(
                tool_calls=[make_tool_call("write_file", {"path": "test.txt", "content": "hi"}, "tc_1")]
            ),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        # Confirmation callback that always denies
        async def always_deny(tool: str, message: str) -> bool:
            return False

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            confirmation_callback=always_deny,
        )

        exit_code = await engine.run("Write a file")

        assert exit_code == ExitCode.SUCCESS
        assert not (temp_workspace / "test.txt").exists()


class TestDeleteFileTool:
    """Tests for delete_file tool."""

    @pytest.mark.asyncio
    async def test_delete_file_tool(self, temp_workspace, run_log, policy):
        """Test delete_file tool execution."""
        (temp_workspace / "to_delete.txt").write_text("delete me")

        responses = [
            make_response(tool_calls=[make_tool_call("delete_file", {"path": "to_delete.txt"}, "tc_1")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Deleted"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Delete the file")

        assert exit_code == ExitCode.SUCCESS
        assert not (temp_workspace / "to_delete.txt").exists()


class TestApplyPatchTool:
    """Tests for apply_patch tool."""

    @pytest.mark.asyncio
    async def test_apply_patch_tool(self, temp_workspace, run_log, policy):
        """Test apply_patch tool execution."""
        (temp_workspace / "patch_me.txt").write_text("line1\nline2\nline3\n")

        patch = """@@ -1,3 +1,3 @@
 line1
-line2
+line2_modified
 line3
"""

        responses = [
            make_response(
                tool_calls=[make_tool_call("apply_patch", {"path": "patch_me.txt", "patch": patch}, "tc_1")]
            ),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Patched"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Patch the file")

        assert exit_code == ExitCode.SUCCESS
        content = (temp_workspace / "patch_me.txt").read_text()
        assert "line2_modified" in content
