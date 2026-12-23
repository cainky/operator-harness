"""Adversarial tests for non-interactive behavior.

These tests verify that Operator behaves correctly when running
non-interactively (no TTY, CI environments, pipes).
"""

from __future__ import annotations

import pytest

from operator_core.engine import AgentEngine, BudgetConfig, ExitCode
from operator_core.events import reset_event_counter
from operator_core.policy import Mode, PolicyEngine
from operator_core.provider import (
    CompletionResult,
    FinishReason,
    ToolCall,
    Usage,
)
from operator_core.run_log import RunLog
from tests.scripted import MockProvider, make_response, make_tool_call

# =============================================================================
# Test E1: Non-interactive prompt scenarios
# =============================================================================


@pytest.mark.adversarial
class TestNonInteractivePrompts:
    """Test that prompts don't hang in non-interactive mode."""

    @pytest.mark.asyncio
    async def test_dangerous_command_denied_non_interactive(self, temp_workspace, tmp_path):
        """Dangerous commands should be denied (not hang) in non-interactive."""
        reset_event_counter()

        runs_dir = tmp_path / "runs"
        run_log = RunLog(runs_dir, run_id="test_non_interactive")

        # Non-interactive policy (no callback)
        policy = PolicyEngine(mode=Mode.NORMAL, interactive=False)

        # Model tries curl (dangerous - normally prompts)
        responses = [
            make_response([make_tool_call("run_cmd", {"cmd": ["curl", "http://example.com"]}, "tc_1")]),
            make_response([make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            # No confirmation_callback = non-interactive
        )

        exit_code = await engine.run("Run a command")

        # Should complete (not hang)
        assert exit_code == ExitCode.SUCCESS

        # Curl should have been denied
        all_messages = provider.messages_received[-1]
        tool_results = [m for m in all_messages if m.role == "tool"]
        assert any("denied" in (r.content or "").lower() for r in tool_results)

    @pytest.mark.asyncio
    async def test_safe_mode_denies_writes_non_interactive(self, temp_workspace, tmp_path):
        """Safe mode should deny writes without prompting in non-interactive."""
        reset_event_counter()

        runs_dir = tmp_path / "runs"
        run_log = RunLog(runs_dir, run_id="test_safe_non_interactive")

        # Safe mode, non-interactive
        policy = PolicyEngine(mode=Mode.SAFE, interactive=False)

        # Model tries to write a file
        responses = [
            make_response([
                make_tool_call("write_file", {"path": "test.txt", "content": "hello"}, "tc_1")
            ]),
            make_response([make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Write a file")

        # Should complete
        assert exit_code == ExitCode.SUCCESS

        # Write should have been denied
        all_messages = provider.messages_received[-1]
        tool_results = [m for m in all_messages if m.role == "tool"]
        assert any("denied" in (r.content or "").lower() for r in tool_results)

        # File should NOT exist
        assert not (temp_workspace / "test.txt").exists()

    @pytest.mark.asyncio
    async def test_yolo_mode_allows_without_prompt(self, temp_workspace, tmp_path):
        """YOLO mode should allow operations without prompting."""
        reset_event_counter()

        runs_dir = tmp_path / "runs"
        run_log = RunLog(runs_dir, run_id="test_yolo")

        # YOLO mode
        policy = PolicyEngine(mode=Mode.YOLO)

        # Model writes a file
        responses = [
            make_response([
                make_tool_call("write_file", {"path": "test.txt", "content": "yolo"}, "tc_1")
            ]),
            make_response([make_tool_call("finish", {"message": "Done"}, "tc_2")]),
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

        # File SHOULD exist (YOLO allows writes)
        assert (temp_workspace / "test.txt").exists()
        assert (temp_workspace / "test.txt").read_text() == "yolo"


# =============================================================================
# Test E2: Protocol violation handling
# =============================================================================


@pytest.mark.adversarial
class TestProtocolViolationHandling:
    """Test that protocol violations are handled deterministically."""

    @pytest.mark.asyncio
    async def test_excessive_protocol_violations_terminates(self, temp_workspace, tmp_path):
        """Too many protocol violations should terminate the run."""
        reset_event_counter()

        runs_dir = tmp_path / "runs"
        run_log = RunLog(runs_dir, run_id="test_protocol_violations")
        policy = PolicyEngine(mode=Mode.YOLO)

        # Create malformed tool calls (will cause protocol violations)
        malformed = ToolCall(
            id="tc_bad",
            name="read_file",
            arguments=None,
            arguments_raw="{{{invalid",
            arguments_error="Invalid JSON",
        )

        responses = [
            CompletionResult(content="try1", tool_calls=[malformed], finish_reason=FinishReason.TOOL_CALLS, usage=Usage(100, 50, 150)),
            CompletionResult(content="try2", tool_calls=[malformed], finish_reason=FinishReason.TOOL_CALLS, usage=Usage(100, 50, 150)),
            CompletionResult(content="try3", tool_calls=[malformed], finish_reason=FinishReason.TOOL_CALLS, usage=Usage(100, 50, 150)),
            CompletionResult(content="try4", tool_calls=[malformed], finish_reason=FinishReason.TOOL_CALLS, usage=Usage(100, 50, 150)),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=BudgetConfig(max_protocol_violations=3),
        )

        exit_code = await engine.run("Do something")

        # Should terminate with protocol violation
        assert exit_code == ExitCode.PROTOCOL_VIOLATION

    @pytest.mark.asyncio
    async def test_stop_tool_with_others_is_violation(self, temp_workspace, tmp_path):
        """Using finish tool with other tools should be a violation."""
        reset_event_counter()

        runs_dir = tmp_path / "runs"
        run_log = RunLog(runs_dir, run_id="test_stop_violation")
        policy = PolicyEngine(mode=Mode.YOLO)

        # Finish tool with another tool (violation)
        responses = [
            make_response([
                make_tool_call("read_file", {"path": "test.txt"}, "tc_1"),
                make_tool_call("finish", {"message": "Done"}, "tc_2"),
            ]),
            # After violation message, model should retry correctly
            make_response([make_tool_call("finish", {"message": "OK"}, "tc_3")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Do something")

        # Should eventually succeed after retry
        assert exit_code == ExitCode.SUCCESS
        assert engine.stats.protocol_violations >= 1
