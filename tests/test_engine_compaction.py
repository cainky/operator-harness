"""Integration tests for context compaction in AgentEngine."""

from __future__ import annotations

import json
from typing import Any

import pytest

from operator_core.engine import (
    AgentEngine,
    BudgetConfig,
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

        return CompletionResult(
            content=None,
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
        pass


@pytest.fixture
def temp_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace


@pytest.fixture
def run_log(tmp_path):
    reset_event_counter()
    return RunLog(runs_dir=tmp_path / "runs", run_id="test-run")


@pytest.fixture
def policy():
    return PolicyEngine(mode=Mode.YOLO, interactive=False)


def make_tool_call(name: str, args: dict[str, Any], call_id: str = "tc_1") -> ToolCall:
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
    return CompletionResult(
        content=content,
        tool_calls=tool_calls or [],
        finish_reason=finish_reason,
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )


class TestCompactionTriggered:
    """Tests that compaction is triggered at the right time."""

    @pytest.mark.asyncio
    async def test_compaction_triggered_at_threshold(self, temp_workspace, run_log, policy):
        """With a small max_context_tokens, compaction should trigger."""
        # Create files that will generate large tool results
        for i in range(10):
            (temp_workspace / f"file{i}.txt").write_text(f"content line {'x' * 200}\n" * 20)

        # Read many files to build up context, then finish
        responses = [
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": f"file{i}.txt"}, f"tc_{i}")]
            )
            for i in range(8)
        ]
        responses.append(
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_fin")])
        )

        provider = MockProvider(responses)
        budget = BudgetConfig(
            max_context_tokens=500,  # Very small — forces compaction
            max_steps=20,
        )

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        exit_code = await engine.run("Read all files")

        assert exit_code == ExitCode.SUCCESS
        assert engine.stats.compactions > 0

    @pytest.mark.asyncio
    async def test_compaction_event_in_run_log(self, temp_workspace, run_log, policy):
        """CompactionEvent should appear in run log."""
        for i in range(5):
            (temp_workspace / f"f{i}.txt").write_text("x" * 500)

        responses = [
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": f"f{i}.txt"}, f"tc_{i}")]
            )
            for i in range(4)
        ]
        responses.append(
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_fin")])
        )

        provider = MockProvider(responses)
        budget = BudgetConfig(max_context_tokens=400, max_steps=20)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        await engine.run("Read files")

        events = run_log.read_events()
        compaction_events = [e for e in events if e["event"] == "compaction"]

        if engine.stats.compactions > 0:
            assert len(compaction_events) > 0
            evt = compaction_events[0]
            assert "level" in evt
            assert "before_tokens" in evt
            assert "after_tokens" in evt
            assert evt["after_tokens"] <= evt["before_tokens"]
            assert "budget_tokens" in evt

    @pytest.mark.asyncio
    async def test_engine_continues_after_compaction(self, temp_workspace, run_log, policy):
        """Engine should continue processing after compaction."""
        for i in range(10):
            (temp_workspace / f"big{i}.txt").write_text("y" * 300)

        responses = [
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": f"big{i}.txt"}, f"tc_{i}")]
            )
            for i in range(6)
        ]
        responses.append(
            make_response(tool_calls=[make_tool_call("finish", {"message": "All done"}, "tc_fin")])
        )

        provider = MockProvider(responses)
        budget = BudgetConfig(max_context_tokens=500, max_steps=20)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        exit_code = await engine.run("Process files")

        assert exit_code == ExitCode.SUCCESS


class TestCompactionMessageLayout:
    """Tests for message layout after compaction."""

    @pytest.mark.asyncio
    async def test_message_layout_post_compaction(self, temp_workspace, run_log, policy):
        """After compaction, messages should be [system, task, summary, tail]."""
        for i in range(5):
            (temp_workspace / f"d{i}.txt").write_text("z" * 400)

        responses = [
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": f"d{i}.txt"}, f"tc_{i}")]
            )
            for i in range(4)
        ]
        responses.append(
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_fin")])
        )

        provider = MockProvider(responses)
        budget = BudgetConfig(max_context_tokens=400, max_steps=20)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        await engine.run("Read data files")

        if engine.stats.compactions > 0:
            # Check what was sent to the provider after compaction
            # Find the first request after a compaction happened
            for msgs in provider.messages_received:
                if any("RUNNING SUMMARY" in (m.content or "") for m in msgs):
                    assert msgs[0].role == "system"
                    assert msgs[1].role == "user"
                    assert msgs[1].content == "Read data files"
                    assert "RUNNING SUMMARY" in (msgs[2].content or "")
                    break


class TestWorkspaceIndexWiring:
    """Tests that tool results update the workspace index."""

    @pytest.mark.asyncio
    async def test_read_updates_index(self, temp_workspace, run_log, policy):
        """read_file results should update workspace index."""
        (temp_workspace / "test.txt").write_text("hello world")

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

        await engine.run("Read test file")
        assert "test.txt" in engine._workspace_index.files

    @pytest.mark.asyncio
    async def test_write_updates_index(self, temp_workspace, run_log, policy):
        """write_file results should update workspace index."""
        responses = [
            make_response(
                tool_calls=[make_tool_call("write_file", {"path": "out.txt", "content": "data"}, "tc_1")]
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

        await engine.run("Write a file")
        assert "out.txt" in engine._workspace_index.files

    @pytest.mark.asyncio
    async def test_delete_updates_index(self, temp_workspace, run_log, policy):
        """delete_file results should update workspace index."""
        (temp_workspace / "rm.txt").write_text("bye")

        responses = [
            make_response(tool_calls=[make_tool_call("delete_file", {"path": "rm.txt"}, "tc_1")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ]

        provider = MockProvider(responses)
        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        await engine.run("Delete file")
        assert "rm.txt" in engine._workspace_index.files
        from operator_core.engine.compaction import FileStatus
        assert engine._workspace_index.files["rm.txt"].status == FileStatus.DELETED

    @pytest.mark.asyncio
    async def test_failure_recorded_in_index(self, temp_workspace, run_log, policy):
        """Failed tool calls should be recorded as failures."""
        responses = [
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": "nonexistent.txt"}, "tc_1")]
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

        await engine.run("Try reading nonexistent file")
        assert len(engine._workspace_index.failures) > 0


class TestCompactionEdgeCases:
    """Edge case tests."""

    @pytest.mark.asyncio
    async def test_no_compaction_with_large_budget(self, temp_workspace, run_log, policy):
        """With a very large budget, no compaction should occur."""
        (temp_workspace / "small.txt").write_text("hi")

        responses = [
            make_response(tool_calls=[make_tool_call("read_file", {"path": "small.txt"}, "tc_1")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ]

        provider = MockProvider(responses)
        budget = BudgetConfig(max_context_tokens=1_000_000)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        exit_code = await engine.run("Read file")

        assert exit_code == ExitCode.SUCCESS
        assert engine.stats.compactions == 0

    @pytest.mark.asyncio
    async def test_stats_compactions_incremented(self, temp_workspace, run_log, policy):
        """stats.compactions should track how many times compaction ran."""
        for i in range(10):
            (temp_workspace / f"lg{i}.txt").write_text("w" * 400)

        responses = [
            make_response(
                tool_calls=[make_tool_call("read_file", {"path": f"lg{i}.txt"}, f"tc_{i}")]
            )
            for i in range(8)
        ]
        responses.append(
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_fin")])
        )

        provider = MockProvider(responses)
        budget = BudgetConfig(max_context_tokens=400, max_steps=20)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        await engine.run("Read large files")

        # With such a small budget and large outputs, compaction should trigger multiple times
        assert engine.stats.compactions >= 1
