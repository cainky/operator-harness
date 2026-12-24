"""Integration tests for context compaction in AgentEngine."""

from __future__ import annotations

import pytest

from operator_core.engine import (
    AgentEngine,
    BudgetConfig,
    ExitCode,
)
from tests.scripted import MockProvider, make_response, make_tool_call, read_events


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
            max_context_tokens=2000,  # Includes tool schemas and forces compaction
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
        budget = BudgetConfig(max_context_tokens=2000, max_steps=20)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        await engine.run("Read files")

        events = read_events(run_log)
        compaction_events = [e for e in events if e["event"] == "compaction"]

        assert engine.stats.compactions > 0
        assert compaction_events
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
        budget = BudgetConfig(max_context_tokens=2000, max_steps=20)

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
        budget = BudgetConfig(max_context_tokens=2000, max_steps=20)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            budget=budget,
        )

        await engine.run("Read data files")

        assert engine.stats.compactions > 0
        msgs = next(msgs for msgs in provider.messages_received
                    if any("RUNNING SUMMARY" in (m.content or "") for m in msgs))
        assert msgs[0].role == "system"
        assert msgs[1].role == "user"
        assert msgs[1].content == "Read data files"
        assert "RUNNING SUMMARY" in (msgs[2].content or "")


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
        from operator_core.engine.compaction import FileStatus, RunningSummary

        (temp_workspace / "out.txt").write_text("previous")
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
        assert engine._workspace_index.files["out.txt"].status == FileStatus.WRITTEN
        summary = RunningSummary.render(engine._workspace_index, "task", 2)
        assert "out.txt [written" in summary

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
    async def test_emergency_compaction_keeps_latest_command_diagnostic(self, temp_workspace, run_log, policy):
        from operator_core.engine.context import estimate_tool_schemas_tokens
        from operator_core.tools.command import CmdResult

        class Runner:
            def run_cmd(self, **kwargs):
                return CmdResult(success=False, exit_code=1, error_code="COMMAND_FAILED",
                                 error_message="Command exited with code 1", stderr="unique diagnostic")

            def close(self):
                return True

        provider = MockProvider([
            make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": ["pytest", "x" * 8000]}, "a")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
        ])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=policy, runner=Runner())
        engine.budget.max_context_tokens = estimate_tool_schemas_tokens(engine._get_tool_schemas()) + 1000
        engine.budget.max_output_tokens = 128
        assert await engine.run("task") == ExitCode.SUCCESS
        messages = provider.messages_received[1]
        assert any(message.role == "tool" and message.tool_call_id == "a"
                   and "unique diagnostic" in (message.content or "") for message in messages)
        call = next(call for message in messages for call in (message.tool_calls or []) if call.id == "a")
        assert engine._tool_validators[call.name].is_valid(call.arguments)

    @pytest.mark.asyncio
    async def test_large_workspace_index_does_not_end_run_prematurely(self, temp_workspace, run_log, policy):
        from operator_core.engine.context import estimate_tool_schemas_tokens

        responses = []
        for step in range(24):
            name = f"{step:02}-" + "x" * 100 + ".txt"
            (temp_workspace / name).write_text("a" * 500)
            responses.append(make_response(tool_calls=[make_tool_call("read_file", {"path": name}, f"r{step}")]))
        responses.append(make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "end")]))
        engine = AgentEngine(provider=MockProvider(responses), workspace=temp_workspace, run_log=run_log, policy=policy)
        engine.budget.max_context_tokens = estimate_tool_schemas_tokens(engine._get_tool_schemas()) + 800

        assert await engine.run("read the files") == ExitCode.SUCCESS
        assert any("reduced_summary" in event.get("reason_codes", [])
                   for event in read_events(run_log) if event["event"] == "compaction")

    @pytest.mark.asyncio
    async def test_protocol_correction_survives_emergency_compaction(self, temp_workspace, run_log, policy):
        from operator_core.engine.context import estimate_tool_schemas_tokens

        provider = MockProvider([
            make_response(
                content="x" * 6000,
                tool_calls=[
                    make_tool_call("finish", {"message": "done"}, "a"),
                    make_tool_call("read_file", {"path": "file.txt"}, "b"),
                ],
            ),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "c")]),
        ])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
        engine.budget.max_context_tokens = estimate_tool_schemas_tokens(engine._get_tool_schemas()) + 700

        assert await engine.run("task") == ExitCode.SUCCESS
        assert engine.stats.compactions > 0
        assert any("must be the only tool call" in (message.content or "")
                   for message in provider.messages_received[1])
        assert not any(message.role == "tool" for message in provider.messages_received[1])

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
        budget = BudgetConfig(max_context_tokens=2000, max_steps=20)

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
