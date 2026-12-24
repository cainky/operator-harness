"""Tests for the agent engine: tools, budgets, state and logging."""

from __future__ import annotations

import asyncio
import json
import sys

import pytest

from operator_core.engine import (
    AgentEngine,
    BudgetConfig,
    EngineState,
    ExitCode,
)
from operator_core.engine.core import _summarize_args
from operator_core.provider import (
    FinishReason,
    Message,
    ToolCall,
)
from tests.scripted import MockProvider, make_response, make_tool_call, read_events


@pytest.mark.parametrize("value", ["automatic", "ON", "", None, True, []])
def test_engine_rejects_invalid_text_tool_fallback(temp_workspace, run_log, policy, value):
    with pytest.raises(ValueError, match="text_tool_fallback"):
        AgentEngine(provider=MockProvider(), workspace=temp_workspace, run_log=run_log,
                    policy=policy, text_tool_fallback=value)


@pytest.mark.parametrize(("mode", "calls"), [("off", 2), ("on", 1), ("auto", 1)])
@pytest.mark.asyncio
async def test_text_tool_fallback_modes_control_dispatch(temp_workspace, run_log, policy, mode, calls):
    provider = MockProvider([
        make_response(content='{"tool":"finish","arguments":{"message":"done"}}',
                      finish_reason=FinishReason.STOP),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, text_tool_fallback=mode)
    assert await engine.run("task") == ExitCode.SUCCESS
    assert provider.call_count == calls


@pytest.mark.asyncio
async def test_fallback_history_serializes_executed_arguments(temp_workspace, run_log, policy):
    from operator_core.provider.anthropic import AnthropicProvider
    from operator_core.provider.openai_compat import OpenAICompatProvider

    (temp_workspace / "note.txt").write_text("hello", encoding="utf-8")
    provider = MockProvider([
        make_response(content='{"tool":"read_file","arguments":{"path":"note.txt"}}',
                      finish_reason=FinishReason.STOP),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, text_tool_fallback="on")
    assert await engine.run("read the note") == ExitCode.SUCCESS
    messages = provider.messages_received[1]
    assistant = next(m for m in messages if m.tool_calls)
    wire = OpenAICompatProvider()._serialize_message(assistant)
    assert json.loads(wire["tool_calls"][0]["function"]["arguments"]) == {"path": "note.txt"}
    _, converted = AnthropicProvider(api_key="test")._convert_messages(messages)
    use = next(block for m in converted if isinstance(m["content"], list)
               for block in m["content"] if block.get("type") == "tool_use")
    assert use["input"] == {"path": "note.txt"}
    assert any(m.role == "tool" and "hello" in (m.content or "") for m in messages)


@pytest.mark.parametrize("value", ["NaN", '"\\ud800"', "9" * 5000])
@pytest.mark.asyncio
async def test_invalid_fallback_arguments_request_retry(temp_workspace, run_log, policy, value):
    provider = MockProvider([
        make_response(content='{"tool":"read_file","arguments":{"path":' + value + '}}',
                      finish_reason=FinishReason.STOP),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, text_tool_fallback="on")
    assert await engine.run("task") == ExitCode.SUCCESS
    assert "NOT run because its JSON is invalid" in provider.messages_received[1][-1].content
    assert not any(message.role == "tool" for message in provider.messages_received[1])


@pytest.mark.asyncio
async def test_tool_argument_log_redacts_and_bounds_object_keys(temp_workspace, run_log, policy):
    secret_key = "AKIAIOSFODNN7EXAMPLE"
    secret_value = "examplecredential1234567890"
    args = {"api_key": secret_value, secret_key: "value",
            "nested": {secret_key: "value", "client_secret": secret_value}}
    args.update({f"extra_{i}": i for i in range(50)})
    args["path"] = "."
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("list_dir", args, "a")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
    assert await engine.run("list the directory") == ExitCode.SUCCESS
    log_text = (run_log.run_dir / "run.jsonl").read_text(encoding="utf-8")
    assert secret_key not in log_text and secret_value not in log_text
    event = next(event for event in map(json.loads, log_text.splitlines())
                 if event["event"] == "tool_call" and event["tool"] == "list_dir")
    assert event["args_summary"]["path"] == "."
    assert len(event["args_summary"]) <= 20


def test_redacted_argument_keys_remain_distinct():
    summary = _summarize_args({"AKIAIOSFODNN7EXAMPLE": "first", "ASIA1234567890ABCDEF": "second",
                               "path": "note.txt"})
    assert len(summary) == 3
    assert set(summary.values()) == {"first", "second", "note.txt"}
    assert summary["path"] == "note.txt"


@pytest.mark.parametrize("secret_id", ["ghp_" + "A" * 36, "x" * 5000])
@pytest.mark.asyncio
async def test_tool_metadata_does_not_leak_recognized_credentials(temp_workspace, run_log, policy, secret_id):
    from operator_core.report import generate_report

    secret_name = "sk-" + "B" * 32
    (temp_workspace / "note.txt").write_text("hello", encoding="utf-8")
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("read_file", {"path": "note.txt"}, secret_id)]),
        make_response(tool_calls=[make_tool_call(secret_name, {}, "unknown")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "end")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    log_text = (run_log.run_dir / "run.jsonl").read_text(encoding="utf-8")
    assert secret_id not in log_text and secret_name not in log_text
    events = list(map(json.loads, log_text.splitlines()))
    call = next(event for event in events if event["event"] == "tool_call" and event["tool"] == "read_file")
    result = next(event for event in events if event["event"] == "tool_result" and event["tool"] == "read_file")
    assert call["tool_call_id"] == result["tool_call_id"] != secret_id
    report = generate_report(run_log.run_dir)
    assert any(file.path == "note.txt" for file in report.files)
    assert secret_name not in str(report.failures)


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.asyncio
async def test_repeated_tool_ids_are_unique_across_history(temp_workspace, run_log, policy, fallback):
    from operator_core.provider.anthropic import AnthropicProvider
    from operator_core.provider.openai_compat import OpenAICompatProvider

    (temp_workspace / "note.txt").write_text("hello", encoding="utf-8")
    def read():
        if fallback:
            return make_response(content='{"tool":"read_file","arguments":{"path":"note.txt"}}',
                                 finish_reason=FinishReason.STOP)
        return make_response(tool_calls=[make_tool_call("read_file", {"path": "note.txt"}, "reused")])

    provider = MockProvider([read(), read(), make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "end")])])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, text_tool_fallback="on")
    assert await engine.run("read twice") == ExitCode.SUCCESS
    _, wire = AnthropicProvider(api_key="test")._convert_messages(provider.messages_received[2])
    blocks = [block for m in wire if isinstance(m["content"], list) for block in m["content"]]
    calls = [block["id"] for block in blocks if block["type"] == "tool_use"]
    results = [block["tool_use_id"] for block in blocks if block["type"] == "tool_result"]
    assert len(calls) == len(set(calls)) == 2
    assert results == calls
    openai = [OpenAICompatProvider()._serialize_message(m) for m in provider.messages_received[2]]
    assert [call["id"] for m in openai for call in m.get("tool_calls", [])] == calls
    assert [m["tool_call_id"] for m in openai if m["role"] == "tool"] == calls


@pytest.mark.asyncio
async def test_reassigned_tool_id_does_not_collide_with_another_call_in_batch(temp_workspace, run_log, policy):
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("list_dir", {"path": "."}, "reused")]),
        make_response(tool_calls=[make_tool_call("list_dir", {"path": "."}, "reused"),
                                  make_tool_call("list_dir", {"path": "."}, "operator_2_0")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "end")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    messages = provider.messages_received[2]
    calls = [call.id for message in messages for call in (message.tool_calls or [])]
    results = [message.tool_call_id for message in messages if message.role == "tool"]
    assert len(calls) == len(set(calls)) == 3
    assert results == calls


@pytest.mark.asyncio
async def test_engine_revalidates_changed_text_tool_fallback_before_run(temp_workspace, run_log, policy):
    provider = MockProvider()
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
    engine.text_tool_fallback = "automatic"
    with pytest.raises(ValueError, match="text_tool_fallback"):
        await engine.run("task")
    assert provider.call_count == 0


def test_cadence_compacts_below_threshold(temp_workspace, run_log, policy):
    engine = AgentEngine(provider=MockProvider(), workspace=temp_workspace,
                         run_log=run_log, policy=policy)
    engine._messages = [Message(role="system", content="instructions"),
                        Message(role="user", content="task"),
                        Message(role="assistant", content="working")]
    engine._objective = "task"
    engine._step_id = engine.budget.compaction_cadence
    engine._workspace_index.record_read("file.txt", None, 1)

    assert not engine._maybe_compact()
    assert any("RUNNING SUMMARY" in (message.content or "") for message in engine._messages)
    assert not engine._workspace_index.dirty
    assert engine._stats.compactions == 1


def test_cadence_keeps_fitting_context_when_summary_is_too_large(
    temp_workspace, run_log, policy
):
    engine = AgentEngine(provider=MockProvider(), workspace=temp_workspace,
                         run_log=run_log, policy=policy,
                         budget=BudgetConfig(max_context_tokens=100, compaction_cadence=5))
    messages = [Message(role="system", content="instructions"),
                Message(role="user", content="task")]
    engine._messages = messages.copy()
    engine._step_id = 5
    engine._workspace_index.record_read("x" * 1000, None, 1)

    assert not engine._maybe_compact()
    assert engine._messages == messages
    assert engine._workspace_index.dirty
    assert engine._stats.compactions == 0
    assert engine._last_compaction_step == 5


@pytest.mark.asyncio
async def test_read_and_patch_share_line_numbers_for_unicode_separators(temp_workspace, run_log, policy):
    target = temp_workspace / "file.txt"
    target.write_bytes("a\u2028b\nsecond\n".encode())
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("read_file", {
            "path": "file.txt", "start_line": 2, "max_lines": 1
        }, "read")]),
        make_response(tool_calls=[make_tool_call("apply_patch", {
            "path": "file.txt", "patch": "@@ -2 +2 @@\n-second\n+changed\n"
        }, "patch")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "finish")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.SUCCESS
    assert "second" in provider.messages_received[1][-1].content
    assert target.read_bytes() == "a\u2028b\nchanged\n".encode()


async def test_invalid_patch_is_reported_without_changing_file(temp_workspace, run_log, policy):
    target = temp_workspace / "file.txt"
    target.write_bytes(b"a\nb\n")
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("apply_patch", {
            "path": "file.txt", "patch": "@@ -1,2 +1,2 @@\n-a\n+x\n"
        }, "patch")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "finish")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.SUCCESS
    assert target.read_bytes() == b"a\nb\n"
    assert "PATCH_FAILED" in provider.messages_received[1][-1].content


@pytest.mark.asyncio
async def test_missing_write_content_cannot_empty_existing_file(temp_workspace, run_log, policy):
    target = temp_workspace / "important.txt"
    target.write_text("keep me", encoding="utf-8")
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("write_file", {"path": "important.txt"}, "bad")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "finish")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.SUCCESS
    assert target.read_text(encoding="utf-8") == "keep me"
    assert "INVALID_ARGS" in provider.messages_received[1][-1].content
    assert engine.stats.total_failures == 1


@pytest.mark.asyncio
async def test_explicit_empty_write_content_is_allowed(temp_workspace, run_log, policy):
    target = temp_workspace / "empty.txt"
    target.write_text("old", encoding="utf-8")
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("write_file", {"path": "empty.txt", "content": ""})]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "finish")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.SUCCESS
    assert target.read_text(encoding="utf-8") == ""


@pytest.mark.asyncio
async def test_total_failure_budget_stops_remaining_batch(temp_workspace, run_log, policy):
    provider = MockProvider([make_response(tool_calls=[
        make_tool_call("read_file", {"path": "missing.txt"}, "read"),
        make_tool_call("write_file", {"path": "unexpected.txt", "content": "no"}, "write"),
    ])])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, budget=BudgetConfig(max_total_failures=1))

    assert await engine.run("task") == ExitCode.BUDGET_EXCEEDED
    assert engine._budget_reason == "max_total_failures"
    assert engine.stats.total_failures == 1
    assert engine.stats.tool_calls == 1
    assert not (temp_workspace / "unexpected.txt").exists()


@pytest.mark.asyncio
async def test_repeated_oversized_batches_do_not_trigger_loop_detection(temp_workspace, run_log, policy):
    batch = [make_tool_call("write_file", {"path": f"{i}.txt", "content": "no"}, f"c{i}")
             for i in range(2)]
    provider = MockProvider([
        make_response(tool_calls=batch) for _ in range(3)
    ] + [make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "final")])])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, budget=BudgetConfig(max_tool_calls_per_step=1,
                                                           max_protocol_violations=4))

    assert await engine.run("task") == ExitCode.SUCCESS
    assert engine.stats.protocol_violations == 3
    assert not list(temp_workspace.iterdir())


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_engine_output_budget_requires_a_positive_integer(value):
    with pytest.raises(ValueError, match="max_output_tokens"):
        BudgetConfig(max_output_tokens=value)


@pytest.mark.parametrize("field", [
    "max_steps", "max_tool_calls", "max_consecutive_failures", "max_total_failures",
    "max_tool_calls_per_step", "max_protocol_violations", "compaction_cadence",
])
@pytest.mark.parametrize("value", [-1, True, 1.5, float("nan"), float("inf")])
def test_engine_count_budgets_require_nonnegative_integers(field, value):
    with pytest.raises(ValueError, match=field):
        BudgetConfig(**{field: value})


@pytest.mark.parametrize("value", [-1, True, float("nan"), float("inf"), "1"])
def test_engine_duration_budget_requires_finite_nonnegative_number(value):
    with pytest.raises(ValueError, match="max_wall_time_s"):
        BudgetConfig(max_wall_time_s=value)


@pytest.mark.parametrize("value", [0, -1, True, 1.5, float("nan")])
def test_engine_context_budget_requires_positive_integer(value):
    with pytest.raises(ValueError, match="max_context_tokens"):
        BudgetConfig(max_context_tokens=value)


def test_engine_budget_accepts_zero_limits_and_fractional_wall_time():
    budget = BudgetConfig(max_steps=0, max_tool_calls=0, compaction_cadence=0,
                          max_wall_time_s=0.25)
    assert budget.max_steps == 0 and budget.max_wall_time_s == 0.25


@pytest.mark.asyncio
async def test_engine_rejects_budget_corrupted_before_run(temp_workspace, run_log, policy):
    provider = MockProvider()
    budget = BudgetConfig()
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, budget=budget)
    budget.max_steps = float("nan")
    with pytest.raises(ValueError, match="max_steps"):
        await engine.run("task")
    assert provider.call_count == 0
    budget.max_steps = 2
    with pytest.raises(RuntimeError, match="only one run"):
        await engine.run("task")


@pytest.mark.asyncio
async def test_engine_preserves_explicit_falsy_budget(temp_workspace, run_log, policy):
    class FalsyBudget(BudgetConfig):
        def __bool__(self):
            return False

    budget = FalsyBudget(max_steps=0)
    provider = MockProvider()
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, budget=budget)
    assert engine.budget is budget
    assert await engine.run("task") == ExitCode.BUDGET_EXCEEDED
    assert provider.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["id", "name", "arguments", "arguments_raw", "arguments_error"])
async def test_unreadable_tool_call_field_ends_run_cleanly(temp_workspace, run_log, policy, field):
    class BrokenCall(ToolCall):
        def __getattribute__(self, name):
            if name == field:
                raise RuntimeError("unreadable call")
            return super().__getattribute__(name)

    call = BrokenCall(id="1", name="finish", arguments={"message": "done"}, arguments_raw="{}")
    engine = AgentEngine(provider=MockProvider([make_response(tool_calls=[call])]),
                         workspace=temp_workspace, run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.ERROR
    assert engine.stats.tool_calls == 0
    events = read_events(run_log)
    assert any(event.get("error_type") == "invalid_provider_response" for event in events)
    assert events[-1]["event"] == "run_end"


@pytest.mark.parametrize("name,field", [
    ("finish", "message"), ("need_input", "question"), ("abort", "reason"),
])
@pytest.mark.parametrize("value", [42, None, []])
@pytest.mark.asyncio
async def test_stop_tool_rejects_non_string_payload(temp_workspace, run_log, policy, name, field, value):
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call(name, {field: value}, "bad")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "good")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    assert engine.stats.total_failures == 1
    assert "INVALID_ARGS" in provider.messages_received[1][-1].content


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
        assert provider.messages_received[1][-2].tool_calls is None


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
        assert provider.messages_received[1][-2].tool_calls is None


class TestToolExecution:
    """Tests for tool execution."""

    @pytest.mark.asyncio
    async def test_list_dir_denies_ignored_directory(self, temp_workspace, run_log, policy):
        (temp_workspace / ".operatorignore").write_text("/vault\n")
        (temp_workspace / "vault").mkdir()
        (temp_workspace / "vault" / "private-name.txt").write_text("private")
        provider = MockProvider([
            make_response(tool_calls=[make_tool_call("list_dir", {"path": "vault"})]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)

        assert await engine.run("List vault") == ExitCode.SUCCESS
        messages = [m.content or "" for m in provider.messages_received[-1] if m.role == "tool"]
        assert any("SENSITIVE_PATH_DENIED" in message for message in messages)
        assert all("private-name.txt" not in message for message in messages)

    @pytest.mark.asyncio
    async def test_invalid_read_range_is_rejected_before_file_access(self, temp_workspace, run_log, policy, monkeypatch):
        (temp_workspace / "hello.txt").write_text("private content")
        calls = []
        monkeypatch.setattr("operator_core.engine.core.read_file", lambda *args, **kwargs: calls.append(args))
        provider = MockProvider([
            make_response(tool_calls=[make_tool_call("read_file", {"path": "hello.txt", "max_lines": -1})]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)

        assert await engine.run("Read hello.txt") == ExitCode.SUCCESS
        assert not calls
        tool_messages = [m.content or "" for m in provider.messages_received[-1] if m.role == "tool"]
        assert any("INVALID_ARGS" in message for message in tool_messages)
        assert all("private content" not in message for message in tool_messages)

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

        events = read_events(run_log)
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

        events = read_events(run_log)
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
