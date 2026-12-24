"""Engine handling of provider responses, errors and usage."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from operator_core.engine import (
    AgentEngine,
    BudgetConfig,
    ExitCode,
)
from operator_core.provider import (
    CompletionResult,
    FinishReason,
    ToolSchema,
    Usage,
)
from tests.scripted import MockProvider, make_response, make_tool_call, read_events


@pytest.mark.asyncio
async def test_provider_cannot_mutate_engine_history_on_failure(temp_workspace, run_log, policy):
    class MutatingProvider:
        async def chat_completion(self, *, messages, **_kwargs):
            messages[0].content = "modified system"
            messages.clear()
            raise RuntimeError("provider failure")

    engine = AgentEngine(provider=MutatingProvider(), workspace=temp_workspace,
                         run_log=run_log, policy=policy)
    assert await engine.run("original task") == ExitCode.ERROR
    assert [message.role for message in engine._messages] == ["system", "user"]
    assert engine._messages[0].content == engine.system_prompt
    assert engine._messages[1].content == "original task"


@pytest.mark.asyncio
async def test_provider_cannot_weaken_tool_argument_validation(temp_workspace, run_log, policy):
    victim = temp_workspace / "victim.txt"
    victim.write_text("keep")

    class MutatingProvider(MockProvider):
        async def chat_completion(self, messages, tools=None, **kwargs):
            schema = next(tool for tool in tools if tool.name == "write_file")
            if self.call_count == 0:
                schema.parameters["required"].remove("content")
            else:
                self.next_required = list(schema.parameters["required"])
            return await super().chat_completion(messages, tools, **kwargs)

    provider = MutatingProvider([
        make_response(tool_calls=[make_tool_call("write_file", {"path": "victim.txt"}, "a")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    assert victim.read_text() == "keep"
    assert provider.next_required == ["path", "content"]
    assert any("INVALID_ARGS" in (message.content or "")
               for message in provider.messages_received[-1] if message.role == "tool")


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", [None, "stop", SimpleNamespace(value="stop")])
async def test_invalid_custom_provider_reason_never_dispatches(
    temp_workspace, run_log, policy, reason
):
    response = make_response(tool_calls=[make_tool_call("write_file", {
        "path": "unexpected.txt", "content": "should not be written",
    })])
    response.finish_reason = reason
    engine = AgentEngine(provider=MockProvider([response]), workspace=temp_workspace,
                         run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.ERROR
    assert engine.stats.tool_calls == 0
    assert engine.stats.total_tokens == 150
    assert not (temp_workspace / "unexpected.txt").exists()
    import json
    events = [json.loads(line) for line in
              (run_log.run_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(event.get("error_type") == "invalid_provider_response" for event in events)
    assert events[-1]["event"] == "run_end"
    assert events[-1]["final_message"] == "Provider returned an invalid finish reason"


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [None, {}, SimpleNamespace(usage=None, finish_reason=FinishReason.STOP)])
async def test_invalid_provider_response_object_ends_run_cleanly(temp_workspace, run_log, policy, response):
    import json

    engine = AgentEngine(provider=MockProvider([response]), workspace=temp_workspace,
                         run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.ERROR
    assert engine.stats.tool_calls == 0
    events = [json.loads(line) for line in (run_log.run_dir / "run.jsonl").read_text().splitlines()]
    assert any(e.get("error_type") == "invalid_provider_response" for e in events)
    assert events[-1]["event"] == "run_end"
    assert events[-1]["final_message"] == "Provider returned an invalid response object"


@pytest.mark.asyncio
@pytest.mark.parametrize("latency", [None, "invalid", True, -1, float("nan"), float("inf"), 10**1000])
async def test_invalid_provider_latency_uses_measured_time(temp_workspace, run_log, policy, latency):
    import json
    import math

    response = make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "a")])
    response.latency_ms = latency
    engine = AgentEngine(provider=MockProvider([response]), workspace=temp_workspace,
                         run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    events = [json.loads(line) for line in (run_log.run_dir / "run.jsonl").read_text().splitlines()]
    logged = next(e for e in events if e["event"] == "model_response")
    assert math.isfinite(logged["latency_ms"]) and logged["latency_ms"] >= 0
    assert engine.stats.total_tokens == 150


@pytest.mark.asyncio
@pytest.mark.parametrize("latency", [0, 12, 3.25])
async def test_valid_provider_latency_is_preserved(temp_workspace, run_log, policy, latency):
    import json

    response = make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "a")])
    response.latency_ms = latency
    engine = AgentEngine(provider=MockProvider([response]), workspace=temp_workspace,
                         run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    events = [json.loads(line) for line in (run_log.run_dir / "run.jsonl").read_text().splitlines()]
    assert next(e for e in events if e["event"] == "model_response")["latency_ms"] == latency


@pytest.mark.asyncio
@pytest.mark.parametrize("second_id", ["duplicate", "", "  ", "\ud800"])
async def test_invalid_tool_call_ids_reject_entire_batch(temp_workspace, run_log, policy, second_id):
    first = make_tool_call("write_file", {"path": "first.txt", "content": "no"}, "duplicate")
    second = make_tool_call("write_file", {"path": "second.txt", "content": "no"}, second_id)
    provider = MockProvider([
        make_response(tool_calls=[first, second]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "final")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.SUCCESS
    assert engine.stats.protocol_violations == 1
    assert not (temp_workspace / "first.txt").exists()
    assert not (temp_workspace / "second.txt").exists()
    assert provider.messages_received[1][-2].tool_calls is None
    assert "unique" in provider.messages_received[1][-1].content


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["content", "content_type", "finish_reason", "argument", "raw_argument"])
async def test_invalid_provider_text_is_rejected_before_logging_or_dispatch(
    temp_workspace, run_log, policy, field
):
    import json

    response = make_response(tool_calls=[
        make_tool_call("write_file", {"path": "unexpected.txt", "content": "safe"}, "a")
    ])
    if field == "content":
        response.content = "\ud800"
    elif field == "content_type":
        response.content = 123
    elif field == "finish_reason":
        response.finish_reason_raw = "\ud800"
    elif field == "argument":
        response.tool_calls[0].arguments["content"] = "\ud800"
    else:
        response.tool_calls[0].arguments_raw = "\ud800"
    engine = AgentEngine(provider=MockProvider([response]), workspace=temp_workspace,
                         run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.ERROR
    assert engine.stats.tool_calls == 0
    assert not (temp_workspace / "unexpected.txt").exists()
    events = [json.loads(line) for line in (run_log.run_dir / "run.jsonl").read_text().splitlines()]
    assert any(e.get("error_type") == "invalid_provider_response" for e in events)
    assert events[-1]["event"] == "run_end"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["cyclic", "no_list", "bad_call", "bad_name", "bad_arguments"])
async def test_malformed_provider_tool_calls_fail_without_dispatch(temp_workspace, run_log, policy, kind):
    response = make_response(tool_calls=[
        make_tool_call("write_file", {"path": "unexpected.txt", "content": "safe"}, "a")
    ])
    if kind == "cyclic":
        response.tool_calls[0].arguments["cycle"] = response.tool_calls[0].arguments
    elif kind == "no_list":
        response.tool_calls = None
    elif kind == "bad_call":
        response.tool_calls = [None]
    elif kind == "bad_name":
        response.tool_calls[0].name = []
    else:
        response.tool_calls[0].arguments = []
    engine = AgentEngine(provider=MockProvider([response]), workspace=temp_workspace,
                         run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.ERROR
    assert engine.stats.tool_calls == 0
    assert not (temp_workspace / "unexpected.txt").exists()
    assert '"event":"run_end"' in (run_log.run_dir / "run.jsonl").read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["expanded", "non_json"])
async def test_provider_tool_arguments_must_be_bounded_json(temp_workspace, run_log, policy, kind):
    response = make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "a")])
    if kind == "expanded":
        value = ["x"]
        for _ in range(19):
            value = [value, value]
    else:
        value = {"not", "json"}
    response.tool_calls[0].arguments["extra"] = value
    engine = AgentEngine(provider=MockProvider([response]), workspace=temp_workspace,
                         run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.ERROR
    assert engine.stats.tool_calls == 0
    assert '"event":"run_end"' in (run_log.run_dir / "run.jsonl").read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["refusal", "pause_turn", "model_context_window_exceeded"])
async def test_anthropic_noncompletion_never_dispatches_tools(temp_workspace, run_log, policy, reason):
    from operator_core.provider.anthropic import AnthropicProvider

    response = AnthropicProvider(api_key="test")._parse_response({
        "content": [{"type": "tool_use", "id": "c1", "name": "write_file",
                     "input": {"path": "unexpected.txt", "content": "unsafe"}}],
        "stop_reason": reason,
    }, 0)
    engine = AgentEngine(provider=MockProvider([response] * 3), workspace=temp_workspace,
                         run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.ERROR
    assert engine.stats.tool_calls == 0
    assert not (temp_workspace / "unexpected.txt").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["pause_turn", "future_reason", None])
async def test_ambiguous_openai_completion_never_dispatches_tools(temp_workspace, run_log, policy, reason):
    from operator_core.provider.openai_compat import OpenAICompatProvider

    response = OpenAICompatProvider()._parse_response({"choices": [{
        "message": {"tool_calls": [{"id": "c1", "function": {
            "name": "write_file", "arguments": '{"path":"unexpected.txt","content":"unsafe"}',
        }}]},
        "finish_reason": reason,
    }]}, 0)
    engine = AgentEngine(provider=MockProvider([response]), workspace=temp_workspace, run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.ERROR
    assert engine.stats.tool_calls == 0
    assert not (temp_workspace / "unexpected.txt").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", [FinishReason.LENGTH, FinishReason.ERROR])
@pytest.mark.parametrize("name,args", [
    ("write_file", {"path": "unexpected.txt", "content": "should not exist"}),
    ("finish", {"message": "incorrect success"}),
])
async def test_failed_or_truncated_response_never_dispatches_tools(
    temp_workspace, run_log, policy, reason, name, args
):
    from operator_core.report import generate_report

    # A cut-off answer is asked for again; the third one ends the run.
    answers = 3 if reason == FinishReason.LENGTH else 1
    provider = MockProvider([make_response(content="untrusted provider content",
                                           tool_calls=[make_tool_call(name, args)],
                                           finish_reason=reason)] * answers)
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy,
                         done_checks=[["python", "-c", "pass"]])

    assert await engine.run("task") == ExitCode.ERROR
    assert not (temp_workspace / "unexpected.txt").exists()
    assert engine.stats.tool_calls == 0 and len(provider.messages_received) == answers
    events = read_events(run_log)
    error_type = "provider_response_truncated" if reason == FinishReason.LENGTH else "provider_response_failed"
    diagnostic = "Provider response was truncated before completion" if reason == FinishReason.LENGTH else (
        "Provider reported a failed response"
    )
    assert any(e.get("error_type") == error_type and e.get("error_message") == diagnostic for e in events)
    assert events[-1]["final_message"] == diagnostic
    assert events[-1]["checks"] == "not_run"
    report = generate_report(run_log.run_dir)
    assert any(error_type in item and diagnostic in item for item in report.errors)
    assert diagnostic in report.format_text()
    assert "untrusted provider content" not in json.dumps(events)


@pytest.mark.asyncio
async def test_run_continues_after_a_cut_off_answer(temp_workspace, run_log, policy):
    provider = MockProvider([
        make_response(content="half a thought", finish_reason=FinishReason.LENGTH,
                      tool_calls=[make_tool_call("write_file", {"path": "a.txt", "content": "half"})]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"})]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.SUCCESS
    assert not (temp_workspace / "a.txt").exists()
    asked_again = provider.messages_received[1]
    assert [message.role for message in asked_again[-2:]] == ["assistant", "user"]
    assert "cut off" in asked_again[-1].content
    assert "half a thought" not in "".join(message.content or "" for message in asked_again)
    assert [e["recoverable"] for e in read_events(run_log) if e["event"] == "error"] == [True]


@pytest.mark.asyncio
async def test_empty_tool_call_response_counts_as_protocol_violation(temp_workspace, run_log, policy):
    provider = MockProvider([
        make_response(tool_calls=[], finish_reason=FinishReason.TOOL_CALLS),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"})]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.SUCCESS
    assert engine.stats.protocol_violations == 1
    assert "No tool was called" in provider.messages_received[1][-1].content


@pytest.mark.asyncio
async def test_tool_schemas_can_exhaust_context_before_provider_call(
    temp_workspace, run_log, policy, monkeypatch
):
    provider = MockProvider()
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, budget=BudgetConfig(max_context_tokens=1000))
    monkeypatch.setattr(engine, "_get_tool_schemas", lambda: [
        ToolSchema(name="large", description="x" * 10000, parameters={})
    ])

    assert await engine.run("task") == ExitCode.ERROR
    assert provider.messages_received == []


@pytest.mark.asyncio
@pytest.mark.parametrize("output_cap", [64, 4096])
async def test_engine_reserves_context_for_provider_output(temp_workspace, run_log, policy, output_cap):
    from operator_core.engine.context import estimate_messages_tokens, estimate_tool_schemas_tokens

    class RecordingProvider(MockProvider):
        requests = None

        async def chat_completion(self, messages, tools=None, **kwargs):
            if self.requests is None:
                self.requests = []
            self.requests.append((list(messages), tools, kwargs.get("max_tokens")))
            return await super().chat_completion(messages, tools=tools, **kwargs)

    (temp_workspace / "long.txt").write_text("x" * 5000)
    provider = RecordingProvider([
        make_response(tool_calls=[make_tool_call("read_file", {"path": "long.txt"}, "read")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "end")]),
    ])
    budget = BudgetConfig(max_context_tokens=2000, max_output_tokens=output_cap)
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy, budget=budget)

    assert await engine.run("task") == ExitCode.SUCCESS
    assert len(provider.requests) == 2
    assert engine.stats.compactions > 0
    for messages, tools, output_limit in provider.requests:
        assert isinstance(output_limit, int) and 0 < output_limit <= output_cap
        estimated_input = estimate_messages_tokens(messages) + estimate_tool_schemas_tokens(tools)
        assert estimated_input + output_limit <= budget.max_context_tokens


@pytest.mark.asyncio
async def test_malformed_provider_tool_input_is_not_dispatched(temp_workspace, run_log, policy):
    from operator_core.provider.anthropic import AnthropicProvider

    malformed = AnthropicProvider(api_key="test")._parse_response({
        "content": [{"type": "tool_use", "id": "bad", "name": "finish", "input": []}],
        "stop_reason": "tool_use",
    }, 0)
    provider = MockProvider([malformed])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    assert engine.stats.protocol_violations == 1
    assert len(provider.messages_received) == 2
    assert "Invalid tool call arguments" in provider.messages_received[1][-1].content
    assert provider.messages_received[1][-2].role == "assistant"
    assert provider.messages_received[1][-2].tool_calls is None


@pytest.mark.asyncio
async def test_invalid_provider_usage_does_not_crash_run(temp_workspace, run_log, policy):
    response = make_response(tool_calls=[make_tool_call("finish", {"message": "done"})])
    response.usage = Usage(prompt_tokens=3, completion_tokens=2, total_tokens="invalid")
    engine = AgentEngine(provider=MockProvider([response]), workspace=temp_workspace,
                         run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    assert engine.stats.total_tokens == 5


@pytest.mark.asyncio
async def test_unreadable_usage_counter_preserves_other_provider_usage(temp_workspace, run_log, policy):
    class BrokenUsage:
        completion_tokens = 7
        total_tokens = 7

        @property
        def prompt_tokens(self):
            raise RuntimeError("unreadable usage")

    response = make_response(tool_calls=[make_tool_call("finish", {"message": "done"})])
    response.usage = BrokenUsage()
    engine = AgentEngine(provider=MockProvider([response]), workspace=temp_workspace,
                         run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    assert engine.stats.total_tokens == 7


@pytest.mark.asyncio
async def test_invalid_response_with_unreadable_usage_ends_cleanly(temp_workspace, run_log, policy):
    class BrokenResponse:
        @property
        def usage(self):
            raise RuntimeError("unreadable usage")

    engine = AgentEngine(provider=MockProvider([BrokenResponse()]), workspace=temp_workspace,
                         run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.ERROR
    assert read_events(run_log)[-1]["final_message"] == "Provider returned an invalid response object"


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["finish_reason", "content", "finish_reason_raw", "tool_calls"])
async def test_unreadable_response_field_ends_run_cleanly(temp_workspace, run_log, policy, field):
    class BrokenResponse(CompletionResult):
        def __getattribute__(self, name):
            if name == field:
                raise RuntimeError("unreadable response")
            return super().__getattribute__(name)

    response = BrokenResponse(content="ignored", usage=Usage(3, 2, 5))
    engine = AgentEngine(provider=MockProvider([response]), workspace=temp_workspace,
                         run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.ERROR
    assert engine.stats.total_tokens == 5
    assert engine.stats.tool_calls == 0
    events = read_events(run_log)
    assert any(event.get("error_type") == "invalid_provider_response" for event in events)
    assert events[-1]["event"] == "run_end"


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

    @pytest.mark.asyncio
    @pytest.mark.parametrize("detail", ["invalid \ud800 text", "x" * 4000 + " ghp_" + "A" * 36])
    async def test_provider_exception_detail_is_valid_bounded_and_redacted(
        self, temp_workspace, run_log, policy, detail
    ):
        class FailingProvider(MockProvider):
            async def chat_completion(self, *args, **kwargs):
                raise ValueError(detail)

        engine = AgentEngine(provider=FailingProvider(), workspace=temp_workspace,
                             run_log=run_log, policy=policy)
        assert await engine.run("task") == ExitCode.ERROR
        events = read_events(run_log)
        error = next(event for event in events if event.get("error_type") == "provider_error")
        assert len(error["error_message"].encode("utf-8")) <= 2048
        assert "ghp_" + "A" * 36 not in error["error_message"]
        assert events[-1]["final_message"] == "Provider request failed"


async def test_model_learns_that_its_text_call_was_invalid_json(temp_workspace, run_log, policy):
    call = 'Now writing.\n{"name": "write_file", "arguments": {"path": "a.py", "content": """x"""}}'
    provider = MockProvider([make_response(content=call, finish_reason=FinishReason.STOP)])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    feedback = provider.messages_received[1][-1].content
    assert "NOT run" in feedback and "triple quotes" in feedback
    assert not (temp_workspace / "a.py").exists()
