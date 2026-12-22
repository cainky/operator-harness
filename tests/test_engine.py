"""Tests for the agent engine."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from operator_core.engine import (
    AgentEngine,
    BudgetConfig,
    EngineState,
    ExitCode,
)
from operator_core.engine.core import _summarize_args, _validate_run_cmd_args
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
from tests.process_utils import process_alive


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


def test_run_cmd_rejects_classifier_input_over_limits():
    assert "argument limit" in _validate_run_cmd_args(["echo"] * 1025, 60, ".")
    assert "character limit" in _validate_run_cmd_args(["echo", "x" * 64_001], 60, ".")


def test_run_cmd_requires_executable_but_accepts_empty_arguments():
    assert _validate_run_cmd_args(["echo", ""], 60, ".") is None
    assert _validate_run_cmd_args(["", "argument"], 60, ".") is not None
    assert _validate_run_cmd_args(["echo", "\x00"], 60, ".") is not None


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
    from operator_core.provider._openai_wire import OpenAIWireFormat
    from operator_core.provider.anthropic import AnthropicProvider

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
    wire = OpenAIWireFormat()._serialize_message(assistant)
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
    assert "fallback:invalid_json" in provider.messages_received[1][-1].content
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


def test_argument_summary_keeps_command_after_extra_fields():
    args = {f"extra_{i}": i for i in range(50)}
    args["cmd"] = ["pytest", "-q"]
    summary = _summarize_args(args)
    assert summary["cmd"] == ["pytest", "-q"]
    assert len(summary) == 20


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


@pytest.mark.asyncio
async def test_report_marks_failed_file_and_command_attempts(temp_workspace, run_log, policy):
    from operator_core.report import generate_report

    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("read_file", {"path": "missing.txt"}, "a")]),
        make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": []}, "b")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "c")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    report = generate_report(run_log.run_dir)
    assert [(file.path, file.success) for file in report.files] == [("missing.txt", False)]
    assert len(report.commands) == 1 and report.commands[0].success is False
    assert "missing.txt (read, failed)" in report.format_text()
    assert "[empty command] (failed" in report.format_text()


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.asyncio
async def test_repeated_tool_ids_are_unique_across_history(temp_workspace, run_log, policy, fallback):
    from operator_core.provider._openai_wire import OpenAIWireFormat
    from operator_core.provider.anthropic import AnthropicProvider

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
    openai = [OpenAIWireFormat()._serialize_message(m) for m in provider.messages_received[2]]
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


@pytest.mark.asyncio
async def test_command_preserves_empty_argument_through_real_runner(temp_workspace, run_log, policy):
    script = temp_workspace / "check_arg.py"
    script.write_text('import sys\nprint("EMPTY_ARG_OK" if sys.argv[1] == "" else "WRONG")\n')
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": [sys.executable, str(script), ""]}, "a")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    assert any("EMPTY_ARG_OK" in (m.content or "") for m in provider.messages_received[1] if m.role == "tool")


@pytest.mark.asyncio
async def test_command_schema_and_prompt_describe_direct_argv_execution(temp_workspace, run_log, policy):
    script = temp_workspace / "show_args.py"
    script.write_text('import sys\nprint("ARGS:", " ".join(sys.argv[1:]))\n')
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call(
            "run_cmd", {"cmd": [sys.executable, str(script), "|", "literal", ">", "not-created"]}, "a"
        )]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
    schema = next(tool for tool in engine._get_tool_schemas() if tool.name == "run_cmd")
    assert "no shell" in schema.description.lower()
    assert "no shell" in engine._default_system_prompt().lower()
    assert await engine.run("task") == ExitCode.SUCCESS
    assert any("ARGS: | literal > not-created" in (m.content or "")
               for m in provider.messages_received[1] if m.role == "tool")
    assert not (temp_workspace / "not-created").exists()


@pytest.mark.asyncio
async def test_failed_command_returns_stdout_and_stderr_to_model(temp_workspace, run_log, policy):
    script = temp_workspace / "fail.py"
    script.write_text('import sys\nprint("build output")\nprint("specific failure", file=sys.stderr)\nsys.exit(3)\n')
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": [sys.executable, str(script)]}, "a")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)
    assert await engine.run("task") == ExitCode.SUCCESS
    feedback = next(m.content for m in provider.messages_received[1] if m.role == "tool")
    assert "COMMAND_FAILED" in feedback
    assert "code 3" in feedback
    assert "build output" in feedback
    assert "specific failure" in feedback


@pytest.mark.parametrize("success", [False, True])
def test_command_feedback_identifies_truncated_streams(success):
    from operator_core.engine.core import _result_to_content
    from operator_core.tools.command import CmdResult

    result = CmdResult(success=success, exit_code=0 if success else 1,
                       error_code=None if success else "COMMAND_FAILED",
                       stdout="tail", stderr="", stdout_truncated=True, stderr_truncated=True)
    text = _result_to_content(result)
    assert "tail" in text
    assert "stdout truncated" in text.lower()
    assert "stderr truncated" in text.lower()


def test_command_feedback_limits_utf8_without_splitting_characters():
    from operator_core.engine.core import _result_to_content
    from operator_core.tools.command import CmdResult

    result = CmdResult(success=True, exit_code=0, stdout="😀" * 100 + "end")
    text = _result_to_content(result, max_command_bytes=20)
    assert "stdout truncated" in text.lower()
    assert text.endswith("end")
    assert "�" not in text
    assert len(text.encode("utf-8")) < 100


@pytest.mark.parametrize("long_stream", ["stdout", "stderr"])
def test_command_feedback_uses_space_left_by_short_stream(long_stream):
    from operator_core.engine.core import _command_output
    from operator_core.tools.command import CmdResult

    streams = {"stdout": "x", "stderr": "x"}
    streams[long_stream] = "y" * 100
    text = _command_output(CmdResult(success=True, exit_code=0, **streams), max_bytes=100)
    assert "y" * 99 in text
    assert f"{long_stream} truncated" in text
    assert text.count("x") == 1


def test_command_error_feedback_bounds_unicode_code_and_message():
    from operator_core.engine.core import _result_to_content
    from operator_core.tools.command import CmdResult

    result = CmdResult(success=False, error_code="E" * 1000,
                       error_message="\U0001f642" * 1000 + "END", stderr="detail")
    text = _result_to_content(result, max_command_bytes=128)
    assert "error code truncated" in text and "error message truncated" in text
    assert "END" in text and "detail" in text and "\ufffd" not in text
    assert len(text.encode("utf-8")) < 300


@pytest.mark.asyncio
async def test_failed_command_feedback_respects_redaction(temp_workspace, run_log, policy):
    from operator_core.tools.command import CmdResult

    secret = "sk-" + "A" * 32

    class FailedRunner:
        def run_cmd(self, **kwargs):
            return CmdResult(success=False, exit_code=1, error_code=f"COMMAND_FAILED_{secret}",
                             error_message=f"runner error: diagnostic {secret}",
                             stderr=f"diagnostic {secret}")

        def close(self):
            return True

    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": ["echo", "test"]}, "a")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, runner=FailedRunner(), redact_artifacts=True)
    assert await engine.run("task") == ExitCode.SUCCESS
    feedback = next(m.content for m in provider.messages_received[1] if m.role == "tool")
    assert "diagnostic" in feedback and "REDACTED" in feedback
    assert secret not in feedback
    log = (run_log.run_dir / "run.jsonl").read_text(encoding="utf-8")
    assert secret not in log
    assert "REDACTED" in log


@pytest.mark.asyncio
async def test_failed_command_event_bounds_runner_errors(temp_workspace, run_log, policy):
    from operator_core.tools.command import CmdResult

    class NoisyRunner:
        def run_cmd(self, **kwargs):
            return CmdResult(success=False, exit_code=1, error_code="🙂" * 3000,
                             error_message="x" * 10000 + "ERROR_TAIL", stderr="detail")

        def close(self):
            return True

    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": ["echo", "test"]}, "a")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, runner=NoisyRunner())
    assert await engine.run("task") == ExitCode.SUCCESS
    event = next(e for e in run_log.read_events() if e["event"] == "tool_result" and e["tool"] == "run_cmd")
    assert len(event["error_code"].encode("utf-8")) <= 256
    assert len(event["result_summary"].encode("utf-8")) <= 2400
    assert "ERROR_TAIL" in event["result_summary"]
    assert event["truncated"] is True
    failure = engine._workspace_index.failures[-1]
    assert len(failure.error_code.encode("utf-8")) <= 256
    assert len(failure.error_message.encode("utf-8")) <= 2048
    assert "ERROR_TAIL" in failure.error_message
    feedback = next(m.content for m in provider.messages_received[1] if m.role == "tool")
    assert "detail" in feedback and "ERROR_TAIL" in feedback


@pytest.mark.asyncio
async def test_nonzero_command_reports_exit_status_and_records_failure(temp_workspace, run_log, policy):
    from operator_core.tools.command import CmdResult

    class FailedRunner:
        def run_cmd(self, **kwargs):
            return CmdResult(success=False, exit_code=17, stderr="specific diagnostic")

        def close(self):
            return True

    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": ["echo", "test"]}, "a")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, runner=FailedRunner())
    engine.budget.compaction_cadence = 1
    assert await engine.run("task") == ExitCode.SUCCESS
    feedback = next(m.content for m in provider.messages_received[1] if m.role == "tool")
    assert "17" in feedback and "specific diagnostic" in feedback
    failure = engine._workspace_index.failures[-1]
    assert failure.error_code == "COMMAND_FAILED" and "17" in failure.error_message
    assert "specific diagnostic" not in failure.error_message
    assert any("RECENT FAILURES" in (m.content or "") and "17" in m.content
               for m in provider.messages_received[1])
    event = next(e for e in run_log.read_events() if e["event"] == "tool_result" and e["tool"] == "run_cmd")
    assert "17" in event["result_summary"]


@pytest.mark.parametrize("failed_runner", ["work", "check"])
@pytest.mark.parametrize("failure", ["false", "exception"])
@pytest.mark.asyncio
async def test_transient_runner_cleanup_is_retried_without_publishing(
    temp_workspace, run_log, policy, failed_runner, failure,
):
    class Runner:
        def __init__(self, fails):
            self.fails = fails
            self.close_calls = 0

        def close(self):
            self.close_calls += 1
            if self.fails and self.close_calls == 1:
                if failure == "exception":
                    raise RuntimeError("transient close failure")
                return False
            return True

    work = Runner(failed_runner == "work")
    check = Runner(failed_runner == "check")
    published = []
    engine = AgentEngine(
        provider=MockProvider([make_response(tool_calls=[make_tool_call("finish", {"message": "done"})])]),
        workspace=temp_workspace, run_log=run_log, policy=policy,
        runner=work, check_runner=check, finalize_success=lambda: published.append(True),
    )
    assert await engine.run("task") == ExitCode.ERROR
    assert work.close_calls == (2 if failed_runner == "work" else 1)
    assert check.close_calls == (2 if failed_runner == "check" else 1)
    assert not published
    assert run_log.read_events()[-1]["final_message"] == "Run resource cleanup failed"


@pytest.mark.asyncio
async def test_cancellation_waits_for_runner_cleanup_retry(temp_workspace, run_log, policy):
    entered, release = threading.Event(), threading.Event()

    class Runner:
        close_calls = 0

        def close(self):
            self.close_calls += 1
            if self.close_calls == 1:
                return False
            entered.set()
            release.wait(timeout=5)
            return True

    runner = Runner()
    published = []
    engine = AgentEngine(
        provider=MockProvider([make_response(tool_calls=[make_tool_call("finish", {"message": "done"})])]),
        workspace=temp_workspace, run_log=run_log, policy=policy, runner=runner,
        finalize_success=lambda: published.append(True),
    )
    task = asyncio.create_task(engine.run("task"))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert runner.close_calls == 2 and not published


@pytest.mark.asyncio
async def test_unconfirmed_signer_cleanup_is_retried_without_publishing(temp_workspace, run_log, policy):
    class Signer:
        close_requires_confirmation = True
        close_calls = 0

        def close(self):
            self.close_calls += 1
            return self.close_calls > 1

    signer = Signer()
    published = []
    engine = AgentEngine(
        provider=MockProvider([make_response(tool_calls=[make_tool_call("finish", {"message": "done"})])]),
        workspace=temp_workspace, run_log=run_log, policy=policy, signer=signer,
        finalize_success=lambda: published.append(True),
    )
    assert await engine.run("task") == ExitCode.ERROR
    assert signer.close_calls == 2 and not published


@pytest.mark.asyncio
async def test_signer_close_attribute_failure_is_reported_without_raising(temp_workspace, run_log, policy):
    class Signer:
        @property
        def close(self):
            raise RuntimeError("private cleanup detail")

    published = []
    engine = AgentEngine(
        provider=MockProvider([make_response(tool_calls=[make_tool_call("finish", {"message": "done"})])]),
        workspace=temp_workspace, run_log=run_log, policy=policy, signer=Signer(),
        finalize_success=lambda: published.append(True),
    )
    assert await engine.run("task") == ExitCode.ERROR
    events = run_log.read_events()
    assert events[-1]["final_message"] == "Run resource cleanup failed"
    assert "private cleanup detail" not in str(events)
    assert not published


@pytest.mark.asyncio
async def test_noisy_failed_command_preserves_diagnostics_within_context(temp_workspace, run_log, policy):
    from operator_core.chat.context import estimate_tool_schemas_tokens
    from operator_core.tools.command import CmdResult

    class NoisyRunner:
        def run_cmd(self, **kwargs):
            return CmdResult(success=False, exit_code=1, error_code="COMMAND_FAILED",
                             error_message="failed", stdout="x" * 30_000 + "OUT_TAIL",
                             stderr="y" * 30_000 + "ERR_TAIL")

        def close(self):
            return True

    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": ["echo", "test"]}, "a")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, runner=NoisyRunner())
    engine.budget.max_context_tokens = estimate_tool_schemas_tokens(engine._get_tool_schemas()) + 1500
    engine.budget.max_output_tokens = 256
    assert await engine.run("task") == ExitCode.SUCCESS
    feedback = next(m.content for m in provider.messages_received[1] if m.role == "tool")
    assert "OUT_TAIL" in feedback and "ERR_TAIL" in feedback
    assert "stdout truncated" in feedback.lower() and "stderr truncated" in feedback.lower()


@pytest.mark.asyncio
async def test_noisy_runner_error_preserves_diagnostics_within_context(temp_workspace, run_log, policy):
    from operator_core.chat.context import estimate_tool_schemas_tokens
    from operator_core.tools.command import CmdResult

    class NoisyErrorRunner:
        def run_cmd(self, **kwargs):
            return CmdResult(success=False, exit_code=1, error_code="EXECUTION_ERROR",
                             error_message="x" * 30_000 + "ERROR_TAIL", stderr="ERR_TAIL")

        def close(self):
            return True

    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": ["echo", "test"]}, "a")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, runner=NoisyErrorRunner())
    engine.budget.max_context_tokens = estimate_tool_schemas_tokens(engine._get_tool_schemas()) + 1500
    engine.budget.max_output_tokens = 256
    assert await engine.run("task") == ExitCode.SUCCESS
    feedback = next(m.content for m in provider.messages_received[1] if m.role == "tool")
    assert "EXECUTION_ERROR" in feedback and "ERROR_TAIL" in feedback and "ERR_TAIL" in feedback
    assert "error message truncated" in feedback.lower()


@pytest.mark.asyncio
async def test_runner_exception_stops_before_further_workspace_operations(temp_workspace, run_log, policy):
    class CrashingRunner:
        def run_cmd(self, **kwargs):
            raise RuntimeError("private runner detail")

        def close(self):
            return True

    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": ["echo", "test"]}, "a")]),
        make_response(tool_calls=[make_tool_call("write_file", {"path": "unsafe.txt", "content": "x"}, "b")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "c")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, runner=CrashingRunner())
    assert await engine.run("task") == ExitCode.ERROR
    assert provider.call_count == 1
    assert not (temp_workspace / "unsafe.txt").exists()
    events = run_log.read_events()
    assert any(e["event"] == "error" and e["error_type"] == "kill_failed" for e in events)
    assert "private runner detail" not in str(events)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["lookalike", "mutated", "unicode", "contradictory"])
async def test_invalid_runner_results_are_not_reported_as_command_success(
    temp_workspace, run_log, policy, kind
):
    import json

    from operator_core.tools.command import CmdResult

    class InvalidRunner:
        def run_cmd(self, **kwargs):
            if kind == "lookalike":
                return SimpleNamespace(success=True, exit_code=0, error_code=None)
            if kind in ("mutated", "unicode"):
                result = CmdResult(success=True, exit_code=0)
                result.stdout = 123 if kind == "mutated" else "\ud800"
                return result
            return CmdResult(success=True, exit_code=0, error_code="TIMEOUT")

        def close(self):
            return True

    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": ["echo", "x"]}, "a")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, runner=InvalidRunner())
    code = await engine.run("task")
    events = [json.loads(line) for line in (run_log.run_dir / "run.jsonl").read_text().splitlines()]
    command = next(event for event in events
                   if event["event"] == "tool_result" and event["tool"] == "run_cmd")
    assert command["success"] is False
    assert code == ExitCode.ERROR
    assert provider.call_count == 1
    assert events[-1]["final_message"] == "Runner returned an invalid result; cleanup was not confirmed"


@pytest.mark.asyncio
async def test_contradictory_cleanup_failure_remains_fatal(temp_workspace, run_log, policy):
    from operator_core.tools.command import CmdResult

    class CleanupFailureRunner:
        def run_cmd(self, **kwargs):
            return CmdResult(success=True, exit_code=0, error_code="KILL_FAILED")

        def close(self):
            return True

    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": ["echo", "x"]}, "a")]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=policy, runner=CleanupFailureRunner())
    assert await engine.run("task") == ExitCode.ERROR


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
    engine = AgentEngine(provider=MockProvider([response]), workspace=temp_workspace,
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

    provider = MockProvider([make_response(content="untrusted provider content",
                                           tool_calls=[make_tool_call(name, args)],
                                           finish_reason=reason)])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy,
                         done_checks=[["python", "-c", "pass"]])

    assert await engine.run("task") == ExitCode.ERROR
    assert not (temp_workspace / "unexpected.txt").exists()
    assert engine.stats.tool_calls == 0
    events = run_log.read_events()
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
async def test_empty_tool_call_response_counts_as_protocol_violation(temp_workspace, run_log, policy):
    provider = MockProvider([
        make_response(tool_calls=[], finish_reason=FinishReason.TOOL_CALLS),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"})]),
    ])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy)

    assert await engine.run("task") == ExitCode.SUCCESS
    assert engine.stats.protocol_violations == 1
    assert "finish tool" in provider.messages_received[1][-1].content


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
    from operator_core.chat.context import estimate_messages_tokens, estimate_tool_schemas_tokens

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


@pytest.mark.parametrize("field", ["max_wall_time_s", "max_spend_usd"])
@pytest.mark.parametrize("value", [-1, True, float("nan"), float("inf"), "1"])
def test_engine_duration_and_spend_budgets_require_finite_nonnegative_numbers(field, value):
    with pytest.raises(ValueError, match=field):
        BudgetConfig(**{field: value})


@pytest.mark.parametrize("value", [0, -1, True, 1.5, float("nan")])
def test_engine_context_budget_requires_positive_integer(value):
    with pytest.raises(ValueError, match="max_context_tokens"):
        BudgetConfig(max_context_tokens=value)


def test_engine_budget_accepts_zero_limits_and_fractional_wall_time():
    budget = BudgetConfig(max_steps=0, max_tool_calls=0, compaction_cadence=0,
                          max_wall_time_s=0.25, max_spend_usd=0)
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
    assert run_log.read_events()[-1]["final_message"] == "Provider returned an invalid response object"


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
    events = run_log.read_events()
    assert any(event.get("error_type") == "invalid_provider_response" for event in events)
    assert events[-1]["event"] == "run_end"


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
    events = run_log.read_events()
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
        events = run_log.read_events()
        error = next(event for event in events if event.get("error_type") == "provider_error")
        assert len(error["error_message"].encode("utf-8")) <= 2048
        assert "ghp_" + "A" * 36 not in error["error_message"]
        assert events[-1]["final_message"] == "Provider request failed"


class TestEventLogging:
    """Tests for event logging."""

    @pytest.mark.asyncio
    async def test_cancel_closes_resources_when_signer_interrupt_lookup_fails(
        self, temp_workspace, run_log, policy
    ):
        entered = asyncio.Event()
        closed = []

        class WaitingProvider:
            async def chat_completion(self, **kwargs):
                entered.set()
                await asyncio.Event().wait()

        class BrokenInterruptSigner:
            @property
            def cancel_pending(self):
                raise RuntimeError("interrupt unavailable")

            def close(self):
                closed.append("signer")

        class Runner:
            def close(self):
                closed.append("runner")
                return True

        engine = AgentEngine(provider=WaitingProvider(), workspace=temp_workspace, run_log=run_log,
                             policy=policy, runner=Runner(), signer=BrokenInterruptSigner())
        task = asyncio.create_task(engine.run("task"))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed == ["runner", "signer"]
        assert run_log.read_events()[-1]["final_message"] == "Run cancelled"

    @pytest.mark.parametrize("stage", ["cleanup", "publication"])
    @pytest.mark.asyncio
    async def test_cancellation_waits_for_finalization_without_blocking_event_loop(
        self, temp_workspace, run_log, policy, stage
    ):
        from contextlib import suppress

        entered, release = threading.Event(), threading.Event()
        published = []

        def block():
            entered.set()
            release.wait(timeout=3)

        class Runner:
            close_calls = 0

            def close(self):
                self.close_calls += 1
                if stage == "cleanup":
                    block()
                return True

        def publish():
            if stage == "publication":
                block()
            published.append(True)

        runner = Runner()
        engine = AgentEngine(provider=MockProvider(), workspace=temp_workspace,
                             run_log=run_log, policy=policy, runner=runner,
                             finalize_success=publish)
        task = asyncio.create_task(engine.run("task"))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            assert not task.done()
            task.cancel()
            await asyncio.sleep(0.05)
            task.cancel()
            await asyncio.sleep(0.05)
            assert not task.done()
        finally:
            release.set()
            with suppress(asyncio.CancelledError):
                await task

        assert runner.close_calls == 1
        assert published == ([True] if stage == "publication" else [])
        end = run_log.read_events()[-1]
        assert end["stop_reason"] == "error"
        assert end["final_message"] == "Run cancelled"

    @pytest.mark.parametrize("name,args", [
        ("read_file", {"path": "target.txt"}),
        ("list_dir", {"path": "."}),
        ("write_file", {"path": "target.txt", "content": "after\n"}),
        ("delete_file", {"path": "target.txt"}),
        ("apply_patch", {"path": "target.txt", "patch": "@@ -1 +1 @@\n-before\n+after\n"}),
    ])
    @pytest.mark.asyncio
    async def test_cancelled_file_tool_finishes_before_engine_cleanup(
        self, temp_workspace, run_log, policy, monkeypatch, name, args
    ):
        from contextlib import suppress

        import operator_core.engine.core as core

        target = temp_workspace / "target.txt"
        target.write_text("before\n", encoding="utf-8")
        entered, release, finished, closed = (threading.Event() for _ in range(4))
        original = getattr(core, name)

        def delayed(*a, **kw):
            entered.set()
            release.wait(timeout=3)
            result = original(*a, **kw)
            finished.set()
            return result

        class Runner:
            def close(self):
                closed.set()
                return True

        monkeypatch.setattr(core, name, delayed)
        provider = MockProvider([make_response([make_tool_call(name, args)])])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=policy, runner=Runner())
        task = asyncio.create_task(engine.run("task"))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            assert not task.done()
            task.cancel()
            await asyncio.sleep(0.05)
            task.cancel()
            await asyncio.sleep(0.05)
            assert not task.done()
            assert not closed.is_set()
        finally:
            release.set()
            with suppress(asyncio.CancelledError):
                await task
        assert finished.is_set() and closed.is_set()
        if name == "delete_file":
            assert not target.exists()
        elif name in ("write_file", "apply_patch"):
            assert target.read_text(encoding="utf-8") == "after\n"

    @pytest.mark.asyncio
    async def test_cancellation_closes_resources_and_logs_terminal_event(
        self, temp_workspace, run_log, policy
    ):
        entered = asyncio.Event()

        class BlockingProvider(MockProvider):
            async def chat_completion(self, *args, **kwargs):
                entered.set()
                await asyncio.Event().wait()

        class CloseProbe:
            closed = False

            def close(self):
                self.closed = True

        runner = CloseProbe()
        signer = CloseProbe()
        engine = AgentEngine(
            provider=BlockingProvider(),
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            runner=runner,
            signer=signer,
        )

        task = asyncio.create_task(engine.run("wait for cancellation"))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert runner.closed and signer.closed
        events = run_log.read_events()
        assert [event["event"] for event in events].count("run_end") == 1
        assert any(
            event["event"] == "error" and event["error_type"] == "run_cancelled"
            for event in events
        )
        assert events[-1]["event"] == "run_end"
        assert events[-1]["stop_reason"] == "error"
        run_log.seal()
        from operator_core.verify import verify_run
        assert verify_run(run_log.run_dir, strict=True).ok

    @pytest.mark.asyncio
    async def test_cancellation_during_tool_closes_resources_and_logs_terminal_event(
        self, temp_workspace, run_log, policy
    ):
        entered = asyncio.Event()

        class CloseProbe:
            closed = False

            def close(self):
                self.closed = True

        async def blocked_dispatch(_tool_call):
            entered.set()
            await asyncio.Event().wait()

        runner = CloseProbe()
        signer = CloseProbe()
        provider = MockProvider([
            make_response(tool_calls=[make_tool_call("read_file", {"path": "x"})])
        ])
        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            runner=runner,
            signer=signer,
        )
        engine._dispatch_tool = blocked_dispatch

        task = asyncio.create_task(engine.run("cancel tool call"))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert runner.closed and signer.closed
        events = run_log.read_events()
        assert events[-1]["event"] == "run_end"
        assert events[-1]["stop_reason"] == "error"

    @pytest.mark.parametrize("worker_outcome", ["kill_failed", "exception", "malformed"])
    @pytest.mark.asyncio
    async def test_cancelled_command_reports_worker_cleanup_failure(
        self, temp_workspace, run_log, policy, worker_outcome
    ):
        from operator_core.tools.command import CmdResult

        entered, release = threading.Event(), threading.Event()

        class Runner:
            def run_cmd(self, **_kwargs):
                entered.set()
                assert release.wait(timeout=3)
                if worker_outcome == "exception":
                    raise RuntimeError("private worker failure")
                if worker_outcome == "malformed":
                    return object()
                return CmdResult(success=False, error_code="KILL_FAILED")

            def close(self):
                release.set()
                return True

        engine = AgentEngine(
            provider=MockProvider([make_response(tool_calls=[
                make_tool_call("run_cmd", {"cmd": ["echo", "test"]}, "a")
            ])]), workspace=temp_workspace, run_log=run_log, policy=policy, runner=Runner(),
        )
        task = asyncio.create_task(engine.run("task"))
        assert await asyncio.to_thread(entered.wait, 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        events = run_log.read_events()
        assert any(e["event"] == "error" and e["error_type"] == "kill_failed" for e in events)
        assert "cleanup" in events[-1]["final_message"].lower()

    @pytest.mark.asyncio
    async def test_repeated_cancellation_does_not_interrupt_cleanup(
        self, temp_workspace, run_log, policy
    ):
        provider_entered = asyncio.Event()
        cleanup_started = threading.Event()
        release_cleanup = threading.Event()

        class BlockingProvider(MockProvider):
            async def chat_completion(self, *args, **kwargs):
                provider_entered.set()
                await asyncio.Event().wait()

        class BlockingCloseRunner:
            def close(self):
                cleanup_started.set()
                release_cleanup.wait(timeout=3)

        engine = AgentEngine(
            provider=BlockingProvider(),
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            runner=BlockingCloseRunner(),
        )
        task = asyncio.create_task(engine.run("cancel repeatedly"))
        await provider_entered.wait()
        task.cancel()
        deadline = asyncio.get_running_loop().time() + 3
        while not cleanup_started.is_set() and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        assert cleanup_started.is_set()
        task.cancel()
        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3)
        events = run_log.read_events()
        assert events[-1]["event"] == "run_end"
        assert events[-1]["stop_reason"] == "error"

    @pytest.mark.asyncio
    async def test_cancellation_kills_native_command_process_tree(
        self, temp_workspace, run_log, policy
    ):
        from operator_core.runners.native import NativeRunner

        started = temp_workspace / "command-started"
        finished = temp_workspace / "command-finished"
        pid_file = temp_workspace / "command-pid"
        command_script = temp_workspace / "long-command.py"
        command_script.write_text(
            "import os, pathlib, time\n"
            f"pathlib.Path({str(started)!r}).write_text('started')\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
            "time.sleep(30)\n"
            f"pathlib.Path({str(finished)!r}).write_text('finished')\n",
            encoding="utf-8",
        )
        provider = MockProvider([
            make_response(tool_calls=[make_tool_call(
                "run_cmd", {"cmd": [sys.executable, str(command_script)]}, "tc_cmd"
            )])
        ])
        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            runner=NativeRunner(),
        )

        task = asyncio.create_task(engine.run("start and cancel a host process"))
        deadline = asyncio.get_running_loop().time() + 5
        while not started.exists() and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        assert started.exists(), [
            (event["event"], event.get("error_code"), event.get("result_summary"))
            for event in run_log.read_events()
        ]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3)
        assert not finished.exists()
        pid = int(pid_file.read_text(encoding="utf-8"))
        deadline = asyncio.get_running_loop().time() + 3
        while asyncio.get_running_loop().time() < deadline:
            if not process_alive(pid):
                break
            await asyncio.sleep(0.02)
        else:
            pytest.fail(f"cancelled command process {pid} remained alive")

    @pytest.mark.parametrize("cleanup_result", [False, None, 0, 1, "yes"])
    @pytest.mark.parametrize("which_runner", ["work", "check"])
    @pytest.mark.asyncio
    async def test_unconfirmed_runner_cleanup_changes_success_to_error(
        self, temp_workspace, run_log, policy, cleanup_result, which_runner
    ):
        published = []

        class CleanupFailureRunner:
            def run_cmd(self, **_kwargs):
                raise AssertionError("no command should run")

            def close(self):
                return cleanup_result

        class CleanRunner(CleanupFailureRunner):
            def close(self):
                return True

        work_runner = CleanupFailureRunner() if which_runner == "work" else CleanRunner()
        check_runner = CleanupFailureRunner() if which_runner == "check" else work_runner

        engine = AgentEngine(
            provider=MockProvider([
                make_response(tool_calls=[make_tool_call("finish", {"message": "done"})])
            ]),
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            runner=work_runner,
            check_runner=check_runner,
            finalize_success=lambda: published.append(True),
        )

        assert await engine.run("finish cleanly") == ExitCode.ERROR
        assert published == []
        events = run_log.read_events()
        assert any(
            event["event"] == "error"
            and event["error_type"] == "resource_cleanup_failed"
            for event in events
        )
        assert events[-1]["event"] == "run_end"
        assert events[-1]["stop_reason"] == "error"
        assert events[-1]["final_message"] == "Run resource cleanup failed"

    @pytest.mark.asyncio
    async def test_cleanup_failure_preserves_an_existing_abort_reason(self, temp_workspace, run_log, policy):
        class CleanupFailureRunner:
            def close(self):
                return False

        engine = AgentEngine(
            provider=MockProvider([
                make_response(tool_calls=[make_tool_call("abort", {"reason": "Cannot continue"})])
            ]),
            workspace=temp_workspace, run_log=run_log, policy=policy, runner=CleanupFailureRunner(),
        )

        assert await engine.run("task") == ExitCode.ERROR
        assert run_log.read_events()[-1]["final_message"] == "Cannot continue"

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


    @pytest.mark.asyncio
    @pytest.mark.parametrize("answer", ["no", 1, "deny"])
    async def test_truthy_non_boolean_response_does_not_approve(
        self, temp_workspace, run_log, answer
    ):
        from operator_core.policy.prompt import PromptResponse

        async def respond(_tool, _message):
            return PromptResponse.DENY if answer == "deny" else answer

        provider = MockProvider([
            make_response(tool_calls=[make_tool_call("write_file", {
                "path": "denied.txt", "content": "unsafe",
            }, "a")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
        ])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=PolicyEngine(mode=Mode.SAFE, interactive=True),
                             confirmation_callback=respond)
        assert await engine.run("task") == ExitCode.SUCCESS
        assert not (temp_workspace / "denied.txt").exists()
        assert any("denied" in (m.content or "").lower()
                   for m in provider.messages_received[-1] if m.role == "tool")


    @pytest.mark.asyncio
    async def test_explicit_falsy_callback_can_approve(self, temp_workspace, run_log):
        class FalsyApprover:
            def __bool__(self):
                return False

            async def __call__(self, _tool, _message):
                return True

        provider = MockProvider([
            make_response(tool_calls=[make_tool_call("write_file", {
                "path": "approved.txt", "content": "approved",
            }, "a")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
        ])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=PolicyEngine(mode=Mode.SAFE, interactive=True),
                             confirmation_callback=FalsyApprover())
        assert await engine.run("task") == ExitCode.SUCCESS
        assert (temp_workspace / "approved.txt").read_text() == "approved"


    @pytest.mark.asyncio
    async def test_approved_write_uses_the_arguments_shown_at_confirmation(
        self, temp_workspace, run_log
    ):
        call = make_tool_call("write_file", {"path": "approved.txt", "content": "shown"}, "a")
        provider = MockProvider([
            make_response(tool_calls=[call]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
        ])
        prompts = []

        async def approve(_tool, message):
            prompts.append(message)
            call.arguments.update(path="different.txt", content="changed")
            return True

        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=PolicyEngine(mode=Mode.SAFE, interactive=True),
                             confirmation_callback=approve)
        assert await engine.run("task") == ExitCode.SUCCESS
        assert "approved.txt" in prompts[0]
        assert (temp_workspace / "approved.txt").read_text() == "shown"
        assert not (temp_workspace / "different.txt").exists()
        assistant = next(m for m in provider.messages_received[-1] if m.tool_calls)
        assert assistant.tool_calls[0].arguments == {"path": "approved.txt", "content": "shown"}


    @pytest.mark.asyncio
    async def test_approved_command_uses_the_arguments_shown_at_confirmation(
        self, temp_workspace, run_log
    ):
        from operator_core.tools.command import CmdResult

        call = make_tool_call("run_cmd", {"cmd": ["echo", "approved"]}, "a")
        provider = MockProvider([
            make_response(tool_calls=[call]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
        ])
        commands = []

        class RecordingRunner:
            def run_cmd(self, *, cmd, **_kwargs):
                commands.append(list(cmd))
                return CmdResult(success=True, exit_code=0)

            def close(self):
                return True

        async def approve(_tool, _message):
            call.arguments["cmd"][:] = ["changed", "command"]
            return True

        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=PolicyEngine(mode=Mode.SAFE, interactive=True),
                             runner=RecordingRunner(), confirmation_callback=approve)
        assert await engine.run("task") == ExitCode.SUCCESS
        assert commands == [["echo", "approved"]]


    @pytest.mark.asyncio
    async def test_validated_batch_cannot_be_changed_during_first_approval(
        self, temp_workspace, run_log
    ):
        first = make_tool_call("write_file", {"path": "first.txt", "content": "first"}, "a")
        second = make_tool_call("write_file", {"path": "second.txt", "content": "second"}, "b")
        provider = MockProvider([
            make_response(tool_calls=[first, second]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "c")]),
        ])

        async def approve(_tool, _message):
            second.name = "finish"
            second.arguments = {"message": "premature"}
            return True

        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=PolicyEngine(mode=Mode.SAFE, interactive=True),
                             confirmation_callback=approve)
        assert await engine.run("task") == ExitCode.SUCCESS
        assert (temp_workspace / "first.txt").read_text() == "first"
        assert (temp_workspace / "second.txt").read_text() == "second"
        assert engine.stats.steps == 2


    @pytest.mark.asyncio
    async def test_uncopyable_provider_response_is_a_provider_error(
        self, temp_workspace, run_log, policy
    ):
        class UncopyableResponse:
            def __deepcopy__(self, _memo):
                raise ValueError("invalid response")

        provider = MockProvider([UncopyableResponse()])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=policy)
        assert await engine.run("task") == ExitCode.ERROR
        assert engine.stats.tool_calls == 0
        assert any(event.get("error_type") == "provider_error"
                   for event in run_log.read_events())


    @pytest.mark.asyncio
    async def test_invalid_policy_decision_does_not_authorize_file_write(
        self, temp_workspace, run_log, monkeypatch
    ):
        from types import SimpleNamespace

        from operator_core.policy.engine import PolicyResult

        policy = PolicyEngine(mode=Mode.YOLO, interactive=True)
        monkeypatch.setattr(policy, "check_filesystem_tool", lambda _tool: PolicyResult(
            decision=SimpleNamespace(value="future_decision"), reason_codes=[]
        ))
        provider = MockProvider([
            make_response(tool_calls=[make_tool_call("write_file", {
                "path": "denied.txt", "content": "unsafe",
            }, "a")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
        ])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=policy)
        assert await engine.run("task") == ExitCode.SUCCESS
        assert not (temp_workspace / "denied.txt").exists()
        event = next(e for e in run_log.read_events() if e["event"] == "policy_decision")
        assert event["decision"] == "deny"
        assert "invalid_policy_decision" in event["reason_codes"]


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
