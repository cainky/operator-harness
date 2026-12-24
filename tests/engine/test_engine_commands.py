"""Engine command execution, feedback and logging."""

from __future__ import annotations

import sys

import pytest

from operator_core.engine import (
    AgentEngine,
    BudgetConfig,
    ExitCode,
)
from operator_core.engine.core import _summarize_args, _validate_run_cmd_args
from tests.scripted import MockProvider, make_response, make_tool_call, read_events


def test_run_cmd_rejects_classifier_input_over_limits():
    assert "argument limit" in _validate_run_cmd_args(["echo"] * 1025, 60, ".")
    assert "character limit" in _validate_run_cmd_args(["echo", "x" * 64_001], 60, ".")


def test_run_cmd_requires_executable_but_accepts_empty_arguments():
    assert _validate_run_cmd_args(["echo", ""], 60, ".") is None
    assert _validate_run_cmd_args(["", "argument"], 60, ".") is not None
    assert _validate_run_cmd_args(["echo", "\x00"], 60, ".") is not None


def test_argument_summary_keeps_command_after_extra_fields():
    args = {f"extra_{i}": i for i in range(50)}
    args["cmd"] = ["pytest", "-q"]
    summary = _summarize_args(args)
    assert summary["cmd"] == ["pytest", "-q"]
    assert len(summary) == 20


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
    from operator_core.engine._results import _command_output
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
    event = next(e for e in read_events(run_log) if e["event"] == "tool_result" and e["tool"] == "run_cmd")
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
    from operator_core.engine.compaction import RunningSummary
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
    assert await engine.run("task") == ExitCode.SUCCESS
    feedback = next(m.content for m in provider.messages_received[1] if m.role == "tool")
    assert "17" in feedback and "specific diagnostic" in feedback
    failure = engine._workspace_index.failures[-1]
    assert failure.error_code == "COMMAND_FAILED" and "17" in failure.error_message
    assert "specific diagnostic" not in failure.error_message
    summary = RunningSummary.render(engine._workspace_index, "task", 2)
    assert "RECENT FAILURES" in summary and "17" in summary
    event = next(e for e in read_events(run_log) if e["event"] == "tool_result" and e["tool"] == "run_cmd")
    assert "17" in event["result_summary"]


@pytest.mark.asyncio
async def test_noisy_failed_command_preserves_diagnostics_within_context(temp_workspace, run_log, policy):
    from operator_core.engine.context import estimate_tool_schemas_tokens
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
    from operator_core.engine.context import estimate_tool_schemas_tokens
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


async def test_command_feedback_stays_capped_in_a_large_context(temp_workspace, run_log, policy):
    from operator_core.tools.command import CmdResult

    class NoisyRunner:
        def run_cmd(self, cmd, **kwargs):
            return CmdResult(success=True, exit_code=0, stdout="x" * 50_000)

        def close(self):
            return True

    provider = MockProvider([make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": ["pytest"]})])])
    engine = AgentEngine(
        provider=provider, workspace=temp_workspace, run_log=run_log, policy=policy,
        runner=NoisyRunner(), budget=BudgetConfig(max_context_tokens=200_000),
    )
    assert await engine.run("task") == ExitCode.SUCCESS
    feedback = provider.messages_received[1][-1].content
    assert 3_000 < feedback.count("x") <= 4096
