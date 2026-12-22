"""Done-checks: the engine verifies a finish call before it believes it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from operator_core.engine import AgentEngine, BudgetConfig, ExitCode
from operator_core.engine.checks import CheckFailureSummary
from operator_core.events import reset_event_counter
from operator_core.policy.engine import Mode, PolicyEngine
from operator_core.provider import CompletionResult, FinishReason, ToolCall, Usage
from operator_core.run_log import RunLog
from operator_core.runners import NativeRunner
from operator_core.tools.command import CmdResult


def _call(name: str, args: dict[str, Any], cid: str) -> ToolCall:
    return ToolCall(id=cid, name=name, arguments=args, arguments_raw=json.dumps(args))


def _resp(*calls: ToolCall) -> CompletionResult:
    return CompletionResult(
        content=None, tool_calls=list(calls), finish_reason=FinishReason.TOOL_CALLS,
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


class Scripted:
    def __init__(self, responses):
        self.responses, self.n, self.seen = responses, 0, []

    async def chat_completion(self, messages, tools=None, model="", temperature=0.0,
                              max_tokens=None, tool_choice=None):
        self.seen.append(list(messages))
        r = self.responses[min(self.n, len(self.responses) - 1)]
        self.n += 1
        return r

    async def close(self):
        pass


class FileCheckRunner:
    """Check passes iff `ok.txt` exists in the workspace. Records every command it ran."""

    def __init__(self):
        self.ran: list[list[str]] = []
        self.inner = NativeRunner()

    def run_cmd(self, cmd, workspace_root: Path, **kw):
        self.ran.append(list(cmd))
        if cmd[0] == "check-ok":
            ok = (workspace_root / "ok.txt").exists()
            return CmdResult(success=ok, exit_code=0 if ok else 1,
                             stdout="" if ok else "ok.txt missing\n")
        if cmd[0] == "check-crash":
            raise RuntimeError("boom")
        return self.inner.run_cmd(cmd, workspace_root, **kw)

    def close(self):
        return True


class FalsyRunner(FileCheckRunner):
    def __bool__(self):
        return False


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "w"
    w.mkdir()
    return w


@pytest.fixture
def log(tmp_path):
    reset_event_counter()
    return RunLog(runs_dir=tmp_path / "runs", run_id="t")


def _engine(provider, ws, log, runner, checks, rounds=3):
    return AgentEngine(
        provider=provider, workspace=ws, run_log=log,
        policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        runner=runner, done_checks=checks, max_check_rounds=rounds,
    )


def _end_event(log) -> dict:
    lines = (Path(log.run_dir) / "run.jsonl").read_text(encoding="utf-8").splitlines()
    return next(e for e in map(json.loads, reversed(lines)) if e["event"] == "run_end")


@pytest.mark.asyncio
async def test_failed_check_bounces_model_then_passes(ws, log):
    from operator_core.report import generate_report

    provider = Scripted([
        _resp(_call("finish", {"message": "done 1"}, "a")),
        _resp(_call("write_file", {"path": "ok.txt", "content": "x"}, "b")),
        _resp(_call("finish", {"message": "done 2"}, "c")),
    ])
    runner = FileCheckRunner()
    code = await _engine(provider, ws, log, runner, [["check-ok"]]).run("make ok.txt")
    assert code == ExitCode.SUCCESS
    assert runner.ran.count(["check-ok"]) == 2
    bounce = [m for m in provider.seen[1] if m.role == "tool"][-1]
    assert "NOT DONE" in bounce.content and "ok.txt missing" in bounce.content
    assert _end_event(log)["checks"] == "passed"
    run_report = generate_report(log.run_dir)
    assert run_report.to_dict()["checks"] == "passed"
    assert "done_check_failed (retryable)" in run_report.errors[0]


@pytest.mark.asyncio
async def test_check_feedback_preserves_both_streams_and_marks_omissions(ws, log):
    class NoisyCheck(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            return CmdResult(success=False, exit_code=1,
                             stdout="x" * 3000 + "OUT_TAIL",
                             stderr="y" * 3000 + "ERR_TAIL")

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "a"))])
    engine = _engine(provider, ws, log, NoisyCheck(), [["check-ok"]], rounds=1)
    assert await engine.run("task") == ExitCode.CHECK_FAILED
    feedback = provider.seen[1][-1].content
    assert "OUT_TAIL" in feedback and "ERR_TAIL" in feedback
    assert "stdout truncated" in feedback and "stderr truncated" in feedback


@pytest.mark.asyncio
async def test_check_feedback_redacts_output_and_reports_runner_truncation(ws, log):
    secret = "sk-" + "A" * 32

    class TruncatedCheck(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            return CmdResult(success=False, exit_code=1, stdout=f"diagnostic {secret}",
                             stdout_truncated=True)

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "a"))])
    engine = AgentEngine(provider=provider, workspace=ws, run_log=log,
                         policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
                         runner=TruncatedCheck(), done_checks=[["check-ok"]],
                         max_check_rounds=1, redact_artifacts=True)
    assert await engine.run("task") == ExitCode.CHECK_FAILED
    feedback = provider.seen[1][-1].content
    assert "stdout truncated" in feedback and "REDACTED" in feedback
    assert secret not in feedback
    assert secret not in (Path(log.run_dir) / "run.jsonl").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_check_feedback_redacts_secrets_in_runner_error_code(ws, log):
    secret = "sk-" + "A" * 32

    class FailedCheck(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            return CmdResult(success=False, exit_code=1, error_code=secret)

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "a"))])
    engine = AgentEngine(provider=provider, workspace=ws, run_log=log,
                         policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
                         runner=FailedCheck(), done_checks=[["check-ok"]],
                         max_check_rounds=1, redact_artifacts=True)
    assert await engine.run("task") == ExitCode.CHECK_FAILED
    feedback = provider.seen[1][-1].content
    assert secret not in feedback and "REDACTED" in feedback
    assert secret not in (Path(log.run_dir) / "run.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize(("code", "exit_code", "expected"), [
    ("COMMAND_FAILED", 17, ("COMMAND_FAILED", "exit 17")),
    ("TIMEOUT", None, ("TIMEOUT",)),
    (None, 0, ("runner reported failure", "exit 0")),
])
@pytest.mark.asyncio
async def test_check_feedback_reports_runner_status_without_arguments(ws, log, code, exit_code, expected):
    secret = "private-check-argument-7392"

    class FailedCheck(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            return CmdResult(success=False, exit_code=exit_code, error_code=code,
                             error_message=f"private runner detail {secret}", stderr="diagnostic")

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "a"))])
    engine = _engine(provider, ws, log, FailedCheck(), [["check", secret]], rounds=1)
    assert await engine.run("task") == ExitCode.CHECK_FAILED
    feedback = provider.seen[1][-1].content
    assert all(part in feedback for part in expected)
    assert "diagnostic" in feedback and secret not in feedback
    assert secret not in (Path(log.run_dir) / "run.jsonl").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_native_failed_check_reports_exit_status(ws, log):
    import sys

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "a"))])
    engine = _engine(provider, ws, log, NativeRunner(),
                     [[sys.executable, "-c", "raise SystemExit(17)"]], rounds=1)
    assert await engine.run("task") == ExitCode.CHECK_FAILED
    feedback = provider.seen[1][-1].content
    assert "COMMAND_FAILED" in feedback and "exit 17" in feedback


@pytest.mark.asyncio
async def test_many_failed_checks_keep_bounded_first_and_last_diagnostics(ws, log):
    from operator_core.report import generate_report

    class NoisyChecks(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            self.ran.append(cmd)
            return CmdResult(success=False, exit_code=1, stdout="x" * 1600 + cmd[1])

    checks = [["check", f"diagnostic-{index}"] for index in range(20)]
    runner = NoisyChecks()
    provider = Scripted([_resp(_call("finish", {"message": "done"}, "a"))])
    engine = _engine(provider, ws, log, runner, checks, rounds=0)
    assert await engine.run("task") == ExitCode.CHECK_FAILED
    report = _end_event(log)["final_message"]
    assert len(report.encode("utf-8")) <= 16 * 1024
    assert "diagnostic-0" in report and "diagnostic-19" in report
    assert "omitted" in report
    assert runner.ran == checks
    error = next(event for event in log.read_events() if event.get("error_type") == "done_check_failed")
    logged = error["error_message"]
    assert len(logged.encode("utf-8")) <= 16 * 1024
    assert "diagnostic-0" in logged and "diagnostic-19" in logged
    rendered = generate_report(log.run_dir).format_text()
    assert "diagnostic-0" in rendered and "diagnostic-19" in rendered


def test_check_failure_summary_preserves_unicode_across_boundaries():
    summary = CheckFailureSummary()
    summary.add("a" * 8191 + "🙂")
    assert summary.render() == "a" * 8191 + "🙂"
    summary.add("🙂" * 6000 + "last")
    report = summary.render()
    assert len(report.encode("utf-8")) <= 16 * 1024
    assert report.startswith("a") and report.endswith("last")
    assert "omitted" in report


@pytest.mark.asyncio
async def test_check_error_code_is_bounded_in_feedback(ws, log):
    class LongErrorCode(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            return CmdResult(success=False, exit_code=1, error_code="🙂" * 5000)

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "a"))])
    engine = _engine(provider, ws, log, LongErrorCode(), [["check"]], rounds=1)
    assert await engine.run("task") == ExitCode.CHECK_FAILED
    feedback = provider.seen[1][-1].content
    assert "error code truncated" in feedback
    assert len(feedback.encode("utf-8")) < 1000


@pytest.mark.asyncio
async def test_check_feedback_survives_emergency_compaction(ws, log):
    from operator_core.chat.context import estimate_tool_schemas_tokens

    provider = Scripted([
        _resp(_call("finish", {"message": "x" * 6000}, "a")),
        _resp(_call("write_file", {"path": "ok.txt", "content": "x"}, "b")),
        _resp(_call("finish", {"message": "done"}, "c")),
    ])
    engine = _engine(provider, ws, log, FileCheckRunner(), [["check-ok"]])
    engine.budget.max_context_tokens = estimate_tool_schemas_tokens(engine._get_tool_schemas()) + 700

    assert await engine.run("make ok.txt") == ExitCode.SUCCESS
    assert engine.stats.compactions > 0
    assert any("NOT DONE" in (message.content or "") and "ok.txt missing" in (message.content or "")
               for message in provider.seen[1])
    assert provider.seen[1][-2].tool_calls[0].id == provider.seen[1][-1].tool_call_id == "a"
    assert provider.seen[1][-1].role == "tool"


@pytest.mark.asyncio
async def test_noisy_check_feedback_can_fit_during_emergency_compaction(ws, log):
    from operator_core.chat.context import estimate_tool_schemas_tokens

    class NoisyCheck(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            if (workspace_root / "ok.txt").exists():
                return CmdResult(success=True, exit_code=0)
            return CmdResult(success=False, exit_code=1, stdout="x" * 4000 + "DIAGNOSTIC_END")

    provider = Scripted([
        _resp(_call("finish", {"message": "done"}, "a")),
        _resp(_call("write_file", {"path": "ok.txt", "content": "x"}, "b")),
        _resp(_call("finish", {"message": "done"}, "c")),
    ])
    engine = _engine(provider, ws, log, NoisyCheck(), [["check-ok"]] * 4)
    engine.budget.max_context_tokens = estimate_tool_schemas_tokens(engine._get_tool_schemas()) + 1200
    engine.budget.max_output_tokens = 256

    assert await engine.run("make ok.txt") == ExitCode.SUCCESS
    feedback = provider.seen[1][-1]
    assert feedback.role == "tool" and feedback.name == "finish"
    assert "NOT DONE" in feedback.content and "DIAGNOSTIC_END" in feedback.content
    assert "omitted" in feedback.content.lower()
    assert provider.seen[1][-2].tool_calls[0].id == feedback.tool_call_id == "a"


@pytest.mark.asyncio
async def test_never_passing_check_ends_check_failed_not_success(ws, log):
    provider = Scripted([_resp(_call("finish", {"message": f"done {i}"}, f"f{i}")) for i in range(6)])
    code = await _engine(provider, ws, log, FileCheckRunner(), [["check-ok"]], rounds=2).run("t")
    assert code == ExitCode.CHECK_FAILED
    end = _end_event(log)
    assert end["stop_reason"] == "check_failed" and end["checks"] == "failed"
    assert provider.n == 3  # initial finish + 2 bounces, then stop


@pytest.mark.asyncio
async def test_identical_finish_retries_reach_check_limit(ws, log):
    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    code = await _engine(provider, ws, log, FileCheckRunner(), [["check-ok"]], rounds=3).run("t")
    assert code == ExitCode.CHECK_FAILED
    assert provider.n == 4
    assert _end_event(log)["checks"] == "failed"
    history = provider.seen[-1]
    calls = [call.id for message in history for call in (message.tool_calls or [])]
    results = [message.tool_call_id for message in history if message.role == "tool"]
    assert len(calls) == len(set(calls)) == 3
    assert calls == results


@pytest.mark.asyncio
async def test_check_that_cannot_run_is_a_failure(ws, log):
    provider = Scripted([_resp(_call("finish", {"message": f"d{i}"}, f"f{i}")) for i in range(4)])
    code = await _engine(provider, ws, log, FileCheckRunner(), [["check-crash"]], rounds=0).run("t")
    assert code == ExitCode.ERROR


@pytest.mark.parametrize("failure", ["exit", "exception", "cleanup", "cleanup_mutated"])
@pytest.mark.asyncio
async def test_check_failure_does_not_disclose_arguments(ws, log, failure):
    secret = "private-check-argument-7392"

    class CheckRunner(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            if cmd[0] == "first-check":
                return CmdResult(success=True, exit_code=0)
            if failure == "exception":
                raise RuntimeError("private runner exception")
            if failure.startswith("cleanup"):
                result = CmdResult(success=False, error_code="KILL_FAILED")
                if failure == "cleanup_mutated":
                    result.stdout = 123
                return result
            return CmdResult(success=False, exit_code=1, stdout="diagnostic output")

    provider = Scripted([
        _resp(_call("finish", {"message": "first"}, "a")),
        _resp(_call("finish", {"message": "second"}, "b")),
    ])
    engine = _engine(provider, ws, log, CheckRunner(),
                     [["first-check"], ["second-check", secret]], rounds=1)
    code = await engine.run("task")

    assert code == (ExitCode.CHECK_FAILED if failure == "exit" else ExitCode.ERROR)
    run_text = (Path(log.run_dir) / "run.jsonl").read_text(encoding="utf-8")
    assert secret not in run_text
    assert "Check 2" in run_text
    if failure == "exit":
        feedback = provider.seen[1][-1].content
        assert "Check 2" in feedback
        assert secret not in feedback
        assert "diagnostic output" in feedback


@pytest.mark.asyncio
async def test_no_checks_configured_is_unchanged(ws, log):
    provider = Scripted([_resp(_call("finish", {"message": "d"}, "f"))])
    code = await _engine(provider, ws, log, FileCheckRunner(), None).run("t")
    assert code == ExitCode.SUCCESS
    assert "checks" not in _end_event(log)


@pytest.mark.asyncio
async def test_abort_before_checks_records_not_run(ws, log):
    from operator_core.report import generate_report

    provider = Scripted([_resp(_call("abort", {"reason": "cannot proceed"}, "a"))])
    runner = FileCheckRunner()
    assert await _engine(provider, ws, log, runner, [["check-ok"]]).run("task") == ExitCode.MODEL_ABORT
    assert runner.ran == []
    assert _end_event(log)["checks"] == "not_run"
    report = generate_report(log.run_dir)
    assert report.to_dict()["checks"] == "not_run"
    assert "Checks:   NOT RUN" in report.format_text()


@pytest.mark.asyncio
async def test_all_checks_must_pass(ws, log):
    (ws / "ok.txt").write_text("x")
    provider = Scripted([_resp(_call("finish", {"message": "d"}, "f"))])
    code = await _engine(provider, ws, log, FileCheckRunner(),
                         [["check-ok"], ["check-crash"]], rounds=0).run("t")
    assert code == ExitCode.ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [{"error_code": "TIMEOUT"}, {"error_message": "runner problem"}])
async def test_runner_error_cannot_pass_even_with_success_and_zero_exit(ws, log, error):
    from operator_core.report import generate_report

    class InconsistentRunner(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            return CmdResult(success=True, exit_code=0, **error)

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    engine = _engine(provider, ws, log, InconsistentRunner(), [["check-ok"]], rounds=0)

    assert await engine.run("t") == ExitCode.ERROR
    assert _end_event(log)["checks"] == "failed"
    assert "invalid result" in _end_event(log)["final_message"]
    assert any("invalid result" in item and "cleanup was not confirmed" in item
               for item in generate_report(log.run_dir).errors)


@pytest.mark.asyncio
@pytest.mark.parametrize("success,exit_code", [(True, False), (1, 0)])
async def test_non_boolean_success_or_boolean_exit_cannot_pass(ws, log, success, exit_code):
    from types import SimpleNamespace

    class MalformedResultRunner(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            return SimpleNamespace(success=success, exit_code=exit_code,
                                   error_code=None, error_message=None, stdout="", stderr="")

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    engine = _engine(provider, ws, log, MalformedResultRunner(), [["check-ok"]], rounds=0)
    assert await engine.run("t") == ExitCode.ERROR
    assert _end_event(log)["checks"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("result_kind", ["none", "mapping", "lookalike", "mutated"])
async def test_malformed_runner_result_fails_check_without_crashing(ws, log, result_kind):
    from types import SimpleNamespace

    class MalformedRunner(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            fields = dict(success=True, exit_code=0, error_code=None,
                          error_message=None, stdout="", stderr="")
            if result_kind == "mutated":
                result = CmdResult(success=False, exit_code=1)
                result.stdout = 123
                return result
            return {"none": None, "mapping": fields, "lookalike": SimpleNamespace(**fields)}[result_kind]

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    engine = _engine(provider, ws, log, MalformedRunner(), [["check-ok"]], rounds=2)
    assert await engine.run("t") == ExitCode.ERROR
    assert provider.n == 1
    end = _end_event(log)
    assert end["checks"] == "failed"
    assert "invalid result" in end["final_message"]


@pytest.mark.parametrize("success,exit_code", [(True, False), (1, 0)])
def test_command_result_does_not_coerce_malformed_success(success, exit_code):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        CmdResult(success=success, exit_code=exit_code)


@pytest.mark.asyncio
@pytest.mark.parametrize("falsy_check_runner", [False, True])
async def test_explicit_falsy_runners_are_not_replaced(ws, log, falsy_check_runner):
    (ws / "ok.txt").write_text("x")
    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    work_runner = FileCheckRunner() if falsy_check_runner else FalsyRunner()
    check_runner = FalsyRunner() if falsy_check_runner else None
    engine = AgentEngine(
        provider=provider, workspace=ws, run_log=log,
        policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        runner=work_runner, check_runner=check_runner, done_checks=[["check-ok"]],
    )
    assert engine.runner is work_runner
    assert engine.check_runner is (check_runner if check_runner is not None else work_runner)
    assert await engine.run("t") == ExitCode.SUCCESS
    assert engine.check_runner.ran == [["check-ok"]]


@pytest.mark.parametrize("checks", [
    "check-ok", ["check-ok"], [[]], [[""]], [["ok", None]], [["bad\x00name"]],
    [["bad\ud800name"]], [123],
])
def test_malformed_completion_check_config_is_rejected(ws, log, checks):
    with pytest.raises(ValueError, match="done_checks"):
        _engine(Scripted([]), ws, log, FileCheckRunner(), checks)


@pytest.mark.parametrize("field,value", [
    ("max_check_rounds", -1), ("max_check_rounds", True), ("max_check_rounds", 1.5),
    ("check_timeout_s", 0), ("check_timeout_s", -1), ("check_timeout_s", True),
    ("check_timeout_s", float("nan")), ("check_timeout_s", float("inf")),
])
def test_invalid_completion_check_limits_are_rejected(ws, log, field, value):
    with pytest.raises(ValueError, match=field):
        AgentEngine(provider=Scripted([]), workspace=ws, run_log=log,
                    policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
                    **{field: value})


@pytest.mark.asyncio
async def test_checks_copy_input_and_allow_empty_non_executable_arguments(ws, log):
    (ws / "ok.txt").write_text("x")
    checks = [["check-ok", ""]]
    runner = FileCheckRunner()
    engine = _engine(Scripted([_resp(_call("finish", {"message": "done"}, "f"))]),
                     ws, log, runner, checks)
    checks[0][0] = "wrong-command"
    checks.clear()
    assert await engine.run("t") == ExitCode.SUCCESS
    assert runner.ran == [["check-ok", ""]]


@pytest.mark.asyncio
async def test_real_subprocess_check_through_native_runner(ws, log):
    import sys
    script = "import pathlib,sys; sys.exit(0 if pathlib.Path('ok.txt').exists() else 3)"
    provider = Scripted([
        _resp(_call("finish", {"message": "early"}, "a")),
        _resp(_call("write_file", {"path": "ok.txt", "content": "x"}, "b")),
        _resp(_call("finish", {"message": "really done"}, "c")),
    ])
    code = await _engine(provider, ws, log, NativeRunner(), [[sys.executable, "-c", script]]).run("t")
    assert code == ExitCode.SUCCESS
    assert provider.n == 3


@pytest.mark.asyncio
async def test_expired_budget_does_not_run_checks(ws, log):
    import time

    runner = FileCheckRunner()
    engine = _engine(Scripted([]), ws, log, runner, [["check-ok"]])
    engine._stats.start_time = time.monotonic() - engine.budget.max_wall_time_s - 1
    assert "wall-time" in await engine._run_done_checks()
    assert runner.ran == []
    assert engine._exit_code == ExitCode.BUDGET_EXCEEDED
    assert engine._budget_reason == "max_wall_time_s"
    assert engine._checks_outcome == "failed"


@pytest.mark.asyncio
async def test_check_timeout_never_exceeds_remaining_wall_budget(ws, log):
    import time

    class CapturingRunner(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            self.timeout_s = kw["timeout_s"]
            return CmdResult(success=True, exit_code=0)

    runner = CapturingRunner()
    engine = _engine(Scripted([]), ws, log, runner, [["check-ok"]])
    engine._stats.start_time = time.monotonic() - engine.budget.max_wall_time_s + 0.5
    assert await engine._run_done_checks() is None
    assert 0 < runner.timeout_s <= 0.5


@pytest.mark.asyncio
async def test_check_exception_after_deadline_reports_unconfirmed_cleanup(ws, log):
    class SlowFailure(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            engine._stats.start_time -= engine.budget.max_wall_time_s + 1
            raise RuntimeError("check failed after deadline")

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    engine = _engine(provider, ws, log, SlowFailure(), [["check-ok"]], rounds=0)
    assert await engine.run("t") == ExitCode.ERROR
    assert "cleanup was not confirmed" in _end_event(log)["final_message"]


@pytest.mark.asyncio
async def test_cleanup_failure_marks_checks_failed(ws, log):
    from operator_core.report import generate_report

    class CleanupFailure(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            return CmdResult(success=False, error_code="KILL_FAILED")

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    code = await _engine(provider, ws, log, CleanupFailure(), [["check-ok"]]).run("t")
    assert code == ExitCode.ERROR
    assert _end_event(log)["checks"] == "failed"
    error = next(event for event in log.read_events() if event.get("error_type") == "done_check_failed")
    assert error["recoverable"] is False
    assert any("cleanup was not confirmed" in item for item in generate_report(log.run_dir).errors)


@pytest.mark.asyncio
async def test_fatal_check_keeps_previous_check_diagnostics(ws, log):
    from operator_core.report import generate_report

    class Runner(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            if cmd[0] == "first-check":
                return CmdResult(success=False, exit_code=1, stdout="first diagnostic")
            return CmdResult(success=False, error_code="KILL_FAILED", error_message="private detail")

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    assert await _engine(provider, ws, log, Runner(), [["first-check"], ["second-check"]]).run("t") == ExitCode.ERROR
    error = next(event for event in log.read_events() if event.get("error_type") == "done_check_failed")
    assert error["recoverable"] is False
    assert "first diagnostic" in error["error_message"] and "Check 2" in error["error_message"]
    assert "cleanup was not confirmed" in error["error_message"]
    assert "private detail" not in (log.run_dir / "run.jsonl").read_text(encoding="utf-8")
    assert "first diagnostic" in generate_report(log.run_dir).errors[0]


@pytest.mark.asyncio
async def test_check_deadline_keeps_previous_check_diagnostics(ws, log):
    from operator_core.report import generate_report

    class Runner(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            if cmd[0] == "first-check":
                return CmdResult(success=False, exit_code=1, stdout="first diagnostic")
            engine._stats.start_time -= engine.budget.max_wall_time_s + 1
            return CmdResult(success=True, exit_code=0)

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    engine = _engine(provider, ws, log, Runner(), [["first-check"], ["second-check"]])
    assert await engine.run("t") == ExitCode.BUDGET_EXCEEDED
    error = next(event for event in log.read_events() if event.get("error_type") == "done_check_failed")
    assert error["recoverable"] is False
    assert "first diagnostic" in error["error_message"] and "wall-time" in error["error_message"]
    assert "first diagnostic" in generate_report(log.run_dir).errors[0]


@pytest.mark.asyncio
async def test_failed_finish_dispatch_does_not_complete(ws, log, monkeypatch):
    from operator_core.tools.base import ToolResult

    provider = Scripted([
        _resp(_call("finish", {"message": "first"}, "a")),
        _resp(_call("finish", {"message": "second"}, "b")),
    ])
    runner = FileCheckRunner()
    engine = _engine(provider, ws, log, runner, [["check-ok"]], rounds=0)
    original = engine._execute_tool
    calls = 0

    async def fail_first(call):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ToolResult(success=False, error_code="TOOL_EXCEPTION")
        return await original(call)

    monkeypatch.setattr(engine, "_execute_tool", fail_first)
    (ws / "ok.txt").write_text("x")
    assert await engine.run("t") == ExitCode.SUCCESS
    assert provider.n == 2
    assert runner.ran == [["check-ok"]]


@pytest.mark.parametrize("name,args", [
    ("need_input", {"question": "What next?"}),
    ("abort", {"reason": "Cannot continue"}),
])
@pytest.mark.asyncio
async def test_failed_stop_dispatch_does_not_end_run(ws, log, monkeypatch, name, args):
    from operator_core.tools.base import ToolResult

    provider = Scripted([
        _resp(_call(name, args, "a")),
        _resp(_call("finish", {"message": "done"}, "b")),
    ])
    engine = _engine(provider, ws, log, FileCheckRunner(), None)
    original = engine._execute_tool

    async def fail_first(call):
        if call.id == "a":
            return ToolResult(success=False, error_code="TOOL_EXCEPTION")
        return await original(call)

    monkeypatch.setattr(engine, "_execute_tool", fail_first)
    assert await engine.run("t") == ExitCode.SUCCESS
    assert provider.n == 2


@pytest.mark.asyncio
async def test_checks_use_separate_runner(ws, log):
    (ws / "ok.txt").write_text("x")
    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    work_runner = FileCheckRunner()
    check_runner = FileCheckRunner()
    engine = _engine(provider, ws, log, work_runner, [["check-ok"]])
    engine.check_runner = check_runner
    assert await engine.run("t") == ExitCode.SUCCESS
    assert work_runner.ran == []
    assert check_runner.ran == [["check-ok"]]


@pytest.mark.parametrize("outcome", [None, False, 0, 1, "ok"])
@pytest.mark.asyncio
async def test_signer_cleanup_must_confirm_before_publication(ws, log, outcome):
    from operator_core.paycheck_signer import PaycheckSigner

    class Signer(PaycheckSigner):
        def __init__(self):
            pass

        def close(self):
            return outcome

    published = []
    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    engine = _engine(provider, ws, log, FileCheckRunner(), None)
    engine.signer = Signer()
    engine.finalize_success = lambda: published.append(True)

    assert await engine.run("task") == ExitCode.ERROR
    assert not published
    assert _end_event(log)["final_message"] == "Run resource cleanup failed"


@pytest.mark.asyncio
async def test_confirmed_signer_cleanup_allows_publication(ws, log):
    from operator_core.paycheck_signer import PaycheckSigner

    class Signer(PaycheckSigner):
        def __init__(self):
            pass

        def close(self):
            return True

    published = []
    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    engine = _engine(provider, ws, log, FileCheckRunner(), None)
    engine.signer = Signer()
    engine.finalize_success = lambda: published.append(True)
    assert await engine.run("task") == ExitCode.SUCCESS
    assert published == [True]


@pytest.mark.asyncio
async def test_isolated_patch_is_exactly_the_checked_candidate(ws, log, tmp_path):
    import subprocess

    from operator_core.isolated_workspace import IsolatedWorkspace

    (ws / "file.txt").write_text("original\n", encoding="utf-8")
    patch = tmp_path / "verified.patch"

    class CheckContent(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            passed = (workspace_root / "file.txt").read_text(encoding="utf-8") == "verified\n"
            return CmdResult(success=passed, exit_code=0 if passed else 1)

    with IsolatedWorkspace(ws) as isolated:
        (isolated.work / "file.txt").write_text("verified\n", encoding="utf-8")

        async def mutate_during_provider_cleanup():
            (isolated.work / "file.txt").write_text("after-check\n", encoding="utf-8")

        engine = AgentEngine(
            provider=Scripted([_resp(_call("finish", {"message": "done"}, "f"))]),
            workspace=isolated.work, run_log=log,
            policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
            runner=FileCheckRunner(), check_runner=CheckContent(), done_checks=[["check"]],
            prepare_check_workspace=isolated.snapshot_for_checks,
            before_finalize_success=mutate_during_provider_cleanup,
            finalize_success=lambda: isolated.finalize_patch(patch),
        )
        assert await engine.run("task") == ExitCode.SUCCESS

    subprocess.run(["git", "apply", str(patch)], cwd=ws, check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert (ws / "file.txt").read_text(encoding="utf-8") == "verified\n"


@pytest.mark.asyncio
async def test_cancelled_inflight_publication_finishes_before_workspace_cleanup(ws, log, tmp_path):
    import asyncio
    import subprocess
    import threading
    from contextlib import suppress

    from operator_core.isolated_workspace import IsolatedWorkspace

    entered, release = threading.Event(), threading.Event()
    patch = tmp_path / "cancelled-publication.patch"
    with IsolatedWorkspace(ws) as isolated:
        (isolated.work / "ok.txt").write_text("verified", encoding="utf-8")

        def publish():
            entered.set()
            release.wait(timeout=5)
            isolated.finalize_patch(patch)

        engine = AgentEngine(
            provider=Scripted([_resp(_call("finish", {"message": "done"}, "f"))]),
            workspace=isolated.work, run_log=log,
            policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
            runner=FileCheckRunner(), done_checks=[["check-ok"]],
            prepare_check_workspace=isolated.snapshot_for_checks, finalize_success=publish,
        )
        task = asyncio.create_task(engine.run("task"))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            task.cancel()
            await asyncio.sleep(0.05)
            assert not task.done()
            assert isolated.root.exists()
        finally:
            release.set()
            with suppress(asyncio.CancelledError):
                await task
        assert patch.is_file()
        assert _end_event(log)["final_message"] == "Run cancelled"

    subprocess.run(["git", "apply", str(patch)], cwd=ws, check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert (ws / "ok.txt").read_text(encoding="utf-8") == "verified"


@pytest.mark.asyncio
async def test_isolated_check_retry_refreshes_the_snapshot(ws, log, tmp_path):
    import subprocess

    from operator_core.isolated_workspace import IsolatedWorkspace

    patch = tmp_path / "retry.patch"
    provider = Scripted([
        _resp(_call("finish", {"message": "early"}, "a")),
        _resp(_call("write_file", {"path": "ok.txt", "content": "fixed"}, "b")),
        _resp(_call("finish", {"message": "done"}, "c")),
    ])
    with IsolatedWorkspace(ws) as isolated:
        check_runner = FileCheckRunner()
        engine = AgentEngine(
            provider=provider, workspace=isolated.work, run_log=log,
            policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
            runner=FileCheckRunner(), check_runner=check_runner, done_checks=[["check-ok"]],
            prepare_check_workspace=isolated.snapshot_for_checks,
            finalize_success=lambda: isolated.finalize_patch(patch),
        )
        assert await engine.run("task") == ExitCode.SUCCESS
        assert check_runner.ran == [["check-ok"], ["check-ok"]]

    subprocess.run(["git", "apply", str(patch)], cwd=ws, check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert (ws / "ok.txt").read_text(encoding="utf-8") == "fixed"


@pytest.mark.asyncio
async def test_check_snapshot_failure_cannot_publish(ws, log):
    runner = FileCheckRunner()
    published = []

    def fail_snapshot():
        raise OSError("cannot copy workspace")

    engine = AgentEngine(
        provider=Scripted([_resp(_call("finish", {"message": "done"}, "f"))]),
        workspace=ws, run_log=log, policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        runner=runner, done_checks=[["check-ok"]], max_check_rounds=0,
        prepare_check_workspace=fail_snapshot, finalize_success=lambda: published.append(True),
    )
    assert await engine.run("task") == ExitCode.CHECK_FAILED
    assert _end_event(log)["checks"] == "failed"
    assert runner.ran == []
    assert published == []


@pytest.mark.asyncio
async def test_cancelled_snapshot_finishes_before_runner_cleanup(ws, log):
    import asyncio
    import threading
    from contextlib import suppress

    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    closed = threading.Event()
    published = []

    class TrackingRunner(FileCheckRunner):
        def close(self):
            closed.set()
            return True

    def snapshot():
        entered.set()
        release.wait(timeout=5)
        finished.set()
        return ws

    runner = TrackingRunner()
    engine = AgentEngine(
        provider=Scripted([_resp(_call("finish", {"message": "done"}, "f"))]),
        workspace=ws, run_log=log, policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        runner=runner, done_checks=[["check-ok"]],
        prepare_check_workspace=snapshot, finalize_success=lambda: published.append(True),
    )
    task = asyncio.create_task(engine.run("task"))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        assert not finished.is_set(), "snapshot blocked the event loop"
        task.cancel()
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
        assert not closed.is_set()
    finally:
        release.set()
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    assert finished.is_set()
    assert closed.is_set()
    assert runner.ran == []
    assert published == []
    assert _end_event(log)["checks"] == "interrupted"


@pytest.mark.parametrize("is_check", [False, True])
@pytest.mark.asyncio
async def test_cancel_waits_for_command_worker_after_runner_close(ws, log, is_check):
    import asyncio
    import threading
    from contextlib import suppress

    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    finished = threading.Event()

    class BlockingRunner(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            entered.set()
            release.wait(timeout=5)
            finished.set()
            return CmdResult(success=True, exit_code=0)

        def close(self):
            closed.set()
            return True

    call = _call("finish", {"message": "done"}, "f") if is_check else _call(
        "run_cmd", {"cmd": ["echo", "hello"]}, "c"
    )
    engine = _engine(Scripted([_resp(call)]), ws, log, BlockingRunner(),
                     [["check-ok"]] if is_check else [])
    task = asyncio.create_task(engine.run("task"))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        assert await asyncio.to_thread(closed.wait, 3)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
    finally:
        release.set()
        with suppress(asyncio.CancelledError):
            await task
    assert finished.is_set()
    assert _end_event(log)["stop_reason"] == "error"
    if is_check:
        assert _end_event(log)["checks"] == "interrupted"
    else:
        assert "checks" not in _end_event(log)


@pytest.mark.parametrize("fail_interruption_log", [False, True])
@pytest.mark.asyncio
async def test_cancelled_check_retains_prior_redacted_diagnostics(ws, log, monkeypatch, fail_interruption_log):
    import asyncio
    import threading

    from operator_core.report import generate_report

    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    secret = "ghp_" + "A" * 36

    class Runner(FileCheckRunner):
        def run_cmd(self, cmd, workspace_root, **kw):
            if cmd[0] == "first-check":
                return CmdResult(success=False, exit_code=1, stdout=f"prior diagnostic {secret}")
            entered.set()
            release.wait(timeout=5)
            finished.set()
            return CmdResult(success=True, exit_code=0)

        def close(self):
            release.set()
            return True

    engine = AgentEngine(provider=Scripted([_resp(_call("finish", {"message": "done"}, "f"))]),
                         workspace=ws, run_log=log, policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
                         runner=Runner(), done_checks=[["first-check"], ["second-check"]],
                         redact_artifacts=True)
    if fail_interruption_log:
        original_write = log.write

        def write(event):
            if getattr(event, "error_type", None) == "done_check_interrupted":
                raise OSError("simulated log failure")
            return original_write(event)

        monkeypatch.setattr(log, "write", write)
    task = asyncio.create_task(engine.run("task"))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert finished.is_set()
    assert _end_event(log)["checks"] == "interrupted"
    if fail_interruption_log:
        assert all(event.get("error_type") != "done_check_interrupted" for event in log.read_events())
        return
    event = next(event for event in log.read_events() if event.get("error_type") == "done_check_interrupted")
    assert event["recoverable"] is False and "prior diagnostic" in event["error_message"]
    assert "[REDACTED" in event["error_message"] and secret not in event["error_message"]
    assert "prior diagnostic" in generate_report(log.run_dir).format_text()


@pytest.mark.asyncio
async def test_snapshot_past_deadline_never_starts_check_or_publishes(ws, log):
    runner = FileCheckRunner()
    published = []

    def snapshot():
        engine._stats.start_time -= 11
        return ws

    engine = AgentEngine(
        provider=Scripted([_resp(_call("finish", {"message": "done"}, "f"))]),
        workspace=ws, run_log=log, policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        runner=runner, done_checks=[["check-ok"]], budget=BudgetConfig(max_wall_time_s=10),
        prepare_check_workspace=snapshot, finalize_success=lambda: published.append(True),
    )
    assert await engine.run("task") == ExitCode.BUDGET_EXCEEDED
    assert runner.ran == []
    assert published == []
    assert _end_event(log)["checks"] == "failed"


@pytest.mark.asyncio
async def test_failed_finalization_cannot_log_success(ws, log):
    (ws / "ok.txt").write_text("x")
    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    engine = _engine(provider, ws, log, FileCheckRunner(), [["check-ok"]])

    def fail_export():
        raise OSError("patch cannot be published")

    engine.finalize_success = fail_export
    assert await engine.run("t") == ExitCode.ERROR
    assert _end_event(log)["stop_reason"] != "success"


@pytest.mark.asyncio
async def test_empty_directory_finalization_reports_actionable_error(ws, log, tmp_path):
    from operator_core.isolated_workspace import IsolatedWorkspace

    target = tmp_path / "result.patch"
    with IsolatedWorkspace(ws) as isolated:
        (isolated.work / "empty").mkdir()
        provider = Scripted([_resp(_call("finish", {"message": "done"}, "finish"))])
        engine = _engine(provider, isolated.work, log, FileCheckRunner(), None)
        engine.finalize_success = lambda: isolated.finalize_patch(target)

        assert await engine.run("task") == ExitCode.ERROR
        assert not target.exists()
        assert "empty-directory changes" in _end_event(log)["final_message"]


@pytest.mark.asyncio
async def test_unrepresentable_permissions_finalization_reports_error(ws, log):
    from operator_core.isolated_workspace import UnrepresentablePermissionsError

    provider = Scripted([_resp(_call("finish", {"message": "done"}, "finish"))])
    engine = _engine(provider, ws, log, FileCheckRunner(), None)

    def fail_export():
        raise UnrepresentablePermissionsError("Git patches cannot represent these permission changes.")

    engine.finalize_success = fail_export
    assert await engine.run("task") == ExitCode.ERROR
    assert "permission changes" in _end_event(log)["final_message"]


@pytest.mark.asyncio
async def test_unexpected_engine_failure_closes_runner(ws, log, monkeypatch):
    class ClosingRunner(FileCheckRunner):
        closed = False

        def close(self):
            self.closed = True
            return True

    runner = ClosingRunner()
    engine = _engine(Scripted([]), ws, log, runner, None)

    def fail_schema():
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(engine, "_get_tool_schemas", fail_schema)
    with pytest.raises(RuntimeError, match="unexpected failure"):
        await engine.run("t")
    assert runner.closed
    assert _end_event(log)["stop_reason"] != "success"


@pytest.mark.asyncio
async def test_invalid_mutated_budget_closes_owned_resources(ws, log):
    class ClosingRunner(FileCheckRunner):
        closed = 0

        def close(self):
            self.closed += 1
            return True

    class Signer:
        closed = 0

        def close(self):
            self.closed += 1
            return True

    runner, check_runner, signer = ClosingRunner(), ClosingRunner(), Signer()
    engine = AgentEngine(provider=Scripted([]), workspace=ws, run_log=log,
                         policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
                         runner=runner, check_runner=check_runner, signer=signer)
    engine.budget.max_context_tokens = 0

    with pytest.raises(ValueError, match="max_context_tokens"):
        await engine.run("task")
    assert (runner.closed, check_runner.closed, signer.closed) == (1, 1, 1)
    end = _end_event(log)
    assert end["stop_reason"] == "error" and end["wall_time_s"] < 5
    with pytest.raises(RuntimeError, match="only one run"):
        await engine.run("task")


@pytest.mark.asyncio
async def test_engine_cannot_be_reused_after_its_runner_is_closed(ws, log):
    provider = Scripted([_resp(_call("finish", {"message": "done"}, "f"))])
    engine = _engine(provider, ws, log, FileCheckRunner(), None)
    assert await engine.run("first") == ExitCode.SUCCESS
    with pytest.raises(RuntimeError, match="only one run"):
        await engine.run("second")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_engine_retries_real_docker_cleanup_without_publishing(ws, log, monkeypatch):
    import operator_core.runners.docker.runner as docker_runner
    from operator_core.runners.docker import DockerRunner
    from operator_core.runners.docker.detect import docker_available

    if not docker_available():
        pytest.skip("Docker daemon unavailable")
    runner = DockerRunner(allow_root=True)
    container_id = runner._ensure_container(ws)
    remove = docker_runner.rm_container
    attempts = []

    def fail_once(*args, **kwargs):
        attempts.append(args[0])
        return False if len(attempts) == 1 else remove(*args, **kwargs)

    monkeypatch.setattr(docker_runner, "rm_container", fail_once)
    published = []
    engine = _engine(Scripted([_resp(_call("finish", {"message": "done"}, "f"))]),
                     ws, log, runner, [])
    engine.finalize_success = lambda: published.append(True)
    try:
        assert await engine.run("task") == ExitCode.ERROR
        assert attempts == [container_id, container_id]
        assert runner._container_id is None and not published
    finally:
        runner.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_isolated_real_docker_run_and_readonly_check(ws, log, tmp_path):
    import os
    import sys

    from operator_core.isolated_workspace import IsolatedWorkspace
    from operator_core.runners.docker import DockerRunner
    from operator_core.runners.docker.detect import docker_available

    if not docker_available():
        pytest.skip("Docker daemon unavailable")
    (ws / "original.txt").write_text("original")
    user = "65534:65534" if sys.platform == "win32" or os.getuid() == 0 else None
    edit = "from pathlib import Path; Path('created.txt').write_text('done')"
    verify = (
        "from pathlib import Path; "
        "assert Path('created.txt').read_text() == 'done'; "
        "exec(\"try:\\n Path('created.txt').write_text('bad')\\n"
        "except OSError:\\n pass\\nelse:\\n raise AssertionError('writable')\")"
    )
    provider = Scripted([
        _resp(_call("run_cmd", {"cmd": ["python", "--version"]}, "a")),
        _resp(_call("finish", {"message": "done"}, "b")),
    ])
    with IsolatedWorkspace(ws) as isolated:
        work_runner = DockerRunner(user=user)
        check_runner = DockerRunner(user=user, readonly_workspace=True)
        result = work_runner.run_cmd(["python", "-c", edit], isolated.work)
        assert result.success, result
        engine = _engine(provider, isolated.work, log, work_runner, [["python", "-c", verify]])
        engine.check_runner = check_runner
        engine.prepare_check_workspace = isolated.snapshot_for_checks
        engine.finalize_success = lambda: isolated.finalize_patch(tmp_path / "result.patch")
        assert await engine.run("create a file") == ExitCode.SUCCESS
    assert not (ws / "created.txt").exists()
    assert b"created.txt" in (tmp_path / "result.patch").read_bytes()
