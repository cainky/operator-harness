"""Engine cancellation, runner failure and resource cleanup."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from types import SimpleNamespace

import pytest

from operator_core.engine import (
    AgentEngine,
    ExitCode,
)
from tests.process_utils import process_alive
from tests.scripted import MockProvider, make_response, make_tool_call, read_events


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
    assert read_events(run_log)[-1]["final_message"] == "Run resource cleanup failed"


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
    events = read_events(run_log)
    assert any(e["event"] == "error" and e["error_type"] == "kill_failed" for e in events)
    assert "private runner detail" not in str(events)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["lookalike", "mutated", "unicode", "contradictory"])
async def test_invalid_runner_results_are_not_reported_as_command_success(
    temp_workspace, run_log, policy, kind
):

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


class TestCancellationAndCleanup:
    """Cancelled and failed runs still release resources and log a terminal event."""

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
        end = read_events(run_log)[-1]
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
        engine = AgentEngine(
            provider=BlockingProvider(),
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            runner=runner,
        )

        task = asyncio.create_task(engine.run("wait for cancellation"))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert runner.closed
        events = read_events(run_log)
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
        provider = MockProvider([
            make_response(tool_calls=[make_tool_call("read_file", {"path": "x"})])
        ])
        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            runner=runner,
        )
        engine._dispatch_tool = blocked_dispatch

        task = asyncio.create_task(engine.run("cancel tool call"))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert runner.closed
        events = read_events(run_log)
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

        events = read_events(run_log)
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
        events = read_events(run_log)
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
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
            f"pathlib.Path({str(started)!r}).write_text('started')\n"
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
            for event in read_events(run_log)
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
        events = read_events(run_log)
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
        assert read_events(run_log)[-1]["final_message"] == "Cannot continue"
