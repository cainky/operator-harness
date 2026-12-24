"""A single command can't carry a run past its wall-time budget."""

from __future__ import annotations

import asyncio
import sys
import time

import pytest

from operator_core.engine import AgentEngine, BudgetConfig, ExitCode
from operator_core.events import reset_event_counter
from operator_core.policy.engine import Mode, PolicyEngine
from operator_core.provider import CompletionResult, FinishReason
from operator_core.run_log import RunLog
from operator_core.tools.base import ToolResult
from tests.scripted import ScriptedProvider, call, read_events, resp


@pytest.mark.asyncio
@pytest.mark.parametrize("is_finish", [False, True])
async def test_deadline_after_tool_prevents_later_dispatch_or_success(tmp_path, is_finish):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    calls = ([call("finish", {"message": "done"}, "finish")] if is_finish else [
        call("write_file", {"path": "first.txt", "content": "one"}, "first"),
        call("write_file", {"path": "second.txt", "content": "two"}, "second"),
    ])
    provider = ScriptedProvider([resp(*calls)])
    engine = AgentEngine(
        provider=provider, workspace=workspace,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="tool-deadline"),
        policy=PolicyEngine(mode=Mode.NORMAL, interactive=False),
        budget=BudgetConfig(max_wall_time_s=10),
    )
    dispatched = []

    async def expires_during_tool(tool_call):
        dispatched.append(tool_call.name)
        engine._stats.start_time -= 11
        return ToolResult(success=True)

    engine._execute_tool = expires_during_tool
    assert await engine.run("task") == ExitCode.BUDGET_EXCEEDED
    assert engine._budget_reason == "max_wall_time_s"
    assert len(dispatched) == 1


@pytest.mark.asyncio
async def test_cleanup_past_deadline_prevents_success_and_publication(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = ScriptedProvider([resp(call("finish", {"message": "done"}, "finish"))])
    published = []
    engine = AgentEngine(
        provider=provider, workspace=workspace,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="cleanup-deadline"),
        policy=PolicyEngine(mode=Mode.NORMAL, interactive=False),
        budget=BudgetConfig(max_wall_time_s=10),
        finalize_success=lambda: published.append(True),
    )

    def close_after_deadline():
        engine._stats.start_time -= 11
        return True

    engine.runner.close = close_after_deadline
    assert await engine.run("task") == ExitCode.BUDGET_EXCEEDED
    assert engine._budget_reason == "max_wall_time_s"
    assert published == []
    assert read_events(engine.run_log)[-1]["final_message"] == "Run exceeded its wall-time budget"


def test_command_timeout_capped_by_wall_time(tmp_path):
    reset_event_counter()
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "slow.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    exe = "python" if sys.platform == "win32" else "python3"
    provider = ScriptedProvider([
        resp(call("run_cmd", {"cmd": [exe, "slow.py"], "timeout_s": 120}, "t1")),
    ])
    engine = AgentEngine(
        provider=provider, workspace=ws,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="wt"),
        policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        budget=BudgetConfig(max_wall_time_s=3),
    )
    start = time.monotonic()
    code = asyncio.run(engine.run("sleep"))
    assert time.monotonic() - start < 15
    assert code == ExitCode.BUDGET_EXCEEDED


@pytest.mark.asyncio
async def test_command_not_started_if_policy_check_uses_remaining_time(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = ScriptedProvider([resp(call("run_cmd", {"cmd": ["echo", "late"]}, "t1"))])
    engine = AgentEngine(
        provider=provider, workspace=workspace,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="policy-deadline"),
        policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        budget=BudgetConfig(max_wall_time_s=10),
    )
    started = []

    async def policy_expires(*args, **kwargs):
        engine._stats.start_time -= 11
        return None

    monkeypatch.setattr(engine, "_policy_gate", policy_expires)
    monkeypatch.setattr(engine.runner, "run_cmd", lambda **kwargs: started.append(kwargs))
    assert await engine.run("task") == ExitCode.BUDGET_EXCEEDED
    assert started == []


@pytest.mark.parametrize("name,args", [
    ("write_file", {"path": "target.txt", "content": "after\n"}),
    ("delete_file", {"path": "target.txt"}),
    ("apply_patch", {"path": "target.txt", "patch": "@@ -1 +1 @@\n-before\n+after\n"}),
])
@pytest.mark.asyncio
async def test_file_mutation_not_started_after_confirmation_uses_deadline(tmp_path, name, args):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "target.txt"
    target.write_text("before\n", encoding="utf-8")

    async def approve_after_deadline(*_args):
        engine._stats.start_time -= 11
        return True

    engine = AgentEngine(
        provider=ScriptedProvider([resp(call(name, args, "mutation"))]),
        workspace=workspace,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="file-deadline"),
        policy=PolicyEngine(mode=Mode.SAFE, interactive=True),
        budget=BudgetConfig(max_wall_time_s=10),
        confirmation_callback=approve_after_deadline,
    )

    assert await engine.run("task") == ExitCode.BUDGET_EXCEEDED
    assert target.read_text(encoding="utf-8") == "before\n"
    assert engine._budget_reason == "max_wall_time_s"


@pytest.mark.parametrize("stage", ["read_file", "write_file"])
@pytest.mark.asyncio
async def test_queued_file_work_does_not_start_after_deadline(tmp_path, monkeypatch, stage):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "target.txt"
    target.write_text("before", encoding="utf-8")

    reads = []
    if stage == "read_file":
        import operator_core.engine.core as core

        original_read = core.read_file

        def read_file(*args, **kwargs):
            reads.append(True)
            return original_read(*args, **kwargs)

        monkeypatch.setattr(core, "read_file", read_file)
    if stage == "write_file":
        tool = call("write_file", {"path": "target.txt", "content": "after"}, "work")
    else:
        tool = call("read_file", {"path": "target.txt"}, "work")
    engine = AgentEngine(
        provider=ScriptedProvider([resp(tool)]), workspace=workspace,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="queued-deadline"),
        policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        budget=BudgetConfig(max_wall_time_s=10),
    )
    original = engine._call_before_deadline
    called = []

    def expire_on_worker(operation, *args, **kwargs):
        if operation.__name__ == stage:
            engine._stats.start_time -= 11
            called.append(stage)
        return original(operation, *args, **kwargs)

    monkeypatch.setattr(engine, "_call_before_deadline", expire_on_worker)
    assert await engine.run("task") == ExitCode.BUDGET_EXCEEDED
    assert called == [stage]
    assert target.read_text(encoding="utf-8") == "before"
    assert reads == []


@pytest.mark.parametrize("stage,elapsed", [
    ("command", 11), ("check", 11), ("snapshot", 11),
    ("command", 5), ("check", 5),
])
@pytest.mark.asyncio
async def test_queued_runner_and_snapshot_use_remaining_wall_time(tmp_path, stage, elapsed):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import suppress

    from operator_core.tools.command import CmdResult

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    entered, release = threading.Event(), threading.Event()
    queued = asyncio.Event()
    calls = []
    snapshots = []

    class Runner:
        def run_cmd(self, **kwargs):
            calls.append(kwargs)
            return CmdResult(success=True, exit_code=0)

        def close(self):
            return True

    def snapshot():
        snapshots.append(True)
        return workspace

    tool = (call("run_cmd", {"cmd": ["python", "--version"]}, "cmd")
            if stage == "command" else call("finish", {"message": "done"}, "finish"))
    engine = AgentEngine(
        provider=ScriptedProvider([resp(tool)]), workspace=workspace,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="queued-runner"),
        policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        budget=BudgetConfig(max_wall_time_s=10), runner=Runner(),
        done_checks=[["check"]] if stage != "command" else [],
        prepare_check_workspace=snapshot if stage == "snapshot" else None,
    )
    if stage == "snapshot":
        original = engine._run_done_checks

        async def marked():
            queued.set()
            return await original()

        engine._run_done_checks = marked
    else:
        original = engine._run_runner_command

        async def marked(*args, **kwargs):
            queued.set()
            return await original(*args, **kwargs)

        engine._run_runner_command = marked

    loop = asyncio.get_running_loop()
    old_executor = loop._default_executor
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)

    def occupy_worker():
        entered.set()
        release.wait(timeout=5)

    executor.submit(occupy_worker)
    task = None
    try:
        assert entered.wait(timeout=1)
        task = asyncio.create_task(engine.run("task"))
        await asyncio.wait_for(queued.wait(), timeout=2)
        engine._stats.start_time -= elapsed
        release.set()
        result = await asyncio.wait_for(task, timeout=5)
    finally:
        release.set()
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        executor.shutdown(wait=True)
        loop._default_executor = old_executor

    if elapsed == 11:
        assert result == ExitCode.BUDGET_EXCEEDED
        assert calls == []
        assert snapshots == []
    else:
        assert calls and 0 < calls[0]["timeout_s"] <= 5


@pytest.mark.parametrize("stage", ["file", "command", "snapshot"])
@pytest.mark.asyncio
async def test_cancelled_queued_work_does_not_start(tmp_path, stage):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import suppress

    from operator_core.tools.command import CmdResult

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "target.txt"
    target.write_text("before", encoding="utf-8")
    entered, release = threading.Event(), threading.Event()
    queued = asyncio.Event()
    commands, snapshots = [], []

    class Runner:
        def run_cmd(self, **kwargs):
            commands.append(kwargs)
            return CmdResult(success=True, exit_code=0)

        def close(self):
            return True

    def snapshot():
        snapshots.append(True)
        return workspace

    tools = {
        "file": call("write_file", {"path": "target.txt", "content": "after"}, "file"),
        "command": call("run_cmd", {"cmd": ["python", "--version"]}, "command"),
        "snapshot": call("finish", {"message": "done"}, "finish"),
    }
    engine = AgentEngine(
        provider=ScriptedProvider([resp(tools[stage])]), workspace=workspace,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="cancel-queued"),
        policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        budget=BudgetConfig(max_wall_time_s=30),
        runner=Runner(), done_checks=[["check"]] if stage == "snapshot" else [],
        prepare_check_workspace=snapshot if stage == "snapshot" else None,
    )
    method = {"file": "_run_file_tool", "command": "_run_runner_command",
              "snapshot": "_run_done_checks"}[stage]
    original = getattr(engine, method)

    async def marked(*args, **kwargs):
        queued.set()
        return await original(*args, **kwargs)

    setattr(engine, method, marked)
    loop = asyncio.get_running_loop()
    old_executor = loop._default_executor
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)

    def occupy_worker():
        entered.set()
        release.wait(timeout=5)

    executor.submit(occupy_worker)
    task = None
    try:
        assert entered.wait(timeout=1)
        task = asyncio.create_task(engine.run("task"))
        await asyncio.wait_for(queued.wait(), timeout=2)
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
    finally:
        release.set()
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        executor.shutdown(wait=True)
        loop._default_executor = old_executor

    assert target.read_text(encoding="utf-8") == "before"
    assert commands == []
    assert snapshots == []


@pytest.mark.parametrize("cause", ["deadline", "cancellation"])
@pytest.mark.asyncio
async def test_queued_publication_does_not_start_after_run_stops(tmp_path, monkeypatch, cause):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import suppress

    import operator_core.engine.core as core

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    entered, release = threading.Event(), threading.Event()
    queued = asyncio.Event()
    published = []
    loop = asyncio.get_running_loop()
    old_executor = loop._default_executor
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)

    def occupy_worker():
        entered.set()
        release.wait(timeout=5)

    async def before_finalize():
        executor.submit(occupy_worker)
        while not entered.is_set():
            await asyncio.sleep(0.01)

    def publish():
        published.append(True)

    engine = AgentEngine(
        provider=ScriptedProvider([resp(call("finish", {"message": "done"}, "finish"))]),
        workspace=workspace,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="queued-publication"),
        policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        budget=BudgetConfig(max_wall_time_s=10), before_finalize_success=before_finalize,
        finalize_success=publish,
    )
    original = core.run_owned_sync

    async def marked(operation, *args, **kwargs):
        if args and args[0] is publish:
            queued.set()
        return await original(operation, *args, **kwargs)

    monkeypatch.setattr(core, "run_owned_sync", marked)
    task = None
    try:
        task = asyncio.create_task(engine.run("task"))
        await asyncio.wait_for(queued.wait(), timeout=2)
        if cause == "deadline":
            engine._stats.start_time -= 11
        else:
            task.cancel()
            await asyncio.sleep(0.05)
        release.set()
        if cause == "cancellation":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
        else:
            assert await asyncio.wait_for(task, timeout=5) == ExitCode.BUDGET_EXCEEDED
    finally:
        release.set()
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        executor.shutdown(wait=True)
        loop._default_executor = old_executor
    assert published == []


@pytest.mark.asyncio
async def test_slow_provider_is_cancelled_at_wall_time_limit(tmp_path):
    class SlowProvider:
        cancelled = False

        async def chat_completion(self, **kwargs):
            try:
                await asyncio.sleep(5)
            finally:
                self.cancelled = True

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = SlowProvider()
    engine = AgentEngine(
        provider=provider, workspace=workspace,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="provider-deadline"),
        policy=PolicyEngine(mode=Mode.NORMAL, interactive=False),
        budget=BudgetConfig(max_wall_time_s=0.1),
    )
    start = time.monotonic()
    assert await engine.run("wait") == ExitCode.BUDGET_EXCEEDED
    assert time.monotonic() - start < 2
    assert provider.cancelled
    assert engine._budget_reason == "max_wall_time_s"
    assert read_events(engine.run_log)[-1]["final_message"] == "Run exceeded its wall-time budget"


@pytest.mark.asyncio
async def test_provider_timeout_before_run_deadline_is_provider_error(tmp_path):
    class TimedOutProvider:
        async def chat_completion(self, **kwargs):
            raise TimeoutError("provider timeout")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    engine = AgentEngine(
        provider=TimedOutProvider(), workspace=workspace,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="provider-timeout"),
        policy=PolicyEngine(mode=Mode.NORMAL, interactive=False),
        budget=BudgetConfig(max_wall_time_s=5),
    )
    assert await engine.run("wait") == ExitCode.ERROR
    assert engine._budget_reason is None
    assert read_events(engine.run_log)[-1]["final_message"] == "Provider request failed"


@pytest.mark.asyncio
async def test_provider_cannot_return_success_after_suppressing_timeout(tmp_path):
    class IgnoresCancellation:
        async def chat_completion(self, **kwargs):
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                return CompletionResult(content="done", finish_reason=FinishReason.STOP)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    engine = AgentEngine(
        provider=IgnoresCancellation(), workspace=workspace,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="provider-late"),
        policy=PolicyEngine(mode=Mode.NORMAL, interactive=False),
        budget=BudgetConfig(max_wall_time_s=0.1),
    )
    assert await engine.run("wait") == ExitCode.BUDGET_EXCEEDED
    assert read_events(engine.run_log)[-1]["final_message"] == "Run exceeded its wall-time budget"
