"""Runner shutdown retains failures reported by command workers."""

import threading

import pytest

from operator_core.runners._lifecycle import _RunnerLifecycle
from operator_core.runners.native import NativeRunner
from operator_core.runners.wsl import WSLRunner
from operator_core.tools.command import CmdResult


@pytest.mark.parametrize("kind", ["native", "wsl"])
@pytest.mark.parametrize("failure", ["kill_failed", "exception", "malformed", "contradictory"])
def test_unconfirmed_command_cleanup_prevents_runner_reuse_and_confirmation(tmp_path, monkeypatch, kind, failure):
    def execute(**_kwargs):
        if failure == "exception":
            raise RuntimeError("unexpected worker failure")
        if failure == "malformed":
            return object()
        if failure == "contradictory":
            return CmdResult(success=True, exit_code=0, error_code="TIMEOUT")
        return CmdResult(success=False, error_code="KILL_FAILED")

    if kind == "native":
        runner = NativeRunner()
        monkeypatch.setattr("operator_core.runners.native.run_cmd", execute)
    else:
        runner = WSLRunner.__new__(WSLRunner)
        _RunnerLifecycle.__init__(runner)
        monkeypatch.setattr(runner, "_run_cmd", execute)

    if failure == "exception":
        with pytest.raises(RuntimeError, match="unexpected worker failure"):
            runner.run_cmd(["echo"], tmp_path)
    elif failure == "kill_failed":
        assert runner.run_cmd(["echo"], tmp_path).error_code == "KILL_FAILED"
    else:
        runner.run_cmd(["echo"], tmp_path)
    assert runner.run_cmd(["echo"], tmp_path).error_code == "CANCELLED"
    assert runner.close() is False


def test_close_reports_cleanup_failure_from_active_worker(tmp_path, monkeypatch):
    runner = NativeRunner()
    entered = threading.Event()

    def execute(**kwargs):
        entered.set()
        assert kwargs["cancellation_event"].wait(timeout=3)
        return CmdResult(success=False, error_code="KILL_FAILED")

    monkeypatch.setattr("operator_core.runners.native.run_cmd", execute)
    worker = threading.Thread(target=lambda: runner.run_cmd(["echo"], tmp_path))
    worker.start()
    try:
        assert entered.wait(timeout=1)
        assert runner.close() is False
    finally:
        worker.join(timeout=3)
    assert not worker.is_alive()


@pytest.mark.parametrize("kind", ["native", "wsl"])
def test_cleanup_failure_cancels_other_active_commands(tmp_path, monkeypatch, kind):
    if kind == "native":
        runner = NativeRunner()
    else:
        runner = WSLRunner.__new__(WSLRunner)
        _RunnerLifecycle.__init__(runner)
    both_started = threading.Barrier(2, timeout=3)
    results = {}

    def execute(cmd, **_kwargs):
        both_started.wait()
        if cmd[0] == "bad":
            return CmdResult(success=False, error_code="KILL_FAILED")
        assert runner._cancel_event.wait(timeout=3)
        return CmdResult(success=False, error_code="CANCELLED")

    if kind == "native":
        monkeypatch.setattr("operator_core.runners.native.run_cmd", execute)
    else:
        monkeypatch.setattr(runner, "_run_cmd", execute)
    threads = [threading.Thread(target=lambda name=name: results.setdefault(
        name, runner.run_cmd([name], tmp_path)
    )) for name in ("bad", "other")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=4)
    assert all(not thread.is_alive() for thread in threads)
    assert results["bad"].error_code == "KILL_FAILED"
    assert results["other"].error_code == "CANCELLED"
    assert runner.close() is False
