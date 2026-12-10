"""Loop detection: identical steps and alternating 2-step cycles."""

from __future__ import annotations

import asyncio

from operator_core.engine import AgentEngine, BudgetConfig, ExitCode
from operator_core.events import reset_event_counter
from operator_core.policy.engine import Mode, PolicyEngine
from operator_core.run_log import RunLog
from tests.test_spend import ScriptedProvider, call, resp


def _run(tmp_path, steps):
    reset_event_counter()
    ws = tmp_path / "ws"
    ws.mkdir()
    for name in "abc":
        (ws / f"{name}.txt").write_text(name, encoding="utf-8")
    responses = [resp(call("read_file", {"path": f"{p}.txt"}, f"t{i}")) for i, p in enumerate(steps)]
    provider = ScriptedProvider(responses)
    engine = AgentEngine(
        provider=provider, workspace=ws,
        run_log=RunLog(runs_dir=tmp_path / "runs", run_id="loop"),
        policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        budget=BudgetConfig(max_steps=30),
    )
    return asyncio.run(engine.run("read")), provider.i


def test_identical_steps(tmp_path):
    assert _run(tmp_path, "aaaa") == (ExitCode.LOOP_DETECTED, 3)


def test_alternating_cycle(tmp_path):
    assert _run(tmp_path, "ababababab") == (ExitCode.LOOP_DETECTED, 6)


def test_progress_is_not_a_loop(tmp_path):
    code, _ = _run(tmp_path, "abacabcbac")
    assert code == ExitCode.SUCCESS  # falls through to the scripted finish
