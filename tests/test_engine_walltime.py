"""A single command can't carry a run past its wall-time budget."""

from __future__ import annotations

import asyncio
import sys
import time

from operator_core.engine import AgentEngine, BudgetConfig, ExitCode
from operator_core.events import reset_event_counter
from operator_core.policy.engine import Mode, PolicyEngine
from operator_core.run_log import RunLog
from tests.test_spend import ScriptedProvider, call, resp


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
