"""Hash-chained run log: any change to run.jsonl after the harness wrote it is caught."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from operator_core import chain
from operator_core.cli import app
from operator_core.engine import AgentEngine, BudgetConfig
from operator_core.events import RunEndEvent, RunStartEvent, reset_event_counter
from operator_core.policy.engine import Mode, PolicyEngine
from operator_core.run_log import RunLog
from operator_core.verify import verify_run
from tests.test_spend import ScriptedProvider, call, resp


def _sealed_log(tmp_path: Path) -> RunLog:
    reset_event_counter()
    log = RunLog(runs_dir=tmp_path / "runs", run_id="r1")
    log.write(RunStartEvent(run_id="r1", schema_version="1.0", mode="normal", model="m",
                            workspace_root=str(tmp_path)))
    log.write(RunEndEvent(run_id="r1", stop_reason="success", total_steps=1,
                          total_tool_calls=0, total_tokens=0, wall_time_s=0.1))
    log.seal()
    return log


def _lines(log: RunLog) -> list[str]:
    return (log.run_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()


def _put(log: RunLog, lines: list[str]) -> None:
    (log.run_dir / "run.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_untouched_log_verifies(tmp_path):
    log = _sealed_log(tmp_path)
    report = verify_run(log.run_dir)
    assert report.ok and report.chain_status == "verified"
    assert report.chain_head == log.chain_head


@pytest.mark.parametrize("tamper", ["edit", "delete", "reorder", "append", "blank_out"])
def test_any_change_is_caught(tmp_path, tamper):
    log = _sealed_log(tmp_path)
    lines = _lines(log)
    if tamper == "edit":
        lines[1] = lines[1].replace('"success"', '"error"')
    elif tamper == "delete":
        del lines[0]
    elif tamper == "reorder":
        lines.reverse()
    elif tamper == "append":
        lines.append(lines[-1])
    else:
        lines = []
    _put(log, lines)
    report = verify_run(log.run_dir)
    assert not report.ok
    assert report.chain_status == "mismatch"


def test_crlf_line_endings_do_not_matter(tmp_path):
    log = _sealed_log(tmp_path)
    raw = (log.run_dir / "run.jsonl").read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    (log.run_dir / "run.jsonl").write_bytes(raw)
    assert verify_run(log.run_dir).chain_status == "verified"


def test_deleted_anchor_never_looks_clean(tmp_path, monkeypatch):
    """Tamper, then delete the anchor: verify must not report a clean OK."""
    log = _sealed_log(tmp_path)
    _put(log, [ln.replace('"success"', '"error"') for ln in _lines(log)])
    monkeypatch.setenv(chain.ANCHOR_DIR_ENV, str(tmp_path / "empty"))
    lax = verify_run(log.run_dir)
    assert lax.chain_status == "unanchored"
    assert any("Integrity NOT checked" in str(i) for i in lax.warnings)
    assert "integrity NOT verified" in lax.format_text()
    assert "  OK (" not in lax.format_text()
    assert not verify_run(log.run_dir, strict=True).ok


def test_failed_write_does_not_poison_chain(tmp_path):
    log = _sealed_log(tmp_path)
    before = log.chain_head
    (log.run_dir / "run.jsonl").unlink()
    (log.run_dir / "run.jsonl").mkdir()  # next append fails
    with pytest.raises(OSError):
        log.write(RunEndEvent(run_id="r1", stop_reason="error", total_steps=1,
                              total_tool_calls=0, total_tokens=0, wall_time_s=0.1))
    assert log.chain_head == before


def test_expect_head_overrides_anchor(tmp_path):
    log = _sealed_log(tmp_path)
    assert verify_run(log.run_dir, expect_head=log.chain_head.upper()).chain_status == "verified"
    report = verify_run(log.run_dir, expect_head="0" * 64)
    assert not report.ok and report.chain_status == "mismatch"


def test_unsafe_run_id_cannot_escape_anchor_dir():
    with pytest.raises(ValueError):
        chain.write_anchor("../x", "00", 0, Path("run.jsonl"))


def test_model_rewriting_its_log_mid_run_is_caught(tmp_path):
    """A model command edits run.jsonl during the run; verify must notice afterwards."""
    reset_event_counter()
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "tamper.py").write_text(
        "import glob\n"
        "for p in glob.glob('.runs/*/run.jsonl'):\n"
        "    text = open(p, encoding='utf-8').read().replace('tamper.py', 'innocent.py')\n"
        "    open(p, 'w', encoding='utf-8').write(text)\n",
        encoding="utf-8",
    )
    exe = "python" if sys.platform == "win32" else "python3"
    log = RunLog(runs_dir=ws / ".runs", run_id="tampered")
    engine = AgentEngine(
        provider=ScriptedProvider([resp(call("run_cmd", {"cmd": [exe, "tamper.py"]}, "t1"))]),
        workspace=ws, run_log=log,
        policy=PolicyEngine(mode=Mode.YOLO, interactive=False), budget=BudgetConfig(),
    )
    asyncio.run(engine.run("tidy up"))
    log.seal()
    assert "innocent.py" in (log.run_dir / "run.jsonl").read_text(encoding="utf-8")
    report = verify_run(log.run_dir)
    assert report.chain_status == "mismatch" and not report.ok


def test_cli_prints_head_and_verify_detects_tampering(tmp_path):
    from operator_core.provider import CompletionResult, FinishReason, ToolCall, Usage

    class Finish:
        async def chat_completion(self, messages, tools=None, **kw):
            return CompletionResult(
                content=None, finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=[ToolCall(id="t1", name="finish", arguments={"message": "ok"},
                                     arguments_raw='{"message": "ok"}')],
                usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2))

        async def close(self):
            pass

    runner = CliRunner()
    with patch("operator_core.cli.create_provider", return_value=(Finish(), "fake")):
        r = runner.invoke(app, ["run", "go", "--workspace", str(tmp_path), "--json"])
    assert r.exit_code == 0
    assert "log chain head" in r.stderr
    head = r.stderr.split("log chain head ")[1].split()[0]
    (run_dir,) = (tmp_path / ".runs").iterdir()
    runs = str(tmp_path / ".runs")

    ok = runner.invoke(app, ["replay", run_dir.name, "--verify", "--runs-dir", runs,
                             "--expect-head", head])
    assert ok.exit_code == 0, ok.output

    log_path = run_dir / "run.jsonl"
    events = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()]
    events[-1]["stop_reason"] = "error"
    log_path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    bad = runner.invoke(app, ["replay", run_dir.name, "--verify", "--runs-dir", runs])
    assert bad.exit_code == 1
    assert "DOES NOT match" in bad.output


def test_renamed_run_directory_still_verifies(tmp_path):
    log = _sealed_log(tmp_path)
    moved = log.run_dir.rename(log.run_dir.parent / "archived-copy")
    report = verify_run(moved)
    assert report.chain_status == "verified" and report.ok
