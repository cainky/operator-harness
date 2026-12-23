"""Hash-chained run log: any change to run.jsonl after the harness wrote it is caught."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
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
from operator_core.tools import _anchored_fs
from operator_core.verify import verify_run
from tests.scripted import ScriptedProvider, call, resp


def _sealed_log(tmp_path: Path, run_id: str = "r1") -> RunLog:
    reset_event_counter()
    log = RunLog(runs_dir=tmp_path / "runs", run_id=run_id)
    log.write(RunStartEvent(run_id=run_id, schema_version="1.0", mode="normal", model="m",
                            workspace_root=str(tmp_path)))
    log.write(RunEndEvent(run_id=run_id, stop_reason="success", total_steps=1,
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


@pytest.mark.skipif(os.name == "nt", reason="POSIX named pipe test")
def test_verify_refuses_a_fifo_run_log_without_blocking(tmp_path):
    run_dir = tmp_path / "fifo-run"
    run_dir.mkdir()
    os.mkfifo(run_dir / "run.jsonl")

    report = verify_run(run_dir)

    assert not report.ok
    assert report.chain_status == "unverified"
    assert any("cannot be safely read" in issue.message for issue in report.errors)


@pytest.mark.parametrize(
    "tamper", ["edit", "delete", "reorder", "append", "blank_out", "blank_line"]
)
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
    elif tamper == "blank_line":
        lines.insert(1, "")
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


def test_extra_carriage_return_is_not_normalized_away(tmp_path):
    log = _sealed_log(tmp_path)
    raw = (log.run_dir / "run.jsonl").read_bytes().replace(b"\n", b"\r\r\n")
    (log.run_dir / "run.jsonl").write_bytes(raw)
    report = verify_run(log.run_dir)
    assert report.chain_status == "mismatch"
    assert not report.ok


def test_verify_fails_closed_on_oversized_line(tmp_path):
    log = _sealed_log(tmp_path)
    with open(log.run_dir / "run.jsonl", "ab") as f:
        f.write(b"x" * (chain.MAX_RUN_LOG_LINE_BYTES + 1))
    report = verify_run(log.run_dir)
    assert not report.ok
    assert report.chain_status == "unverified"
    assert any("line exceeds" in issue.message.lower() for issue in report.errors)


def test_verify_fails_closed_on_total_log_limit(tmp_path, monkeypatch):
    log = _sealed_log(tmp_path)
    monkeypatch.setattr(chain, "MAX_RUN_LOG_BYTES", 100)
    report = verify_run(log.run_dir)
    assert not report.ok
    assert report.chain_status == "unverified"
    assert any("exceeds 100 bytes" in issue.message for issue in report.errors)


def test_verify_fails_closed_on_physical_line_limit(tmp_path, monkeypatch):
    log = _sealed_log(tmp_path)
    monkeypatch.setattr(chain, "MAX_RUN_LOG_LINES", 1)
    report = verify_run(log.run_dir)
    assert not report.ok
    assert report.chain_status == "unverified"
    assert any("exceeds 1 lines" in issue.message for issue in report.errors)


def test_verify_reports_invalid_utf8_and_deep_json_without_raising(tmp_path):
    log = _sealed_log(tmp_path)
    with open(log.run_dir / "run.jsonl", "ab") as f:
        f.write(b"\xff\n")
        f.write(b"[" * 50_000 + b"]" * 50_000 + b"\n")
    report = verify_run(log.run_dir)
    assert not report.ok
    assert report.chain_status == "mismatch"
    assert any("Invalid UTF-8" in issue.message for issue in report.errors)
    assert any("JSON nesting exceeds verification limit" in issue.message for issue in report.errors)


def test_scalar_heavy_json_is_rejected_before_object_decoding(tmp_path, monkeypatch):
    from operator_core import verify as verify_module

    log = _sealed_log(tmp_path)
    scalar_heavy = '{"event":"noise","values":[' + ",".join(["0"] * 20_001) + "]}"
    with open(log.run_dir / "run.jsonl", "a", encoding="utf-8") as f:
        f.write(scalar_heavy + "\n")
    original_loads = verify_module.json.loads

    def guarded_loads(data, *args, **kwargs):
        if isinstance(data, str) and data.startswith('{"event":"noise"'):
            raise AssertionError("scalar-heavy JSON reached json.loads")
        return original_loads(data, *args, **kwargs)

    monkeypatch.setattr(verify_module.json, "loads", guarded_loads)
    report = verify_run(log.run_dir)

    assert not report.ok
    assert any("JSON structure exceeds verification limit" in issue.message
               for issue in report.errors)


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


@pytest.mark.skipif(os.name == "nt", reason="POSIX partial-write injection")
def test_partial_run_log_write_cannot_verify_as_untampered(tmp_path, monkeypatch):
    log = RunLog(runs_dir=tmp_path / "runs", run_id="partial")
    event = RunStartEvent(run_id="partial", schema_version="1.0", mode="normal", model="m",
                          workspace_root=str(tmp_path))
    before = log.chain_head
    real_write = os.write
    calls = 0

    def write_then_fail(fd, data):
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_write(fd, data[:7])
        raise OSError("simulated disk-full after a partial append")

    monkeypatch.setattr(_anchored_fs.os, "write", write_then_fail)
    with pytest.raises(OSError, match="simulated disk-full"):
        log.write(event)
    monkeypatch.setattr(_anchored_fs.os, "write", real_write)

    assert log.chain_head == before
    log.seal()
    report = verify_run(log.run_dir)
    assert not report.ok
    assert report.chain_status == "mismatch"


def test_expect_head_overrides_anchor(tmp_path):
    log = _sealed_log(tmp_path)
    assert verify_run(log.run_dir, expect_head=log.chain_head.upper()).chain_status == "verified"
    report = verify_run(log.run_dir, expect_head="0" * 64)
    assert not report.ok and report.chain_status == "mismatch"


def test_unsafe_run_id_cannot_escape_anchor_dir():
    with pytest.raises(ValueError):
        chain.write_anchor("../x", "00", 0, Path("run.jsonl"))


def test_anchor_write_does_not_follow_precreated_predictable_temp_symlink(tmp_path, monkeypatch):
    anchor_dir = tmp_path / "anchors"
    anchor_dir.mkdir()
    monkeypatch.setenv(chain.ANCHOR_DIR_ENV, str(anchor_dir))
    target = tmp_path / "victim.txt"
    target.write_text("keep this file", encoding="utf-8")
    predictable_temp = anchor_dir / "active.tmp"
    try:
        predictable_temp.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    anchor = chain.write_anchor("active", "a" * 64, 2, Path("run.jsonl"))

    assert target.read_text(encoding="utf-8") == "keep this file"
    assert json.loads(anchor.read_text(encoding="utf-8"))["chain_head"] == "a" * 64
    assert predictable_temp.is_symlink()


def test_anchor_write_rejects_reparse_parent_instead_of_replacing_outside_file(tmp_path, monkeypatch):
    victims = tmp_path / "victims"
    victims.mkdir()
    anchor_dir = tmp_path / "anchors"
    victim = victims / "active.json"
    victim.write_text("preserve", encoding="utf-8")
    if os.name == "nt":
        command = subprocess.list2cmdline(["mklink", "/J", str(anchor_dir), str(victims)])
        result = subprocess.run(["cmd.exe", "/d", "/c", command], capture_output=True, text=True)
        if result.returncode:
            pytest.skip(f"junction creation unavailable: {result.stderr or result.stdout}")
    else:
        try:
            anchor_dir.symlink_to(victims, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlink creation unavailable: {exc}")
    monkeypatch.setenv(chain.ANCHOR_DIR_ENV, str(anchor_dir))

    with pytest.raises(OSError):
        chain.write_anchor("active", "a" * 64, 2, Path("run.jsonl"))

    assert victim.read_text(encoding="utf-8") == "preserve"


def test_oversized_anchor_is_treated_as_missing(tmp_path, monkeypatch):
    monkeypatch.setenv(chain.ANCHOR_DIR_ENV, str(tmp_path / "anchors"))
    log = _sealed_log(tmp_path)
    monkeypatch.setattr(chain, "MAX_ANCHOR_BYTES", 64)
    chain._anchor_path(log.run_id).write_bytes(b"x" * 65)

    report = verify_run(log.run_dir)

    assert report.chain_status == "unanchored"
    assert any("no saved anchor" in issue.message.lower() for issue in report.warnings)


@pytest.mark.skipif(os.name == "nt", reason="POSIX FIFO anchor")
def test_fifo_anchor_is_rejected_without_blocking(tmp_path, monkeypatch):
    anchor_dir = tmp_path / "anchors"
    anchor_dir.mkdir()
    monkeypatch.setenv(chain.ANCHOR_DIR_ENV, str(anchor_dir))
    os.mkfifo(chain._anchor_path("fifo"))

    assert chain.read_anchor("fifo") is None


def test_hardlinked_anchor_is_rejected(tmp_path, monkeypatch):
    anchor_dir = tmp_path / "anchors"
    anchor_dir.mkdir()
    monkeypatch.setenv(chain.ANCHOR_DIR_ENV, str(anchor_dir))
    source = tmp_path / "anchor-source.json"
    source.write_text(json.dumps({
        "version": chain.CHAIN_VERSION,
        "run_id": "linked",
        "chain_head": "a" * 64,
        "events": 1,
        "log_path": "run.jsonl",
    }), encoding="utf-8")
    try:
        os.link(source, chain._anchor_path("linked"))
    except OSError as exc:
        pytest.skip(f"Cannot create hard link: {exc}")

    assert chain.read_anchor("linked") is None


def test_deeply_nested_anchor_json_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv(chain.ANCHOR_DIR_ENV, str(tmp_path / "anchors"))
    log = _sealed_log(tmp_path)

    class RecursingJSON:
        @staticmethod
        def loads(_raw):
            raise RecursionError("simulated deeply nested anchor")

    monkeypatch.setattr(chain, "json", RecursingJSON)

    report = verify_run(log.run_dir)

    assert report.chain_status == "unanchored"
    assert any("no saved anchor" in issue.message.lower() for issue in report.warnings)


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
    (run_dir,) = (path for path in (tmp_path / ".runs").iterdir() if path.is_dir())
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


def test_log_replacement_cannot_mix_structural_and_hash_snapshots(tmp_path, monkeypatch):
    from operator_core import verify as verify_module

    monkeypatch.setenv(chain.ANCHOR_DIR_ENV, str(tmp_path / "anchors"))
    first = _sealed_log(tmp_path / "first", "first-run")
    other = _sealed_log(tmp_path / "other", "other-run")
    _put(first, [line.replace('"success"', '"error"')
                 for line in _lines(first)])
    other_bytes = (other.run_dir / "run.jsonl").read_bytes()
    original_iter = chain.iter_log_lines
    calls = 0

    def replace_after_first_scan(path):
        nonlocal calls
        calls += 1
        yield from original_iter(path)
        if calls == 1:
            path.write_bytes(other_bytes)

    monkeypatch.setattr(verify_module._chain, "iter_log_lines", replace_after_first_scan)

    report = verify_run(first.run_dir)

    assert report.run_id == "first-run"
    assert report.chain_status == "mismatch"
    assert not report.ok
