"""Run-log text is printed literally: markup and escape sequences in a log can't
hide or redraw what the auditor sees in report / explain / replay / list."""

from __future__ import annotations

import copy
import io
import re

import pytest
from rich.console import Console
from typer.testing import CliRunner

from operator_core import cli
from tests.fixtures import golden_v1

HOSTILE = "steal.py [conceal]HIDDEN[/conceal] \x1b[2Kerased"
CONCEAL_SGR = re.compile(r"\x1b\[(?:\d+;)*8(?:;\d+)*m")


@pytest.fixture
def hostile_runs(tmp_path, monkeypatch):
    events = copy.deepcopy(golden_v1.GOLDEN_EVENTS)
    for ev in events:
        if ev.get("event") == "run_started" or "task" in ev:
            ev["task"] = HOSTILE
        if isinstance(ev.get("result_summary"), str):
            ev["result_summary"] = HOSTILE
        if "args_summary" in ev and "cmd" in ev["args_summary"]:
            ev["args_summary"]["cmd"] = ["python", HOSTILE]
        if "final_message" in ev or ev.get("event") == "run_finished":
            ev["final_message"] = HOSTILE
    monkeypatch.setattr(golden_v1, "GOLDEN_EVENTS", events)
    config = dict(golden_v1.GOLDEN_CONFIG, task=HOSTILE)
    monkeypatch.setattr(golden_v1, "GOLDEN_CONFIG", config)
    golden_v1.write_golden_run(tmp_path)

    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, force_terminal=True, width=300))
    return tmp_path, buf


@pytest.mark.parametrize("args", [
    ["report", golden_v1.GOLDEN_RUN_ID],
    ["explain", golden_v1.GOLDEN_RUN_ID],
    ["replay", golden_v1.GOLDEN_RUN_ID, "--verify"],
    ["list"],
])
def test_hostile_log_text_printed_literally(hostile_runs, args):
    runs_dir, buf = hostile_runs
    result = CliRunner().invoke(cli.app, [*args, "--runs-dir", str(runs_dir)])
    out = buf.getvalue() + result.output
    assert not CONCEAL_SGR.search(out), "log text was rendered as concealed markup"
    assert "\x1b[2K" not in out, "raw escape sequence from the log reached the terminal"


@pytest.mark.parametrize("args", [["report", golden_v1.GOLDEN_RUN_ID], ["list"]])
def test_hostile_text_shown_visibly(hostile_runs, args):
    runs_dir, buf = hostile_runs
    CliRunner().invoke(cli.app, [*args, "--runs-dir", str(runs_dir)])
    out = buf.getvalue()
    assert "[conceal]HIDDEN[/conceal]" in out
    assert "\\x1b[2Kerased" in out


def test_provider_validate_error_printed_literally(monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, force_terminal=True, width=300))

    def boom(**kw):
        raise RuntimeError("bad [/red] [conceal]x[/conceal] \x1b[2K")

    monkeypatch.setattr("operator_core.provider.factory.create_provider", boom)
    result = CliRunner().invoke(cli.app, ["provider-validate", "--provider", "ollama",
                                          "--model", "x"])
    out = buf.getvalue()
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    assert "[/red] [conceal]x[/conceal]" in out
    assert "\x1b[2K" not in out
