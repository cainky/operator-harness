"""The person approving an action sees exactly what will happen, as plain text.

Before: safe mode asked "Confirm command 'python'?" (no arguments), dangerous and
unknown commands showed only 3 arguments, deletes and writes showed no path, and
the CLI printed the message as Rich markup, so model-chosen text could restyle or
hide parts of the prompt.
"""

from __future__ import annotations

import asyncio
import io
import re

import pytest
from rich.console import Console

from operator_core.engine import AgentEngine
from operator_core.policy import Mode, PolicyEngine
from operator_core.policy.display import content_preview, show_command, visible
from tests.scripted import MockProvider, make_response, make_tool_call


def _run_one(tmp_path, run_log, tool, args, mode=Mode.SAFE):
    seen: list[str] = []

    async def deny(_tool, message):
        seen.append(message)
        return False

    provider = MockProvider([
        make_response(tool_calls=[make_tool_call(tool, args, "tc_1")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "tc_2")]),
    ])
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    engine = AgentEngine(provider=provider, workspace=ws, run_log=run_log,
                         policy=PolicyEngine(mode=mode, interactive=True),
                         confirmation_callback=deny)
    asyncio.run(engine.run("t"))
    assert len(seen) == 1, seen
    return seen[0]


@pytest.fixture
def run_log(tmp_path):
    from operator_core.run_log import RunLog

    return RunLog(runs_dir=tmp_path / "runs", run_id="r1", config={})


def test_safe_mode_command_shows_every_argument(tmp_path, run_log):
    cmd = ["python", "script.py", "a", "b", "c", "d", "--delete-everything"]
    msg = _run_one(tmp_path, run_log, "run_cmd", {"cmd": cmd})
    assert "--delete-everything" in msg and "script.py" in msg


def test_dangerous_command_shows_every_argument(tmp_path, run_log):
    cmd = ["git", "push", "origin", "main", "x", "--force"]
    msg = _run_one(tmp_path, run_log, "run_cmd", {"cmd": cmd}, mode=Mode.NORMAL)
    assert "--force" in msg


def test_control_characters_cannot_rewrite_the_prompt(tmp_path, run_log):
    # \r returns to column 0 and ESC[2K erases the line: on a raw terminal the
    # approver would see only "harmless".
    sneaky = "rm-everything.py\r\x1b[2Kharmless"
    msg = _run_one(tmp_path, run_log, "run_cmd", {"cmd": ["python", sneaky]})
    assert "\x1b" not in msg and "\r" not in msg
    assert "rm-everything.py\\r\\x1b[2Kharmless" in msg


def test_newline_in_an_argument_cannot_fake_a_prompt_line(tmp_path, run_log):
    msg = _run_one(tmp_path, run_log, "run_cmd",
                   {"cmd": ["python", "x.py\nReason: allowlisted, safe"]})
    assert "x.py\\nReason: allowlisted, safe" in msg
    assert not any(line.startswith("Reason:") for line in msg.split("\n"))


def test_delete_prompt_names_the_file(tmp_path, run_log):
    msg = _run_one(tmp_path, run_log, "delete_file", {"path": "src/important.py"},
                   mode=Mode.NORMAL)
    assert "src/important.py" in msg


def test_write_prompt_shows_path_and_content(tmp_path, run_log):
    msg = _run_one(tmp_path, run_log, "write_file",
                   {"path": "setup.py", "content": "import os\nos.system('x')\n"})
    assert "setup.py" in msg and "os.system('x')" in msg


def test_patch_prompt_shows_path_and_patch(tmp_path, run_log):
    patch = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+evil()\n"
    msg = _run_one(tmp_path, run_log, "edit_file", {"path": "f", "old_text": "a\x1b[2K", "new_text": "b\u202e"})
    assert "a\\x1b[2K" in msg and "b\\u202e" in msg and "\x1b" not in msg
    msg = _run_one(tmp_path, run_log, "apply_patch", {"path": "f", "patch": patch})
    assert "+evil()" in msg


def test_long_content_says_it_is_cut():
    out = content_preview("x" * 5000, limit=100)
    assert "4900 more characters not shown" in out


@pytest.mark.parametrize("ch,shown", [
    ("\x1b", "\\x1b"), ("\r", "\\r"), ("\b", "\\x08"), ("‮", "\\u202e"),
    ("​", "\\u200b"), (" ", "\\u2028"), ("\x7f", "\\x7f"),
])
def test_visible_escapes(ch, shown):
    assert visible(f"a{ch}b") == f"a{shown}b"


def test_visible_keeps_ordinary_text():
    assert visible("café 日本 a b") == "café 日本 a b"


def test_show_command_quotes_and_keeps_everything():
    argv = ["python", "my file.py"] + [f"a{i}" for i in range(20)]
    s = show_command(argv)
    assert "'my file.py'" in s and "a19" in s


def test_cli_prompt_prints_markup_literally(monkeypatch):
    from operator_core import cli

    buf = io.StringIO()
    out = Console(file=buf, force_terminal=True, width=200)
    monkeypatch.setattr(cli.typer, "prompt", lambda *a, **k: "n")
    cb = cli._make_confirmation_callback(False, out)
    assert asyncio.run(cb("run_cmd", "Command: python [conceal]secret.py[/conceal] x")) is False
    rendered = buf.getvalue()
    assert "[conceal]secret.py[/conceal]" in rendered
    # SGR attribute 8 = concealed, alone or combined (old code emitted ESC[8;33m)
    assert not re.search(r"\x1b\[(?:\d+;)*8(?:;\d+)*m", rendered)
