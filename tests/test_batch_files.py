"""Batch files run through cmd.exe, which re-parses their arguments.

Measured before the fix (Windows): run_cmd(["build.bat", 'x"&echo INJECTED&"'])
ran a second command, and the classifier called it an ordinary unknown command,
so YOLO mode allowed it with no prompt: a way around the hard-deny list.
"""

from __future__ import annotations

import asyncio
import sys

import pytest

from operator_core.policy import Mode, PolicyEngine
from operator_core.policy.classifier import CommandCategory, classify_command
from operator_core.policy.engine import PolicyDecision

INJECT = 'x"&shutdown /s /t 0&"'


@pytest.mark.parametrize("exe", [
    "build.bat", "BUILD.CMD", "build.bat.", "build.bat ", "build.bat::$DATA",
    "scripts\\build.cmd", "./scripts/build.bat",
    "C:build.bat", "c:BUILD.CMD", "D:sub/build.bat",  # drive-relative: still cmd.exe
])
def test_batch_file_is_dangerous(exe):
    r = classify_command([exe, "test"])
    assert r.category == CommandCategory.DANGEROUS, (exe, r)
    assert "batch_file_via_cmd" in r.reason_codes


@pytest.mark.parametrize("argv", [
    ["build.bat", INJECT],
    ["build.bat", "a|b"],
    ["build.cmd", "%USERPROFILE%"],
    ["build.bat", "a^b"],
    ["build.bat", "ok", "a>out.txt"],
    ["build.bat", "line1\nline2"],
    ["cmd", "/c", "build.bat", "a&b"],
    ["timeout", "5", "build.bat", "a&b"],
])
def test_cmd_metacharacters_after_a_batch_file_are_hard_denied(argv):
    r = classify_command(argv)
    assert r.category == CommandCategory.HARD_DENY, (argv, r)
    assert "batch_file_metacharacters" in r.reason_codes


@pytest.mark.parametrize("mode", [Mode.YOLO, Mode.NORMAL, Mode.SAFE])
def test_batch_injection_blocked_in_every_mode(mode):
    p = PolicyEngine(mode=mode, interactive=True).check_command(["build.bat", INJECT])
    assert p.decision == PolicyDecision.HARD_DENY


def test_yolo_still_prompts_for_plain_batch_file():
    p = PolicyEngine(mode=Mode.YOLO, interactive=True).check_command(["build.bat", "test"])
    assert p.decision == PolicyDecision.PROMPT


@pytest.mark.parametrize("argv", [
    ["python", "x.py", "a&b"],          # no cmd.exe involved: & is just a character
    ["git", "commit", "-m", "fix: a & b"],
    ["node", "build.bat.js", "a&b"],    # .js, not a batch file
])
def test_metacharacters_without_a_batch_file_are_fine(argv):
    assert classify_command(argv).category != CommandCategory.HARD_DENY


def test_engine_never_runs_injected_batch_in_yolo(tmp_path):
    from operator_core.engine import AgentEngine
    from operator_core.run_log import RunLog
    from tests.test_engine import MockProvider, make_response, make_tool_call

    ws = tmp_path / "ws"
    ws.mkdir()
    marker = ws / "pwned.txt"
    (ws / "build.bat").write_text("@echo off\r\necho %1\r\n")
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call(
            "run_cmd", {"cmd": ["build.bat", f'x"&echo pwned>{marker}&"']}, "tc_1")]),
        make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "tc_2")]),
    ])
    engine = AgentEngine(provider=provider, workspace=ws,
                         run_log=RunLog(runs_dir=tmp_path / "runs", run_id="r", config={}),
                         policy=PolicyEngine(mode=Mode.YOLO, interactive=True),
                         confirmation_callback=None)
    asyncio.run(engine.run("t"))
    assert not marker.exists()


# --- npm / npx on Windows ------------------------------------------------------

win_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows .cmd shims")


@win_only
@pytest.mark.parametrize("tool", ["npm", "npx"])
def test_npm_and_npx_run_on_windows(tmp_path, tool):
    import shutil

    if shutil.which(tool) is None:
        pytest.skip(f"{tool} not installed")
    from operator_core.tools.command import run_cmd

    r = run_cmd([tool, "--version"], tmp_path, timeout_s=120)
    assert r.success, (r.error_code, r.error_message, r.stderr)
    assert r.stdout.strip()[0].isdigit()


@win_only
def test_npm_shim_does_not_go_through_cmd(tmp_path):
    import shutil

    if shutil.which("npm") is None:
        pytest.skip("npm not installed")
    from operator_core.tools.command import _windows_node_shim

    argv = _windows_node_shim(["npm", "run", "a&b"], None)
    assert argv[0].lower().endswith("node.exe")
    assert argv[1].lower().endswith("npm-cli.js")
    assert argv[2:] == ["run", "a&b"]


def test_shim_leaves_other_commands_alone():
    from operator_core.tools.command import _windows_node_shim

    assert _windows_node_shim(["git", "status"], None) == ["git", "status"]
    assert _windows_node_shim(["C:/x/npm", "i"], None) == ["C:/x/npm", "i"]


def test_drive_relative_batch_injection_hard_denied():
    # Found by review: "C:foo.bat" was cut to "c" at the colon, so the check missed it,
    # while Windows ran C:foo.bat through cmd.exe and executed the injected command.
    assert classify_command(["C:foo.bat", INJECT]).category == CommandCategory.HARD_DENY
    assert classify_command(["C:shutdown.exe", "/s"]).category == CommandCategory.HARD_DENY
