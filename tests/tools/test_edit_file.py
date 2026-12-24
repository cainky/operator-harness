"""edit_file replaces text that occurs exactly once."""

import json

import pytest

from operator_core.engine import AgentEngine
from operator_core.policy import Mode, PolicyEngine
from operator_core.report import generate_report
from operator_core.sensitive import SENSITIVE_PATH_DENIED, SensitivePathChecker
from operator_core.tools.filesystem import (
    FILE_NOT_FOUND,
    PATCH_FAILED,
    PATH_ESCAPE,
    UNSUPPORTED_ENCODING,
    edit_file,
)
from tests.scripted import ScriptedProvider, call, resp


def test_replaces_only_the_named_text(tmp_path):
    (tmp_path / "a.py").write_bytes(b"x = 1\ny = 2\n")
    result = edit_file("a.py", "y = 2", "y = 3\nz = 4", tmp_path)
    assert result.success, result.error_message
    assert (tmp_path / "a.py").read_bytes() == b"x = 1\ny = 3\nz = 4\n"
    assert (result.lines_added, result.lines_removed) == (2, 1) and result.old_hash != result.new_hash


def test_windows_line_endings_are_matched_and_kept(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
    assert edit_file("a.txt", "one\ntwo", "1\n2", tmp_path).success
    assert (tmp_path / "a.txt").read_bytes() == b"1\r\n2\r\nthree\r\n"


def test_text_can_be_deleted(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"keep drop")
    assert edit_file("a.txt", " drop", "", tmp_path).success
    assert (tmp_path / "a.txt").read_bytes() == b"keep"


@pytest.mark.parametrize(("old", "new", "why"), [
    ("absent", "x", "not found"), ("same", "other", "found 2 times"),
    ("", "x", "empty"), ("same", "same", "are the same"),
])
def test_unclear_edits_change_nothing_and_say_why(tmp_path, old, new, why):
    (tmp_path / "a.txt").write_bytes(b"same same")
    result = edit_file("a.txt", old, new, tmp_path)
    assert result.error_code == PATCH_FAILED and why in result.error_message
    assert (tmp_path / "a.txt").read_bytes() == b"same same"


def test_the_same_limits_as_every_file_tool_apply(tmp_path):
    (tmp_path / ".env").write_text("KEY=1")
    (tmp_path / "b.bin").write_bytes(b"\x00a")
    checker = SensitivePathChecker(tmp_path)
    assert edit_file(".env", "1", "2", tmp_path, sensitive_checker=checker).error_code == SENSITIVE_PATH_DENIED
    assert edit_file("../out.txt", "1", "2", tmp_path).error_code == PATH_ESCAPE
    assert edit_file("missing", "1", "2", tmp_path).error_code == FILE_NOT_FOUND
    assert edit_file("b.bin", "a", "b", tmp_path).error_code == UNSUPPORTED_ENCODING


@pytest.mark.parametrize(("mode", "allowed"), [(Mode.NORMAL, True), (Mode.SAFE, False)])
async def test_agent_edit_follows_the_mode_and_is_reported(temp_workspace, run_log, mode, allowed):
    (temp_workspace / "a.py").write_text("x = 1")
    provider = ScriptedProvider([resp(call("edit_file", {"path": "a.py", "old_text": "1", "new_text": "2"}, "c1"))])
    engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                         policy=PolicyEngine(mode=mode, interactive=False))
    await engine.run("task")
    assert (temp_workspace / "a.py").read_text() == ("x = 2" if allowed else "x = 1")
    (action,) = generate_report(run_log.run_dir).files
    assert (action.path, action.action, action.success) == ("a.py", "patch", allowed)
    assert "edit_file" in json.dumps(provider.tools_seen)
