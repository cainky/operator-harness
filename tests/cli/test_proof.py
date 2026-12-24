"""After `run --issue`: do the checks fail on the old code with the new tests?"""

import subprocess
import sys

import pytest

from operator_core.cli_support.proof import PROVEN, UNKNOWN, UNPROVEN, is_test_file, prove_fix
from operator_core.isolated_workspace import IsolatedWorkspace
from operator_core.tools.command import COMMAND_FAILED, CmdResult

BUGGY = "def double(x):\n    return x + x if x else 1\n"
FIXED = "def double(x):\n    return x + x\n"
OLD_TEST = "from app import double\nassert double(2) == 4\n"
NEW_TEST = "from app import double\nassert double(0) == 0\n"


class LocalRunner:
    """Runs the checks in the given folder without Docker."""

    def __init__(self, result=None):
        self.result = result
        self.closed = False

    def run_cmd(self, *, cmd, workspace_root, cwd, timeout_s):
        if isinstance(self.result, Exception):
            raise self.result
        if self.result is not None:
            return self.result
        code = subprocess.run([sys.executable, "-B", *cmd], cwd=workspace_root, capture_output=True,
                              env={"PYTHONPATH": str(workspace_root)}).returncode
        return CmdResult(success=code == 0, exit_code=code, error_code=COMMAND_FAILED if code else None)

    def close(self):
        self.closed = True
        return True


def _prove(tmp_path, changes, runner=None, check="tests/test_old.py"):
    source = tmp_path / "source"
    (source / "tests").mkdir(parents=True)
    (source / "app.py").write_text(BUGGY)
    (source / "tests" / "test_old.py").write_text(OLD_TEST)
    runner = runner or LocalRunner()
    with IsolatedWorkspace(source) as isolated:
        for name, text in changes.items():
            path = isolated.work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        checked = isolated.snapshot_for_checks()
        before = {path: path.read_bytes() for path in checked.rglob("*") if path.is_file()}
        verdict = prove_fix(isolated, runner, [["tests/test_old.py"], [check]], 60)
        assert before == {path: path.read_bytes() for path in checked.rglob("*") if path.is_file()}
        isolated.finalize_patch(tmp_path / "result.patch")
    assert runner.closed
    return verdict


@pytest.mark.parametrize(("changes", "check", "verdict"), [
    ({"app.py": FIXED, "tests/unit/test_new.py": NEW_TEST}, "tests/unit/test_new.py", PROVEN),
    ({"app.py": FIXED, "tests/test_old.py": NEW_TEST}, "tests/test_old.py", PROVEN),
    ({"app.py": FIXED}, "tests/test_old.py", UNPROVEN),  # no test for the bug
    ({}, "tests/test_old.py", UNPROVEN),  # did nothing
    ({"app.py": FIXED, "tests/test_new.py": OLD_TEST}, "tests/test_new.py", UNPROVEN),  # test misses the bug
])
def test_a_fix_counts_only_if_the_checks_fail_without_it(tmp_path, changes, check, verdict):
    assert _prove(tmp_path, changes, check=check) == verdict


@pytest.mark.parametrize("result", [
    CmdResult(success=False, exit_code=None, error_code="TIMEOUT"),
    CmdResult(success=False, exit_code=127, error_code=COMMAND_FAILED),
    CmdResult(success=False, exit_code=137, error_code=COMMAND_FAILED),
    OSError("no Docker"),
])
def test_a_check_that_could_not_run_is_not_proof_and_keeps_the_patch(tmp_path, result):
    assert _prove(tmp_path, {"app.py": FIXED}, LocalRunner(result)) == UNKNOWN
    assert (tmp_path / "result.patch").exists()


@pytest.mark.parametrize(("path", "expected"), [
    ("tests/data/a.json", True), ("pkg/__tests__/a.js", True), ("test_a.py", True), ("a_test.go", True),
    ("src/a.test.ts", True), ("src/a.spec.tsx", True), ("src/CartTest.java", True), ("conftest.py", True),
    ("src/cart.py", False), ("latest.py", False), ("contest/a.py", False), ("src/testing.py", False), ("test", False),
])
def test_recognises_tests_by_name(path, expected):
    assert is_test_file(path) is expected
