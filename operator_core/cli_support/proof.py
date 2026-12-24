"""Show that a fix matters: the checks must fail on the old code with only the new tests added."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from operator_core.engine.check_report import check_passed
from operator_core.isolated_workspace import IsolatedWorkspace
from operator_core.runners.base import Runner
from operator_core.tools.command import COMMAND_FAILED

_TEST_FOLDERS = frozenset({"test", "tests", "__tests__", "spec", "specs", "testdata"})
_TEST_FILE = re.compile(r"(?:test_.*|conftest)\.py|.*[._-](?:test|spec)\.\w+|.*(?:Test|Tests|Spec)\.\w+")

PROVEN = "Proof: the checks fail without the fix and pass with it."
UNPROVEN = ("WARNING: nothing shows that the bug is fixed. The checks also pass on your old code"
            " with the patch's tests added.")
UNKNOWN = "WARNING: could not test the old code, so nothing shows that the bug is fixed."


def is_test_file(path: str) -> bool:
    """Whether a project-relative path is a test by the usual naming conventions."""
    parts = PurePosixPath(path).parts
    return any(part.lower() in _TEST_FOLDERS for part in parts[:-1]) or bool(_TEST_FILE.fullmatch(parts[-1]))


def prove_fix(isolated: IsolatedWorkspace, runner: Runner, checks: list[list[str]], timeout_s: float) -> str:
    """Run the checks on the original project plus the patch's tests, and say what that shows."""
    try:
        for argv in checks:
            folder = isolated.copy_without_fix(is_test_file)
            result = runner.run_cmd(cmd=list(argv), workspace_root=folder, cwd=".", timeout_s=timeout_s)
            if check_passed(result):
                continue
            # Only a check that ran and said no is evidence, not a missing program or a killed container.
            ran = result.error_code == COMMAND_FAILED and result.exit_code in range(1, 125)
            return PROVEN if ran else UNKNOWN
    except Exception:  # a finished patch must not be lost over this
        return UNKNOWN
    finally:
        runner.close()
    return UNPROVEN
