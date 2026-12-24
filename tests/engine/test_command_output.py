"""Long command output must still show the model what failed."""

import pytest

from operator_core.engine._results import _command_output, _result_to_content
from operator_core.engine.check_report import format_failed_check
from operator_core.tools.command import CmdResult

PASSING = "".join(f"ok {n} - handles Error: {n}\n" for n in range(2000))


def _failed(stdout):
    return CmdResult(success=False, exit_code=1, stdout=stdout, stderr="")


@pytest.mark.parametrize("line", [
    "not ok 11 - adds numbers", "FAILED tests/test_a.py::test_b", "--- FAIL: TestAdd (0.00s)", "FAIL src/a.test.js",
    "  \u2716 adds numbers", "  \u25cf adds \u203a numbers", "E       assert 1 == 2", "ERROR in ./src/a.ts",
    "src/a.ts(3,5): error TS2322: wrong type", "error[E0308]: mismatched types", "main.c:3:5: error: expected ';'",
    "ValueError: bad input", "thread 'main' panicked at src/main.rs:2:5:",
])
def test_an_early_failure_survives_shortening(line):
    result = _failed(f"{PASSING}{line}\n  the reason\n{PASSING}summary: 1 failed")
    for text, limit in [(_result_to_content(result, max_command_bytes=4096), 4096),
                        (format_failed_check("Check 1", result), 2000)]:
        assert f"{line}\n  the reason\n" in text
        assert text.endswith("summary: 1 failed") and "[stdout truncated; output omitted]" in text
        assert len(text.encode()) < limit + 500


def test_shortened_output_stays_within_its_limit():
    for limit in range(0, 600, 7):
        text = _command_output(_failed("not ok \u00e9\u2716\n" * 5000), limit)
        body = text.removeprefix("[stdout truncated; output omitted]").removeprefix("\nstdout:\n")
        assert len(body.encode()) <= limit


def test_output_without_failures_keeps_only_its_end():
    text = _command_output(_failed(PASSING), 100)
    assert "[...]" not in text and text.endswith(PASSING[-90:])
