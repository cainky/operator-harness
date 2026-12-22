"""Commands started through an allowlisted launcher are classified too.

Measured before the fix (normal mode): `uv run shutdown /s` and `npx shutdown` were
ALLOWED (hard-deny bypass), `uv run bash -c ...`, `npm exec -- bash -c ...` and
`npx -c "..."` ran with no prompt, and `uv run build.bat 'x"&calc&"'` reopened the
batch-file injection. The classifier only looked at argv[0] = uv / npx / npm.
"""

from __future__ import annotations

import pytest

from operator_core.policy import Mode, PolicyEngine
from operator_core.policy.classifier import CommandCategory, classify_command
from operator_core.policy.engine import PolicyDecision

HARD = CommandCategory.HARD_DENY
DANGER = CommandCategory.DANGEROUS
UNKNOWN = CommandCategory.UNKNOWN
OK = CommandCategory.ALLOWLISTED


@pytest.mark.parametrize("argv,expected", [
    # hard-deny through a launcher
    (["uv", "run", "shutdown", "/s"], HARD),
    (["uv", "run", "--python", "3.12", "shutdown"], HARD),
    (["uv", "tool", "run", "shutdown"], HARD),
    (["uvx", "--from", "x", "reboot"], HARD),
    (["npx", "shutdown"], HARD),
    (["npx", "-y", "--package", "p", "shutdown"], HARD),
    (["npm", "exec", "--", "shutdown"], HARD),
    (["npm", "x", "diskpart"], HARD),
    (["uv", "run", "build.bat", 'x"&calc&"'], HARD),
    (["uv", "run", "npx", "shutdown"], HARD),  # nested launchers
    # dangerous through a launcher
    (["uv", "run", "bash", "-c", "rm -rf ~"], DANGER),
    (["uv", "run", "python", "-c", "import os"], DANGER),
    (["uv", "run", "cmd", "/c", "x"], DANGER),
    (["uv", "run", "rm", "-rf", "build"], DANGER),
    (["uv", "tool", "run", "curl", "http://x"], DANGER),
    (["npx", "-c", "rm -rf /"], DANGER),
    (["npx", "--call=rm -rf /"], DANGER),
    (["npm", "exec", "-c", "whoami"], DANGER),
    (["npm", "exec", "--", "bash", "-c", "x"], DANGER),
    (["uv", "run", "git", "push", "--force"], DANGER),
        # Ephemeral package runners prompt before running unknown package tools.
    (["uv", "run", "mytool"], UNKNOWN),
        (["npx", "-y", "rimraf", "/"], DANGER),
    # ordinary use is unchanged
    (["uv", "run", "pytest", "-q"], OK),
    (["uv", "run", "--with", "pytest-xdist", "pytest"], OK),
    (["uv", "run", "script.py"], OK),
    (["uv", "run", "ruff", "check", "."], OK),
    (["uv", "run", "python", "manage.py", "test"], OK),
    (["uv", "sync"], OK),
    (["uv", "pip", "install", "requests"], OK),
    (["uv", "run"], OK),
    (["npm", "test"], OK),
    (["npm", "run", "build"], OK),
        (["npx", "tsc", "--noEmit"], DANGER),
])
def test_launched_command_is_classified(argv, expected):
    assert classify_command(argv).category == expected, (argv, classify_command(argv))


def test_reason_names_the_launcher():
    r = classify_command(["uv", "run", "shutdown"])
    assert "launched_by:uv" in r.reason_codes
    assert "hard_deny_executable:shutdown" in r.reason_codes


@pytest.mark.parametrize("argv", [["uv", "run", "bash", "-c", "x"], ["npx", "-c", "x"]])
def test_yolo_still_prompts_for_dangerous_launched_commands(argv):
    p = PolicyEngine(mode=Mode.YOLO, interactive=True).check_command(argv)
    assert p.decision == PolicyDecision.PROMPT


@pytest.mark.parametrize("mode", [Mode.YOLO, Mode.NORMAL, Mode.SAFE])
def test_hard_deny_through_launcher_in_every_mode(mode):
    p = PolicyEngine(mode=mode, interactive=True).check_command(["uv", "run", "shutdown", "/s"])
    assert p.decision == PolicyDecision.HARD_DENY


# An option the classifier doesn't know must not hide the command after it.
# Measured on 0583f6a: both of these were ALLOWED in YOLO mode.
@pytest.mark.parametrize("argv", [
    ["uv", "run", "--python-preference", "only-system", "shutdown", "/s"],
    ["npx", "--node-options", "x", "shutdown"],
    ["uv", "run", "--some-new-option", "v", "bash", "-c", "x"],
])
def test_unknown_launcher_option_cannot_hide_the_command(argv):
    assert classify_command(argv).category in (HARD, DANGER)
    p = PolicyEngine(mode=Mode.YOLO, interactive=True).check_command(argv)
    assert p.decision != PolicyDecision.ALLOW


@pytest.mark.parametrize("argv,expected", [
    (["uv", "run", "--frozen", "pytest", "-k", "bash"], OK),  # known flag: pytest's args stay args
    (["uv", "run", "pytest", "-k", "shutdown"], OK),
    (["uv", "run", "--frozen", "--no-dev", "python", "x.py"], OK),
    (["uv", "run", "-m", "http.server"], DANGER),  # == python -m
])
def test_known_flags_and_module(argv, expected):
    assert classify_command(argv).category == expected
