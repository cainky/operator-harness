"""Every command position is classified as a whole command.

Measured before the fix (YOLO mode, where only DANGEROUS prompts): a wrapper in front
skipped every dangerous check, so `env bash -c x`, `nohup rm -rf /`,
`timeout 5 curl ...`, `nice python -c x`, `env git push --force` and `xargs rm -rf` ran
with no prompt; with a launcher behind the wrapper even hard-deny was skipped
(`env uv run shutdown`, `timeout 5 npx shutdown`, `xargs uv run reboot`).
"""

from __future__ import annotations

import pytest

from operator_core.policy import Mode, PolicyEngine
from operator_core.policy.engine import PolicyDecision


def yolo(argv):
    return PolicyEngine(mode=Mode.YOLO, interactive=True).check_command(argv).decision


@pytest.mark.parametrize("argv", [
    ["env", "uv", "run", "shutdown"],
    ["timeout", "5", "npx", "shutdown"],
    ["xargs", "uv", "run", "reboot"],
    ["env", "FOO=1", "uv", "run", "build.bat", 'x"&calc&"'],
])
def test_hard_deny_behind_wrapper_and_launcher(argv):
    assert yolo(argv) == PolicyDecision.HARD_DENY


@pytest.mark.parametrize("argv", [
    ["env", "bash", "-c", "x"],
    ["nohup", "rm", "-rf", "/"],
    ["timeout", "5", "curl", "http://x"],
    ["nice", "python", "-c", "x"],
    ["nice", "-n", "5", "python", "-c", "x"],
    ["env", "git", "push", "--force"],
    ["xargs", "rm", "-rf"],
    ["nohup", "uv", "run", "bash", "-c", "x"],
    ["nice", "-n", "5", "npx", "-c", "rm -rf /"],
    ["uv", "run", "timeout", "5", "bash"],
    ["find", ".", "-exec", "rm", "-rf", "{}", ";"],
])
def test_dangerous_behind_wrapper_still_prompts_in_yolo(argv):
    assert yolo(argv) == PolicyDecision.PROMPT


@pytest.mark.parametrize("argv", [
    ["env", "FOO=1", "pytest"],
    ["timeout", "60", "pytest", "-q"],
    ["nice", "uv", "run", "pytest"],
    ["env", "python", "x.py"],
    ["find", ".", "-name", "*.pyc", "-delete"],
])
def test_ordinary_wrapped_commands_unchanged_in_yolo(argv):
    assert yolo(argv) == PolicyDecision.ALLOW
