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


# Wrappers that were missing from the list (measured: all ALLOWED in YOLO before),
# including ones whose first plain argument is not the command, and tools that take
# the whole command as one string.
@pytest.mark.parametrize("argv,expected", [
    (["ionice", "-c3", "rm", "-rf", "/"], PolicyDecision.PROMPT),
    (["taskset", "1", "bash", "-c", "x"], PolicyDecision.PROMPT),
    (["taskset", "-c", "0", "bash"], PolicyDecision.PROMPT),
    (["strace", "-f", "shutdown"], PolicyDecision.HARD_DENY),
    (["flock", "/tmp/l", "rm", "-rf", "/"], PolicyDecision.PROMPT),
    (["chrt", "-f", "1", "reboot"], PolicyDecision.HARD_DENY),
    (["chrt", "1", "shutdown"], PolicyDecision.HARD_DENY),
    (["unbuffer", "bash"], PolicyDecision.PROMPT),
    (["valgrind", "python", "-c", "x"], PolicyDecision.PROMPT),
    (["chroot", "/", "bash"], PolicyDecision.PROMPT),
    (["firejail", "bash"], PolicyDecision.PROMPT),
    (["runuser", "-u", "x", "bash"], PolicyDecision.PROMPT),
    (["sg", "grp", "bash"], PolicyDecision.PROMPT),
    (["parallel", "rm", "-rf", ":::", "/"], PolicyDecision.PROMPT),
    (["timeout", "-s", "KILL", "5", "rm", "-rf", "/"], PolicyDecision.PROMPT),
    (["watch", "rm -rf /"], PolicyDecision.PROMPT),
    (["script", "-c", "shutdown now", "/dev/null"], PolicyDecision.PROMPT),
    (["flock", "-c", "rm -rf /", "/tmp/l"], PolicyDecision.PROMPT),
    (["sg", "grp", "-c", "x"], PolicyDecision.PROMPT),
    # unchanged ordinary use
    (["taskset", "-c", "0", "pytest"], PolicyDecision.ALLOW),
    (["flock", "/tmp/l", "pytest"], PolicyDecision.ALLOW),
    (["chrt", "-f", "1", "pytest"], PolicyDecision.ALLOW),
    (["env", "-u", "HOME", "pytest"], PolicyDecision.ALLOW),
    (["timeout", "5", "grep", "bash", "f"], PolicyDecision.ALLOW),
    (["nice", "-n", "10", "pytest"], PolicyDecision.ALLOW),
    (["strace", "-o", "out.txt", "python", "x.py"], PolicyDecision.ALLOW),
])
def test_more_wrappers(argv, expected):
    assert yolo(argv) == expected
