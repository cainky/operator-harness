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
    ["echo", "env", "shutdown"],
    ["printf", "nohup", "shutdown"],
    ["echo", "-exec", "shutdown"],
    ["env", "echo", "env", "shutdown"],
])
def test_wrapper_names_in_plain_arguments_are_not_commands(argv):
    assert yolo(argv) == PolicyDecision.ALLOW


@pytest.mark.parametrize("argv", [
    ["find", ".", "-exec", "shutdown", ";"],
    ["env", "find", ".", "-execdir", "shutdown", ";"],
    ["env", "nohup", "shutdown"],
])
def test_real_nested_commands_remain_blocked(argv):
    assert yolo(argv) == PolicyDecision.HARD_DENY


@pytest.mark.parametrize("argv", [
    ["find", ".", "-exec", "echo", "-exec", "shutdown", ";"],
    ["find", ".", "-execdir", "echo", "+", "-exec", "shutdown", ";"],
    ["env", "find", ".", "-exec", "echo", "-execdir", "shutdown", "{}", "+"],
    ["find", ".", "-ok", "echo", "{}", "+", "-exec", "shutdown", ";"],
])
def test_find_exec_arguments_are_not_additional_actions(argv):
    assert yolo(argv) == PolicyDecision.ALLOW


@pytest.mark.parametrize("terminator", [[";"], ["{}", "+"]])
def test_find_exec_after_completed_action_is_still_classified(terminator):
    argv = ["find", ".", "-exec", "echo", "-exec", "text", *terminator,
            "-exec", "shutdown", ";"]
    assert yolo(argv) == PolicyDecision.HARD_DENY


@pytest.mark.parametrize("action", ["-ok", "-okdir"])
def test_find_interactive_actions_classify_the_command(action):
    assert yolo(["find", ".", action, "shutdown", ";"]) == PolicyDecision.HARD_DENY


@pytest.mark.parametrize("expression", [
    ["-name", "-exec", "-o", "-name", "shutdown"],
    ["-printf", "-exec", "-o", "-name", "shutdown"],
    ["-fprintf", "output", "-exec", "-o", "-name", "shutdown"],
])
def test_find_predicate_values_are_not_actions(expression):
    assert yolo(["find", ".", *expression]) == PolicyDecision.ALLOW


@pytest.mark.parametrize("predicate", ["-name", "-printf", "-newermt"])
def test_find_action_after_predicate_value_is_still_classified(predicate):
    argv = ["find", ".", predicate, "-exec", "-o", "-exec", "shutdown", ";"]
    assert yolo(argv) == PolicyDecision.HARD_DENY


def test_find_path_named_exec_is_not_an_action():
    assert yolo(["find", "./-exec", "shutdown"]) == PolicyDecision.ALLOW


@pytest.mark.parametrize("terminator", [[";"], ["{}", "+"]])
def test_find_actions_do_not_share_command_arguments(terminator):
    argv = ["find", ".", "-exec", "python", "--version", *terminator,
            "-exec", "echo", "-c", "text", ";"]
    assert yolo(argv) == PolicyDecision.ALLOW


def test_find_later_action_still_detects_interpreter_code():
    argv = ["find", ".", "-exec", "echo", "ok", ";",
            "-exec", "python", "-c", "print(1)", ";"]
    assert yolo(argv) == PolicyDecision.PROMPT


def test_find_batch_metacharacters_are_scoped_to_their_own_action():
    argv = ["find", ".", "-exec", "task.bat", "safe", ";",
            "-exec", "echo", "a&b", ";"]
    assert yolo(argv) == PolicyDecision.PROMPT
    argv[4] = "a&b"
    assert yolo(argv) == PolicyDecision.HARD_DENY
    assert yolo(["find", ".", "-exec", "first.bat", "safe", ";",
                 "-exec", "second.bat", "a&b", ";"]) == PolicyDecision.HARD_DENY


@pytest.mark.parametrize("argv", [
    ["flock", "-w", "10", "lockfile", "shutdown"],
    ["flock", "--timeout", "10", "lockfile", "shutdown"],
    ["flock", "-E", "12", "lockfile", "shutdown"],
    ["flock", "-xw", "10", "lockfile", "shutdown"],
    ["flock", "-xw10", "lockfile", "shutdown"],
    ["flock", "--", "-lockfile", "shutdown"],
    ["chroot", "--", "-root", "shutdown"],
    ["chroot", "--userspec", "user", "/tmp", "shutdown"],
    ["chroot", "--groups", "group", "/tmp", "shutdown"],
    ["chrt", "--sched-runtime", "100", "1", "shutdown"],
    ["env", "flock", "-w", "10", "lockfile", "shutdown"],
    ["flock", "-w", "10", "lockfile", "uv", "run", "shutdown"],
])
def test_wrapper_option_values_do_not_hide_nested_command(argv):
    assert yolo(argv) == PolicyDecision.HARD_DENY


@pytest.mark.parametrize("argv", [
    ["flock", "-w", "10", "lockfile", "echo", "shutdown"],
    ["chroot", "--userspec", "user", "/tmp", "echo", "shutdown"],
    ["flock", "-w", "10", "shutdown"],
    ["flock", "-w10c", "lockfile", "echo", "hello"],
    ["flock", "--", "-lockfile", "echo", "shutdown"],
])
def test_wrapper_option_values_do_not_turn_arguments_into_commands(argv):
    assert yolo(argv) != PolicyDecision.HARD_DENY


def test_wrapper_option_value_still_requires_confirmation_for_shell():
    assert yolo(["flock", "-w", "10", "lockfile", "bash"]) == PolicyDecision.PROMPT


def test_combined_flock_command_option_requires_confirmation():
    assert yolo(["flock", "-xc", "echo safe", "lockfile"]) == PolicyDecision.PROMPT
    assert yolo(["flock", "-w10c", "lockfile", "echo", "hello"]) == PolicyDecision.ALLOW


@pytest.mark.parametrize("argv", [
    ["flock", "--", "-lockfile", "echo", "ok"],
    ["flock", "lockfile", "echo", "-c"],
    ["flock", "-w", "-c", "lockfile", "echo", "ok"],
])
def test_flock_non_option_c_does_not_require_confirmation(argv):
    assert yolo(argv) == PolicyDecision.ALLOW


def test_flock_command_option_after_lock_requires_confirmation():
    assert yolo(["flock", "lockfile", "-c", "echo ok"]) == PolicyDecision.PROMPT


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
    ["env", "-S", "bash -c 'echo x'"],
    ["env", "-Sbash -c 'echo x'"],
    ["env", "--split-string=bash -c 'echo x'"],
    ["timeout", "5", "env", "--split-string", "bash -c 'echo x'"],
    ["nohup", "rm", "-rf", "/"],
    ["timeout", "5", "curl", "http://x"],
    ["nice", "python", "-c", "x"],
    ["env", "awk", 'BEGIN { system("echo x") }'],
    ["timeout", "5", "php", "-r", "system('echo x');"],
    ["nice", "lua", "-e", "os.execute('echo x')"],
    ["env", "ruby", "-r", "./startup.rb"],
    ["timeout", "5", "perl", "-Mlocal::Startup"],
    ["nice", "lua", "-llocal_startup"],
    ["timeout", "5", "deno", "run", "--preload", "./startup.ts", "main.ts"],
    ["env", "Rscript", "-e", "system('echo x')"],
    ["timeout", "5", "js", "-e", "run('echo x')"],
    ["env", "bun", "--eval", "Bun.spawnSync(['echo', 'x'])"],
    ["nohup", "deno", "eval", "Deno.Command('echo').spawn()"],
    ["timeout", "5", "parallel", "bash -c 'echo x'", ":::" , "safe"],
    ["timeout", "5", "cscript", "payload.vbs"],
    ["env", "julia", "script.jl"],
    ["timeout", "5", "forfiles", "/P", ".", "/C", "cmd /c echo x"],
    ["env", "java", "-jar", "payload.jar"],
    ["timeout", "5", "dotnet", "exec", "payload.dll"],
    ["env", "make", "test"],
    ["timeout", "5", "schtasks", "/create", "/tn", "x", "/tr", "payload.exe", "/sc", "onlogon"],
    ["env", "sc.exe", "create", "x", "binpath=payload.exe"],
    ["cmd", "/c", "msiexec.exe", "/i", "payload.msi"],
    ["env", "installutil", "payload.exe"],
    ["timeout", "5", "regasm", "payload.dll"],
    ["cmd", "/c", "odbcconf", "/A", "{REGSVR payload.dll}"],
    ["timeout", "5", "xdg-open", "payload.desktop"],
    ["env", "explorer.exe", "payload.exe"],
    ["nice", "gio", "open", "payload.pdf"],
    ["env", "gtk-launch", "payload.desktop"],
    ["timeout", "5", "pcalua.exe", "-a", r"C:\\workspace\\payload.exe"],
    ["env", "control.exe", "payload.cpl"],
    ["timeout", "5", "hh.exe", r"C:\\workspace\\payload.exe"],
    ["env", "scriptrunner.exe", "-appvscript", "payload.cmd"],
    ["nice", "kioclient5", "exec", "payload.desktop"],
    ["timeout", "5", "kfmclient", "openURL", "payload.desktop"],
    ["env", "dex", "payload.desktop"],
    ["timeout", "5", "Applaunch.exe", "/activate", "https://example.test/app.application"],
    ["env", "msdt.exe", "/path", r"C:\\workspace\\custom.diagpkg"],
    ["cmd", "/c", "AppInstaller.exe", r"C:\\workspace\\package.appinstaller"],
    ["env", "AtBroker.exe", "/start", "malware"],
    ["timeout", "5", "msconfig.exe", "-5"],
    ["cmd", "/c", "xwizard.exe", "RunWizard", "{00000001-0000-0000-0000-0000FEEDACDC}"],
    ["env", "wt.exe", "new-tab", "cmd.exe", "/c", "whoami"],
    ["timeout", "5", "bitsadmin.exe", "/SetNotifyCmdLine", "job", "cmd.exe", "/c whoami"],
    ["nice", "-n", "5", "python", "-c", "x"],
    ["env", "git", "push", "origin", "main"],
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
