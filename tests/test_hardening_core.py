"""Regression tests for bugs found in a review of the command classifier, engine, path
denylist, patching and run-log tooling. Each test failed before its fix."""

from __future__ import annotations

import json
import os
import sys

import pytest

from operator_core.engine import ExitCode
from operator_core.engine.core import AgentEngine
from operator_core.events import reset_event_counter
from operator_core.policy.classifier import CommandCategory as C
from operator_core.policy.classifier import classify_command
from operator_core.policy.engine import Mode, PolicyEngine
from operator_core.report import generate_report
from operator_core.run_log import RunLog
from operator_core.sensitive import SensitivePathChecker
from operator_core.spend import MockLedgerSigner
from operator_core.tools import command as command_mod
from operator_core.tools.filesystem import apply_patch, read_file, write_file
from operator_core.verify import verify_run
from tests.test_spend import ScriptedProvider, call, events, resp

# ---------------------------------------------------------------------------
# Command classifier
# ---------------------------------------------------------------------------

NOT_ALLOWLISTED = [
    ["python", "-cimport os;os.system('x')"], ["python", "-Ic", "import os"],
    ["python", "-Bc", "x"], ["python", "-mhttp.server"], ["python3.11", "-c", "x"],
    ["node", "-pe", "1"], ["node", "-pe1"], ["node", "--eval=1"], ["node", "-r", "./x.js"],
    ["git", "push", "-fu", "origin", "main"], ["git", "push", "origin", "+main"],
    ["git", "push", "--mirror"], ["git", "push", "--delete", "origin", "main"],
    ["git", "push", "origin", ":main"], ["git", "rebase", "--exec", "calc", "HEAD~1"],
    ["git", "config", "alias.x", "!calc"], ["git", "config", "core.sshCommand", "calc"],
    ["git", "-c", "core.sshCommand=calc", "fetch"], ["git", "fetch", "--upload-pack=calc"],
    ["git", "branch", "-D", "main"], ["git", "checkout", "-f"], ["git", "-C", ".", "push", "-f"],
    ["rm", "-fr", "/"], ["rm", "-Rf", "x"], ["rm", "--recursive", "x"],
    ["bash", "-lc", "x"], ["dash", "-c", "x"], ["cmd", "/k", "x"], ["pwsh", "-ec", "x"],
    ["powershell.exe", "-enc", "x"], ["wsl", "ls"], ["del", "/s/q", "x"], ["rmdir", "/s", "x"],
    ["socat", "-", "TCP:x:1"],
]


@pytest.mark.parametrize("argv", NOT_ALLOWLISTED, ids=lambda a: " ".join(a)[:40])
def test_dangerous_commands_are_never_allowlisted(argv):
    assert classify_command(argv).category in (C.DANGEROUS, C.HARD_DENY)


@pytest.mark.parametrize("argv", [["sudo.exe", "x"], ["dd.exe", "if=/dev/zero"],
                                  ["fdisk.exe"], ["mkfs.ext4", "/dev/sda"], ["env", "su", "x"],
                                  ["shutdown", "/s"]])
def test_hard_deny_survives_exe_suffix_and_wrappers(argv):
    assert classify_command(argv).category == C.HARD_DENY


@pytest.mark.parametrize("argv", [
    ["git", "config", "--get", "user.name"],
    ["pytest", "-k", "su"],
    ["pytest", "-x", "-q"], ["python", "script.py", "su"], ["python", "script.py"],
    ["npm", "test"], ["cargo", "build"],
])
def test_ordinary_commands_stay_allowed(argv):
    assert classify_command(argv).category == C.ALLOWLISTED


def test_git_push_is_not_an_ordinary_allowlisted_command():
    assert classify_command(["git", "push", "origin", "main"]).category == C.DANGEROUS


# ---------------------------------------------------------------------------
# Engine: argument validation, crash isolation, log hygiene
# ---------------------------------------------------------------------------


def make(ws, tmp_path, responses, **kw):
    reset_event_counter()
    log = RunLog(runs_dir=tmp_path / "runs", run_id="hard")
    provider = ScriptedProvider(responses)
    engine = AgentEngine(provider=provider, workspace=ws, run_log=log,
                         policy=PolicyEngine(Mode.YOLO, interactive=False), **kw)
    return engine, log, provider


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "ws"
    w.mkdir()
    return w


@pytest.mark.parametrize("cmd", ["python -c \"open('pwned.txt','w')\"", "sudo --help", [1, 2], [],
                                 ["", "arg"], ["a\x00b"], None])
async def test_run_cmd_requires_a_list_of_strings(ws, tmp_path, cmd):
    engine, log, _ = make(ws, tmp_path, [resp(call("run_cmd", {"cmd": cmd}, "t1"))])
    await engine.run("x")
    [res] = [e for e in events(log, "tool_result") if e["tool"] == "run_cmd"]
    assert res["error_code"] == "INVALID_ARGS"
    assert events(log, "policy_decision") == []
    assert not (ws / "pwned.txt").exists()


@pytest.mark.parametrize("timeout", ["abc", float("nan"), -1, 0, True, 10**1000])
async def test_bad_timeout_is_invalid_args_not_a_crash(ws, tmp_path, timeout):
    engine, log, _ = make(ws, tmp_path, [resp(call("run_cmd", {"cmd": ["python", "-V"],
                                                                "timeout_s": timeout}, "t1"))])
    await engine.run("x")
    assert events(log, "run_end")
    [res] = [e for e in events(log, "tool_result") if e["tool"] == "run_cmd"]
    assert res["error_code"] == "INVALID_ARGS"


async def test_tool_exception_becomes_failed_result_and_run_still_ends(ws, tmp_path):
    engine, log, _ = make(ws, tmp_path, [resp(call("list_dir", {"path": "."}, "t1"))])
    dispatch = engine._dispatch_tool

    async def boom(tc):
        if tc.name == "list_dir":
            raise RuntimeError("tool bug")
        return await dispatch(tc)
    engine._dispatch_tool = boom
    assert await engine.run("x") == ExitCode.SUCCESS
    [res] = [e for e in events(log, "tool_result") if e["tool"] == "list_dir"]
    assert res["error_code"] == "TOOL_EXCEPTION" and events(log, "run_end")
    assert engine.stats.total_failures == 1


@pytest.mark.parametrize("price", [float("nan"), float("inf"), 1e308])
async def test_non_finite_payment_args_do_not_crash(ws, tmp_path, price):
    signer = MockLedgerSigner(cap_usd=1)
    engine, log, _ = make(ws, tmp_path, [resp(call("x402_pay", {
        "url": "https://a.example/x", "max_price_usd": price}, "t1"))], signer=signer)
    await engine.run("x")
    assert events(log, "run_end")


async def test_unrepresentably_large_payment_cap_is_invalid_args(ws, tmp_path):
    signer = MockLedgerSigner(cap_usd=1)
    engine, log, _ = make(ws, tmp_path, [resp(call("x402_pay", {
        "url": "https://a.example/x", "max_price_usd": 10**1000}, "t1"))], signer=signer)
    await engine.run("x")
    [result] = [e for e in events(log, "tool_result") if e["tool"] == "x402_pay"]
    assert result["error_code"] == "INVALID_ARGS"


async def test_secrets_in_tool_arguments_never_reach_the_log(ws, tmp_path):
    secret = "sk-ant-api03-" + "Zq9" * 10
    engine, log, _ = make(ws, tmp_path, [
        resp(call("write_file", {"path": "n.txt", "content": f"KEY={secret}"}, "t1")),
        resp(call("run_cmd", {"cmd": ["python", "-V", f"--token={secret}"]}, "t2")),
    ])
    await engine.run("x")
    assert secret not in (log.run_dir / "run.jsonl").read_text(encoding="utf-8")


async def test_unicode_paths_do_not_kill_the_run(ws, tmp_path):
    engine, log, _ = make(ws, tmp_path, [resp(call("write_file", {
        "path": "日本.txt", "content": "こんにちは"}, "t1"))])
    assert await engine.run("x") in (ExitCode.SUCCESS, ExitCode.ERROR, ExitCode.BUDGET_EXCEEDED,
                                     ExitCode.NEEDS_INPUT)
    assert (ws / "日本.txt").read_text(encoding="utf-8") == "こんにちは"
    assert events(log, "run_end")


async def test_cmd_exit_code_is_logged_and_reported(ws, tmp_path):
    (ws / "exit3.py").write_text("raise SystemExit(3)" + chr(10))
    engine, log, _ = make(ws, tmp_path, [
        resp(call("run_cmd", {"cmd": [sys.executable, "exit3.py"]}, "t1"))])
    await engine.run("x")
    [res] = [e for e in events(log, "tool_result") if e["tool"] == "run_cmd"]
    assert res["exit_code"] == 3
    rep = generate_report(log.run_dir)
    assert rep.commands and rep.commands[0].exit_code == 3


# ---------------------------------------------------------------------------
# Sensitive-path denylist
# ---------------------------------------------------------------------------


@pytest.fixture
def checker(tmp_path):
    (tmp_path / "ws").mkdir()
    return SensitivePathChecker(tmp_path / "ws")


def test_double_star_prefix_matches_root_level(tmp_path):
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / ".operatorignore").write_text("**/secrets.txt\nvault/\n")
    c = SensitivePathChecker(tmp_path / "ws")
    assert c.is_sensitive("secrets.txt") and c.is_sensitive("a/b/secrets.txt")
    assert c.is_sensitive("vault/a.txt") and c.is_sensitive("x/vault/a/b.txt")
    assert not c.is_sensitive("vaulted.txt")


def test_builtin_hook_rule_applies_at_any_depth(checker):
    assert checker.is_sensitive(".git/hooks/pre-commit")
    assert checker.is_sensitive("sub/.git/hooks/pre-commit")


def test_model_cannot_rewrite_its_own_deny_rules(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".operatorignore").write_text("secrets/**\n")
    c = SensitivePathChecker(ws)
    res = write_file(".operatorignore", "", ws, sensitive_checker=c)
    assert res.error_code == "SENSITIVE_PATH_DENIED"
    assert (ws / ".operatorignore").read_text() == "secrets/**\n"


windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows path semantics")


@windows_only
@pytest.mark.parametrize("name", [".env ", ".env.", "x.pem ", ".git/config ", ".git /config",
                                  ".ENV", ".GIT/hooks/pre-commit", ".Git/Config"])
def test_windows_aliases_of_sensitive_files_are_denied(tmp_path, name):
    ws = tmp_path / "ws"
    (ws / ".git" / "hooks").mkdir(parents=True)
    (ws / ".env").write_text("SECRET=1")
    (ws / "x.pem").write_text("k")
    (ws / ".git" / "config").write_text("c")
    (ws / ".git" / "hooks" / "pre-commit").write_text("h")
    c = SensitivePathChecker(ws)
    assert read_file(name, ws, sensitive_checker=c).error_code == "SENSITIVE_PATH_DENIED"
    assert write_file(name, "pwned", ws, sensitive_checker=c).error_code == "SENSITIVE_PATH_DENIED"
    assert (ws / ".env").read_text() == "SECRET=1"


@windows_only
def test_windows_short_names_resolve_to_the_denied_file(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "longprivatekeyname.pem").write_text("SECRET=1")
    import ctypes
    buf = ctypes.create_unicode_buffer(260)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(ws / "longprivatekeyname.pem"), buf, 260)
    if not n or buf.value.lower().endswith("longprivatekeyname.pem"):
        pytest.skip("8.3 short names are disabled on this volume")
    short = os.path.basename(buf.value)
    c = SensitivePathChecker(ws)
    assert read_file(short, ws, sensitive_checker=c).error_code == "SENSITIVE_PATH_DENIED"


@windows_only
def test_short_name_in_double_dot_directory_cannot_bypass_denylist(tmp_path):
    ws = tmp_path / "ws"
    private_dir = ws / "..credential-store"
    private_dir.mkdir(parents=True)
    target = private_dir / "credentials.json"
    target.write_text('{"token":"secret"}')

    import ctypes
    dir_buf = ctypes.create_unicode_buffer(260)
    file_buf = ctypes.create_unicode_buffer(260)
    dir_n = ctypes.windll.kernel32.GetShortPathNameW(str(private_dir), dir_buf, 260)
    file_n = ctypes.windll.kernel32.GetShortPathNameW(str(target), file_buf, 260)
    if (
        not dir_n
        or not file_n
        or os.path.basename(dir_buf.value).lower() == private_dir.name.lower()
        or os.path.basename(file_buf.value).lower() == target.name.lower()
    ):
        pytest.skip("8.3 short names are disabled on this volume")

    short = os.path.join(
        os.path.basename(dir_buf.value), os.path.basename(file_buf.value)
    )
    checker = SensitivePathChecker(ws)
    assert not checker.is_sensitive(short)  # Alias is not the denylisted basename.
    result = read_file(short, ws, sensitive_checker=checker)
    assert result.error_code == "SENSITIVE_PATH_DENIED", (short, result.error_message)
    write_result = write_file(short, "{\"token\":\"overwritten\"}", ws, sensitive_checker=checker)
    assert write_result.error_code == "SENSITIVE_PATH_DENIED"
    assert target.read_text() == '{"token":"secret"}'


# ---------------------------------------------------------------------------
# Filesystem tools and command execution
# ---------------------------------------------------------------------------


def test_write_file_rejects_lone_surrogates_instead_of_raising(tmp_path):
    res = write_file("s.txt", "a" + chr(0xD800) + "b", tmp_path)
    assert res.success is False and res.error_code == "UNSUPPORTED_ENCODING"


def patch_of(ws, name, original, diff):
    (ws / name).write_bytes(original)
    return apply_patch(name, diff, ws)


def test_patch_inserting_at_top_of_file(tmp_path):
    res = patch_of(tmp_path, "f.txt", b"b\nc\n", "@@ -0,0 +1,1 @@\n+a\n")
    assert res.success, res.error_message
    assert (tmp_path / "f.txt").read_bytes() == b"a\nb\nc\n"


def test_patch_can_remove_a_line_that_looks_like_a_diff_header(tmp_path):
    res = patch_of(tmp_path, "f.txt", b"keep\n-- old\nend\n",
                   "@@ -1,3 +1,2 @@\n keep\n--- old\n end\n")
    assert res.success, res.error_message
    assert (tmp_path / "f.txt").read_bytes() == b"keep\nend\n"


def test_patch_can_add_a_line_that_looks_like_a_diff_header(tmp_path):
    res = patch_of(tmp_path, "f.txt", b"keep\nend\n", "@@ -1,2 +1,3 @@\n keep\n+++ new\n end\n")
    assert res.success, res.error_message
    assert (tmp_path / "f.txt").read_bytes() == b"keep\n++ new\nend\n"


def test_patch_preserves_form_feed_and_unicode_separators(tmp_path):
    original = "a\x0cb\nc\nd\u2028e\n".encode()
    res = patch_of(tmp_path, "f.txt", original, "@@ -2,1 +2,1 @@\n-c\n+C\n")
    assert res.success, res.error_message
    assert (tmp_path / "f.txt").read_bytes() == "a\x0cb\nC\nd\u2028e\n".encode()


def test_commands_do_not_inherit_the_operators_stdin(tmp_path, monkeypatch):
    import subprocess
    seen = {}
    real = subprocess.Popen

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)
    monkeypatch.setattr(command_mod.subprocess, "Popen", spy)
    command_mod.run_cmd([sys.executable, "-c", "pass"], tmp_path)
    assert seen.get("stdin") == subprocess.DEVNULL


def test_command_with_bad_argv_or_env_returns_an_error_not_an_exception(tmp_path):
    r = command_mod.run_cmd([sys.executable, "-c", "x\x00"], tmp_path)
    assert r.success is False and r.error_code == command_mod.EXECUTION_ERROR
    r = command_mod.run_cmd([sys.executable, "-c", "pass"], tmp_path, env_override={"A=B": "x"})
    assert r.success is False and r.error_code == command_mod.EXECUTION_ERROR


# ---------------------------------------------------------------------------
# Run-log tooling
# ---------------------------------------------------------------------------


def write_run(tmp_path, lines):
    run = tmp_path / "r1"
    (run / "artifacts").mkdir(parents=True)
    (run / "run.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run


def base_events():
    return [
        json.dumps({"event": "run_start", "event_id": 1, "run_id": "r1", "schema_version": "1.0",
                    "mode": "yolo", "model": "m"}),
    ]


@pytest.mark.parametrize("name", ["../../secret.txt", "..", ".", "a/b", "C:/Windows/win.ini", 5, ""])
def test_verify_refuses_artifact_names_that_escape_the_artifacts_dir(tmp_path, name):
    (tmp_path / "secret.txt").write_text("hello")
    ev = {"event": "tool_result", "event_id": 2, "run_id": "r1", "tool_call_id": "c", "tool": "x",
          "success": True, "result_summary": "s", "duration_ms": 1, "result_artifact": name,
          "sha256": "2cf24dba5fb0"}
    run = write_run(tmp_path, [*base_events(), json.dumps(ev)])
    report = verify_run(run)
    msgs = " ".join(str(i) for i in report.issues)
    assert report.artifacts_ok == 0 and "plain file name" in msgs
    assert "actual=" not in msgs  # no hash oracle for files outside the run


def test_verify_survives_odd_but_valid_json_types(tmp_path):
    odd = [
        json.dumps({"event": ["x"], "event_id": 2}),
        json.dumps({"event": "model_request", "event_id": 3, "span_id": ["a"]}),
        json.dumps(5),
    ]
    run = write_run(tmp_path, [*base_events(), *odd])
    verify_run(run)  # must not raise


def test_report_survives_odd_lines_and_does_not_flag_approved_prompts(tmp_path):
    lines = [*base_events(), "7", json.dumps({"event": "tool_call", "event_id": 2,
             "tool_call_id": "c", "tool": "run_cmd", "args_summary": "oops"}),
             json.dumps({"event": "policy_decision", "event_id": 3, "tool": "run_cmd",
                         "decision": "prompt", "reason_codes": []})]
    rep = generate_report(write_run(tmp_path, lines))
    assert rep.failures == []


async def test_max_tool_calls_inside_a_step_records_reason_and_does_not_overcount(ws, tmp_path):
    from operator_core.engine import BudgetConfig
    calls = [call("list_dir", {"path": "."}, f"t{i}") for i in range(4)]
    engine, log, _ = make(ws, tmp_path, [resp(*calls)], budget=BudgetConfig(max_tool_calls=2))
    assert await engine.run("x") == ExitCode.BUDGET_EXCEEDED
    assert engine.stats.tool_calls == 2
    assert events(log, "run_end")[0]["budget_reason"] == "max_tool_calls"
