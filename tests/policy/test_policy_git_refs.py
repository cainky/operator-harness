"""Check Git reference classification against actual Git behavior."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from operator_core.policy.classifier import CommandCategory, classify_command
from operator_core.policy.engine import Mode, PolicyDecision, PolicyEngine


@pytest.fixture
def git_repo(tmp_path):
    executable = shutil.which("git")
    if executable is None:
        pytest.skip("Git is unavailable")
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0")

    def git(*args):
        return subprocess.run([executable, *args], cwd=tmp_path, env=env, capture_output=True,
                              text=True, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    git("init", "-q")
    (tmp_path / "tracked.txt").write_text("test\n", encoding="utf-8")
    git("add", "tracked.txt")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "initial")
    return git


@pytest.mark.parametrize("kind,option", [("tag", "--sort=refname"), ("tag", "--format=%(refname)"),
                                         ("branch", "--sort=refname"), ("branch", "--format=%(refname)")])
def test_formatting_options_do_not_make_ref_creation_read_only(git_repo, kind, option):
    argv = ["git", kind, option, "probe-ref"]
    assert classify_command(argv).category == CommandCategory.DANGEROUS
    assert PolicyEngine(Mode.NORMAL, interactive=False).check_command(argv).decision == PolicyDecision.DENY
    git_repo(*argv[1:])
    namespace = "tags" if kind == "tag" else "heads"
    git_repo("show-ref", "--verify", "--quiet", f"refs/{namespace}/probe-ref")


@pytest.mark.parametrize("kind", ["branch", "tag"])
def test_format_value_that_looks_like_listing_does_not_hide_creation(git_repo, kind):
    argv = ["git", kind, "--format", "--list", "probe-ref"]
    assert classify_command(argv).category == CommandCategory.DANGEROUS
    git_repo(*argv[1:])
    namespace = "tags" if kind == "tag" else "heads"
    git_repo("show-ref", "--verify", "--quiet", f"refs/{namespace}/probe-ref")


def test_unset_upstream_changes_branch_configuration(git_repo):
    branch = git_repo("branch", "--show-current").stdout.strip()
    git_repo("config", f"branch.{branch}.remote", ".")
    git_repo("config", f"branch.{branch}.merge", f"refs/heads/{branch}")
    argv = ["git", "branch", "--unset-upstream"]
    assert classify_command(argv).category == CommandCategory.DANGEROUS
    assert PolicyEngine(Mode.YOLO, interactive=False).check_command(argv).decision == PolicyDecision.DENY
    git_repo(*argv[1:])
    assert f"branch.{branch}.remote" not in git_repo("config", "--list").stdout


def test_config_show_scope_is_a_display_modifier_not_a_read_action(git_repo):
    argv = ["git", "config", "--show-scope", "probe.item", "value"]
    result = classify_command(argv)
    assert result.category == CommandCategory.DANGEROUS
    assert "git_config_write" in result.reason_codes
    assert PolicyEngine(Mode.NORMAL, interactive=False).check_command(argv).decision == PolicyDecision.DENY
    git_repo(*argv[1:])
    assert git_repo("config", "--get", "probe.item").stdout.strip() == "value"
    assert classify_command(["git", "config", "--show-scope", "--list"]).category == CommandCategory.ALLOWLISTED


@pytest.mark.parametrize("config_option", [
    ["--config-env=probe.item=OPERATOR_TEST_CONFIG"],
    ["--config-env", "probe.item=OPERATOR_TEST_CONFIG"],
])
def test_config_env_override_spellings_are_dangerous(tmp_path, config_option):
    executable = shutil.which("git")
    if executable is None:
        pytest.skip("Git is unavailable")
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, OPERATOR_TEST_CONFIG="value")
    argv = ["git", *config_option, "config", "--get", "probe.item"]
    result = classify_command(argv)
    assert result.category == CommandCategory.DANGEROUS
    assert "git_config_override" in result.reason_codes
    assert PolicyEngine(Mode.YOLO, interactive=False).check_command(argv).decision == PolicyDecision.DENY
    run = subprocess.run([executable, *argv[1:]], cwd=tmp_path, env=env, capture_output=True,
                         text=True, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert run.stdout.strip() == "value"
