"""Compare Go generate policy decisions with real directive execution."""

import os
import shutil
import subprocess

import pytest

from operator_core.policy.classifier import CommandCategory, classify_command
from operator_core.policy.engine import Mode, PolicyDecision, PolicyEngine


@pytest.mark.parametrize("options,suffix,executes", [
    (["-run", "-n"], " -n", True),
    (["--skip", "-n"], "", True),
    (["-n", "-n=false"], "", True),
    (["-n", "-run", "-n"], " -n", False),
    (["-n=false", "-n"], "", False),
])
def test_go_generate_dry_run_flag_matches_execution(tmp_path, options, suffix, executes):
    go = shutil.which("go")
    if go is None or shutil.which("python") is None:
        pytest.skip("Go and Python executables are required")
    (tmp_path / "go.mod").write_text("module example.test/probe\n\ngo 1.20\n", encoding="utf-8")
    (tmp_path / "probe.go").write_text(
        f"package probe\n//go:generate python marker.py{suffix}\n", encoding="utf-8"
    )
    (tmp_path / "marker.py").write_text(
        "from pathlib import Path\nPath('marker').write_text('ran')\n", encoding="utf-8"
    )
    env = os.environ.copy()
    env.update(GOWORK="off", GOFLAGS="", GOTOOLCHAIN="local", GOENV="off", GOPROXY="off")
    argv = ["go", "generate", *options]
    result = subprocess.run([go, *argv[1:]], cwd=tmp_path, env=env, capture_output=True, text=True,
                            check=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert result.returncode == 0
    assert (tmp_path / "marker").exists() is executes
    category = CommandCategory.DANGEROUS if executes else CommandCategory.ALLOWLISTED
    assert classify_command(argv).category == category
    if executes:
        assert PolicyEngine(Mode.NORMAL, interactive=False).check_command(argv).decision == PolicyDecision.DENY
