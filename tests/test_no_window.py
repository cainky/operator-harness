"""Every process the harness starts is windowless (no console window flashes)."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from unittest.mock import patch

from operator_core import _subproc

PKG = Path(__file__).resolve().parents[1] / "operator_core"
# _wsl_exec.py runs inside Linux (no windows); _subproc.py is the wrapper itself.
EXEMPT = {"_wsl_exec.py", "_subproc.py"}


def test_no_direct_subprocess_call_without_creationflags():
    offenders = []
    for path in PKG.rglob("*.py"):
        if path.name in EXEMPT:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"
                    and node.func.attr in ("run", "Popen", "call", "check_call", "check_output")
                    and not any(k.arg == "creationflags" for k in node.keywords)):
                offenders.append(f"{path.relative_to(PKG)}:{node.lineno}")
    assert not offenders, f"use operator_core._subproc (windowless): {offenders}"


def test_wrapper_adds_no_window_flag():
    with patch.object(subprocess, "run") as run:
        _subproc.run(["x"], creationflags=0x10)
    assert run.call_args.kwargs["creationflags"] == 0x10 | _subproc.NO_WINDOW
