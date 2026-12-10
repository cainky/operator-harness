"""subprocess.run / Popen that never open a console window on Windows.

A child started without CREATE_NO_WINDOW from a process that has no console (the
MCP server, a scheduled task, another tool launching the harness) gets a visible
console window that steals focus. Every helper process the harness starts goes
through here; tests/test_no_window.py fails if one doesn't.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def _flags(kwargs: dict[str, Any]) -> dict[str, Any]:
    kwargs["creationflags"] = kwargs.get("creationflags", 0) | NO_WINDOW
    return kwargs


def run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess:
    return subprocess.run(*args, **_flags(kwargs))


def Popen(*args: Any, **kwargs: Any) -> subprocess.Popen:  # noqa: N802 - mirrors subprocess
    return subprocess.Popen(*args, **_flags(kwargs))
