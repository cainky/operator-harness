"""subprocess.run / Popen that never open a console window on Windows.

A child started without CREATE_NO_WINDOW from a process that has no console (the
MCP server, a scheduled task, another tool launching the harness) gets a visible
console window that steals focus. Every helper process the harness starts goes
through here; tests/tools/test_no_window.py fails if one doesn't.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

# CreateProcess can search the parent's current directory before PATH for a bare
# executable name. That lets a workspace-provided `docker.exe`, `wsl.exe`, etc.
# shadow the trusted helper when the operator was launched from that workspace.
# NeedCurrentDirectoryForExePathW omits that search when this variable is present.
if sys.platform == "win32":
    os.environ.setdefault("NoDefaultCurrentDirectoryInExePath", "1")


def _flags(kwargs: dict[str, Any]) -> dict[str, Any]:
    if sys.platform == "win32":
        # Reassert immediately before launch in case application code cleared it.
        os.environ.setdefault("NoDefaultCurrentDirectoryInExePath", "1")
    kwargs["creationflags"] = kwargs.get("creationflags", 0) | NO_WINDOW
    return kwargs


def run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess:
    return subprocess.run(*args, **_flags(kwargs))


def Popen(*args: Any, **kwargs: Any) -> subprocess.Popen:  # noqa: N802 - mirrors subprocess
    return subprocess.Popen(*args, **_flags(kwargs))
