#!/usr/bin/env python3
"""WSL-side command executor.

IMPORTANT: This module runs inside WSL and must be completely standalone.
It uses ONLY standard library - no external dependencies allowed.

Protocol:
    stdin: JSON with fields:
        - argv: list[str] - command and arguments
        - cwd: str - working directory (WSL path)
        - env: dict[str, str] | None - environment override

    stdout/stderr: forwarded from child process
    exit code: child exit code, or error codes:
        - 98: cwd error
        - 99: execution error
        - 126: permission denied
        - 127: command not found
"""

# STANDALONE MODULE - NO IMPORTS FROM operator_core
# This runs inside WSL which may not have our dependencies installed

import json
import os
import subprocess
import sys

_SAFE_ENV = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TERM",
    "TMPDIR", "EDITOR", "VISUAL",
})

def main():
    # type: () -> int
    """Execute command from JSON payload on stdin."""
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError as e:
        sys.stderr.write(f"WSL_EXEC_JSON_ERROR: {e}\n")
        return 99

    argv = payload.get("argv")
    cwd = payload.get("cwd")
    env_override = payload.get("env")

    if not argv:
        sys.stderr.write("WSL_EXEC_ERROR: argv is required\n")
        return 99

    if not cwd:
        sys.stderr.write("WSL_EXEC_ERROR: cwd is required\n")
        return 99

    # Build environment from an allowlist, never the whole inherited environment.
    env = {k: v for k, v in os.environ.items() if k in _SAFE_ENV}
    if env_override:
        env.update(env_override)

    # Change to working directory
    try:
        os.chdir(cwd)
    except FileNotFoundError:
        sys.stderr.write(f"WSL_EXEC_CWD_ERROR: Directory not found: {cwd}\n")
        return 98
    except PermissionError:
        sys.stderr.write(f"WSL_EXEC_CWD_ERROR: Permission denied: {cwd}\n")
        return 98
    except Exception as e:
        sys.stderr.write(f"WSL_EXEC_CWD_ERROR: {e}\n")
        return 98

    # Execute command
    try:
        # Use Popen to forward stdout/stderr in real-time
        proc = subprocess.Popen(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=None,  # Inherit - goes to our stdout
            stderr=None,  # Inherit - goes to our stderr
        )
        return proc.wait()
    except FileNotFoundError:
        sys.stderr.write(f"WSL_EXEC_NOT_FOUND: {argv[0]}\n")
        return 127
    except PermissionError:
        sys.stderr.write(f"WSL_EXEC_PERMISSION_ERROR: {argv[0]}\n")
        return 126
    except Exception as e:
        sys.stderr.write(f"WSL_EXEC_ERROR: {e}\n")
        return 99


if __name__ == "__main__":
    raise SystemExit(main())
