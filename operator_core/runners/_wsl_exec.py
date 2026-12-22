#!/usr/bin/env python3
"""WSL-side command executor.

IMPORTANT: This module runs inside WSL and must be completely standalone.
It uses ONLY standard library - no external dependencies allowed.

Protocol:
    stdin: JSON with fields:
        - argv: list[str] - command and arguments
        - cwd: str - working directory (WSL path)
        - env: dict[str, str] | None - environment override
        - result_token: random host-generated receipt token

    After the JSON line, stdin remains open for one optional ``CANCEL`` line.

    stdout/stderr: forwarded from child process
    exit code: child exit code, or error codes:
        - 95: process-group cleanup could not be confirmed
        - 98: cwd error
        - 99: execution error
        - 126: permission denied
        - 127: command not found
"""

# STANDALONE MODULE - NO IMPORTS FROM operator_core
# This runs inside WSL which may not have our dependencies installed

import ctypes
import json
import os
import select
import signal
import subprocess
import sys
import time

_SAFE_ENV = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TERM",
    "TMPDIR", "EDITOR", "VISUAL",
})

_CLEANUP_TIMEOUT_S = 2.0
_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024


class _ControlReader:
    """Read newline-framed control messages without buffered-reader prefetch races."""

    def __init__(self, fd):
        self.fd = fd
        self.buffer = bytearray()

    def _take_line(self):
        newline = self.buffer.find(b"\n")
        if newline < 0:
            return None
        line = bytes(self.buffer[:newline])
        del self.buffer[:newline + 1]
        return line

    def read_line(self, *, limit, timeout=None):
        while True:
            line = self._take_line()
            if line is not None:
                if len(line) > limit:
                    raise ValueError("control line exceeds size limit")
                return line
            if len(self.buffer) > limit:
                raise ValueError("control line exceeds size limit")
            if timeout is not None:
                ready, _, _ = select.select([self.fd], [], [], timeout)
                if not ready:
                    return None
            chunk = os.read(self.fd, min(4096, limit + 1 - len(self.buffer)))
            if not chunk:
                return bytes(self.buffer) if self.buffer else b""
            self.buffer.extend(chunk)


def _kill_group_and_confirm_empty(pgid):
    """Kill one invocation's process group and wait briefly for it to disappear."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return True
    except OSError:
        return False

    deadline = time.monotonic() + _CLEANUP_TIMEOUT_S
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)


def _enable_child_subreaper():
    """Make orphaned descendants reparent to this helper for cleanup."""
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.restype = ctypes.c_int
    if prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _descendant_pids(root_pid):
    """Return all visible Linux descendants of root_pid using /proc PPIDs."""
    children = {}
    try:
        entries = os.scandir("/proc")
    except OSError:
        return None
    with entries:
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                with open(f"/proc/{entry.name}/stat", encoding="ascii") as stat_file:
                    stat = stat_file.read()
                fields = stat[stat.rfind(")") + 2:].split()
                parent = int(fields[1])
            except (OSError, ValueError, IndexError):
                continue
            children.setdefault(parent, []).append(int(entry.name))

    descendants = set()
    pending = [root_pid]
    while pending:
        for child in children.get(pending.pop(), ()):
            if child not in descendants:
                descendants.add(child)
                pending.append(child)
    return descendants


def _kill_descendants_and_confirm_empty(root_pid):
    """Kill and reap descendants, including those that started a new session."""
    deadline = time.monotonic() + _CLEANUP_TIMEOUT_S
    while True:
        descendants = _descendant_pids(root_pid)
        if descendants is None:
            return False
        if not descendants:
            return True
        for pid in descendants:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                return False
        while True:
            try:
                reaped, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if reaped == 0:
                break
        if time.monotonic() >= deadline:
            remaining = _descendant_pids(root_pid)
            return remaining == set()
        time.sleep(0.01)


def _write_result_receipt(token, cleanup_confirmed, outcome="child"):
    sys.stdout.write(f"\x1eOH_RESULT:{token}:{int(cleanup_confirmed)}:{outcome}\x1f\n")
    sys.stdout.flush()

def main():
    # type: () -> int
    """Execute command from JSON payload on stdin."""
    try:
        control = _ControlReader(sys.stdin.fileno())
        raw_payload = control.read_line(limit=_MAX_PAYLOAD_BYTES)
        payload = json.loads(raw_payload.decode("utf-8"))
    except json.JSONDecodeError as e:
        sys.stderr.write(f"WSL_EXEC_JSON_ERROR: {e}\n")
        return 99

    result_token = payload.get("result_token")
    if (
        not isinstance(result_token, str)
        or len(result_token) != 64
        or any(character not in "0123456789abcdef" for character in result_token)
    ):
        sys.stderr.write("WSL_EXEC_ERROR: invalid result token\n")
        return 99

    argv = payload.get("argv")
    cwd = payload.get("cwd")
    env_override = payload.get("env")

    if not argv:
        sys.stderr.write("WSL_EXEC_ERROR: argv is required\n")
        _write_result_receipt(result_token, True, "execution")
        return 99

    if not cwd:
        sys.stderr.write("WSL_EXEC_ERROR: cwd is required\n")
        _write_result_receipt(result_token, True, "execution")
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
        _write_result_receipt(result_token, True, "cwd")
        return 98
    except PermissionError:
        sys.stderr.write(f"WSL_EXEC_CWD_ERROR: Permission denied: {cwd}\n")
        _write_result_receipt(result_token, True, "cwd")
        return 98
    except Exception as e:
        sys.stderr.write(f"WSL_EXEC_CWD_ERROR: {e}\n")
        _write_result_receipt(result_token, True, "cwd")
        return 98

    # Execute command in a unique process group that can be cancelled from the
    # Windows runner without terminating unrelated work in the WSL distro.
    try:
        _enable_child_subreaper()
    except OSError as e:
        sys.stderr.write(f"WSL_EXEC_SUPERVISION_ERROR: {e}\n")
        _write_result_receipt(result_token, False)
        return 95

    proc = None
    outcome = "child"
    cleanup_confirmed = True
    try:
        proc = subprocess.Popen(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=None,
            stderr=None,
            start_new_session=True,
        )
        while True:
            control_line = control.read_line(limit=32, timeout=0.05)
            if control_line == b"" or (
                control_line is not None and control_line.strip().lower() == b"cancel"
            ):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                result = proc.wait()
                break
            try:
                result = proc.wait(timeout=0)
                break
            except subprocess.TimeoutExpired:
                continue
    except FileNotFoundError:
        sys.stderr.write(f"WSL_EXEC_NOT_FOUND: {argv[0]}\n")
        result = 127
        outcome = "not_found"
    except PermissionError:
        sys.stderr.write(f"WSL_EXEC_PERMISSION_ERROR: {argv[0]}\n")
        result = 126
    except Exception as e:
        sys.stderr.write(f"WSL_EXEC_ERROR: {e}\n")
        result = 99
        outcome = "execution"
    finally:
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=_CLEANUP_TIMEOUT_S)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            group_empty = _kill_group_and_confirm_empty(proc.pid)
            descendants_empty = _kill_descendants_and_confirm_empty(os.getpid())
            cleanup_confirmed = group_empty and descendants_empty

    if not cleanup_confirmed:
        sys.stderr.write("WSL_EXEC_CLEANUP_ERROR: process group did not become empty\n")
        result = 95
    _write_result_receipt(result_token, cleanup_confirmed, outcome)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
