"""Pass/fail decision and failure text for operator-supplied completion checks."""

from __future__ import annotations

from operator_core.engine._results import _command_output
from operator_core.tools.command import CmdResult


def check_passed(res: CmdResult) -> bool:
    """A check passes only on a clean, confirmed exit code 0."""
    return (res.success is True and type(res.exit_code) is int and res.exit_code == 0
            and res.error_code is None and res.error_message is None)


def format_failed_check(shown: str, res: CmdResult) -> str:
    """Bounded report for one failed check (redact ``res`` first if needed)."""
    output = _command_output(res, max_bytes=2000)
    why = res.error_code or "runner reported failure"
    why_bytes = why.encode("utf-8")
    if len(why_bytes) > 128:
        why = why_bytes[:128].decode("utf-8", errors="ignore") + " [error code truncated]"
    if res.exit_code is not None:
        why += f", exit {res.exit_code}"
    return f"{shown}\n[{why}]\n{output}".rstrip()
