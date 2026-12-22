"""Runner protocol for command execution backends."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from operator_core._json_values import validate_json_values
from operator_core.redaction import RedactionInfo, Redactor
from operator_core.tools.command import KILL_FAILED, CmdResult


def redact_command_result(result: CmdResult, redactor: Redactor) -> RedactionInfo:
    """Redact command streams and errors in place and combine their metadata."""
    combined = RedactionInfo()
    for field in ("stdout", "stderr", "error_code", "error_message"):
        value = getattr(result, field)
        if not value:
            continue
        redacted, info = redactor.redact(value)
        setattr(result, field, redacted)
        for key, count in info.counts.items():
            combined.counts[key] = combined.counts.get(key, 0) + count
        combined.warnings.extend(info.warnings)
    combined.applied = sum(combined.counts.values()) > 0
    combined.warnings = list(dict.fromkeys(combined.warnings))
    return combined


def normalize_command_result(result: object) -> CmdResult:
    """Reject malformed or contradictory runner results before reporting them."""
    cleanup_failed = isinstance(result, CmdResult) and getattr(result, "error_code", None) == KILL_FAILED
    try:
        if not isinstance(result, CmdResult):
            raise TypeError("expected CmdResult")
        # Pydantic models can be mutated after construction, so validate a copy.
        result = CmdResult.model_validate(result.model_dump(warnings=False), strict=True)
        validate_json_values([result.stdout, result.stderr, result.error_code, result.error_message])
    except Exception:
        return CmdResult(success=False,
                         error_code=KILL_FAILED if cleanup_failed else "INVALID_RUNNER_RESULT",
                         error_message="Runner returned an invalid result")
    if cleanup_failed:
        result.success = False
        if result.error_message is None:
            result.error_message = "Runner reported unconfirmed process cleanup"
    elif result.success and (result.exit_code != 0 or result.error_code is not None
                             or result.error_message is not None):
        result.success = False
        result.error_code = "INVALID_RUNNER_RESULT"
        result.error_message = "Runner returned an invalid result"
    return result


class Runner(Protocol):
    """Protocol for command execution backends.

    Implementations must provide run_cmd with identical semantics:
    - Validate cwd within workspace
    - Stream capture with ring buffer truncation
    - Timeout with graceful then force kill
    - Return CmdResult with consistent error codes

    Implementations must confirm cleanup through close(), including no-op cleanup.
    An unconfirmed close may be retried and must be safe to call again.
    """

    def run_cmd(
        self,
        cmd: list[str],
        workspace_root: Path,
        cwd: str = ".",
        timeout_s: float = 60,
        max_output_bytes: int = 1024 * 1024,
        env_override: dict[str, str] | None = None,
    ) -> CmdResult:
        """Execute a command with streaming output capture.

        Args:
            cmd: Command and arguments as list
            workspace_root: Workspace root directory
            cwd: Working directory relative to workspace (default ".")
            timeout_s: Timeout in seconds (default 60)
            max_output_bytes: Max bytes to capture per stream (default 1MB)
            env_override: Additional environment variables

        Returns:
            CmdResult with execution results
        """
        ...

    def close(self) -> bool:
        """Clean up runner resources and return True only when cleanup is confirmed.

        Called at end of the run, before successful finalization. Return False if
        cleanup cannot be confirmed. No-op implementations must return True.
        """
        ...
