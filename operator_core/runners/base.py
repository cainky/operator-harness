"""Runner protocol for command execution backends."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from operator_core.tools.command import CmdResult


class Runner(Protocol):
    """Protocol for command execution backends.

    Implementations must provide run_cmd with identical semantics:
    - Validate cwd within workspace
    - Stream capture with ring buffer truncation
    - Timeout with graceful then force kill
    - Return CmdResult with consistent error codes

    Implementations may optionally override close() for cleanup
    (e.g., removing ephemeral containers).
    """

    def run_cmd(
        self,
        cmd: list[str],
        workspace_root: Path,
        cwd: str = ".",
        timeout_s: int = 60,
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

    def close(self) -> None:
        """Clean up runner resources.

        Called at end of operator-harness run. Default is no-op.
        Implementations must never raise during cleanup.
        """
        ...
