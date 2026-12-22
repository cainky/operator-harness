"""Native runner - executes commands directly on the host OS."""

from __future__ import annotations

from pathlib import Path

from operator_core.runners._lifecycle import _RunnerLifecycle
from operator_core.tools.command import CmdResult, run_cmd


class NativeRunner(_RunnerLifecycle):
    """Execute commands directly on the host operating system.

    This is the default runner that wraps the existing run_cmd implementation.
    On Windows, commands run natively. On Unix, commands run natively.
    """

    def __init__(self) -> None:
        super().__init__()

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

        Delegates to the existing run_cmd implementation in tools.command.
        """
        if not self._begin_command():
            return CmdResult(success=False, error_code="CANCELLED", error_message="Runner is closed")
        result = None
        try:
            result = run_cmd(
                cmd=cmd,
                workspace_root=workspace_root,
                cwd=cwd,
                timeout_s=timeout_s,
                max_output_bytes=max_output_bytes,
                env_override=env_override,
                cancellation_event=self._cancel_event,
            )
            return result
        finally:
            self._end_command(result)

    def close(self) -> bool:
        """Cancel active commands and wait for their process-tree cleanup."""
        return self._close_commands()
