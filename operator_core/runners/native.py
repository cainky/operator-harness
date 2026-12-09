"""Native runner - executes commands directly on the host OS."""

from __future__ import annotations

from pathlib import Path

from operator_core.tools.command import CmdResult, run_cmd


class NativeRunner:
    """Execute commands directly on the host operating system.

    This is the default runner that wraps the existing run_cmd implementation.
    On Windows, commands run natively. On Unix, commands run natively.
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

        Delegates to the existing run_cmd implementation in tools.command.
        """
        return run_cmd(
            cmd=cmd,
            workspace_root=workspace_root,
            cwd=cwd,
            timeout_s=timeout_s,
            max_output_bytes=max_output_bytes,
            env_override=env_override,
        )

    def close(self) -> None:
        """No-op for native runner."""
