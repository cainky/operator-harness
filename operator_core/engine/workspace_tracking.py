"""Keeping the workspace index in step with tool results."""

from __future__ import annotations

from operator_core.engine._log_text import _bounded_log_text, _loggable
from operator_core.engine._results import _failure_details
from operator_core.engine.compaction import WorkspaceIndex, format_cmd_summary
from operator_core.provider import ToolCall
from operator_core.tools.base import ToolResult
from operator_core.tools.command import CmdResult
from operator_core.tools.filesystem import (
    ApplyPatchResult,
    DeleteResult,
    ReadResult,
    WriteResult,
)


def record_tool_result(
    index: WorkspaceIndex, step: int, tool_call: ToolCall, result: ToolResult,
) -> None:
    """Update the workspace index from a tool result."""
    # Record failures
    if not result.success:
        error_code, error_message = _failure_details(result)
        bounded_code, _ = _bounded_log_text(error_code, 256, keep_tail=False)
        bounded_message, _ = _bounded_log_text(error_message, 2048)
        index.record_failure(
            step, _loggable(tool_call.name), bounded_code or "UNKNOWN", bounded_message or ""
        )
        return

    if isinstance(result, ReadResult) and result.success:
        path = (tool_call.arguments or {}).get("path", "")
        index.record_read(path, result.content_hash, step)

    elif isinstance(result, WriteResult) and result.success:
        path = (tool_call.arguments or {}).get("path", "")
        index.record_write(path, result.new_hash, step)

    elif isinstance(result, ApplyPatchResult) and result.success:
        path = (tool_call.arguments or {}).get("path", "")
        index.record_patch(
            path, result.old_hash, result.new_hash, step
        )

    elif isinstance(result, DeleteResult) and result.success:
        path = (tool_call.arguments or {}).get("path", "")
        index.record_delete(path, step)

    elif isinstance(result, CmdResult) and result.success:
        cmd = (tool_call.arguments or {}).get("cmd", [])
        index.record_cmd(format_cmd_summary(cmd), step)
