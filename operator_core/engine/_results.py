"""Summaries and message content derived from tool results."""

from __future__ import annotations

import re

from operator_core.engine._log_text import _bounded_log_text
from operator_core.engine.repair_hints import format_error_with_hint
from operator_core.tools.base import ToolResult
from operator_core.tools.command import COMMAND_FAILED, CmdResult
from operator_core.tools.filesystem import (
    ApplyPatchResult,
    DeleteResult,
    ListDirResult,
    ReadResult,
    WriteResult,
)

# How test runners and compilers start the report of a failure.
_FAILURE_LINE = re.compile(
    r"\s*(?:not ok\b|(?:--- )?FAIL(?:ED|URE)?\b|ERROR\b|error\b|E  +\S|[\u2715\u2716\u2717\u25cf])"
    r"|(?!\s*(?:ok\b|[\u2713\u2714])).*(?:\w(?:Error|Exception)\b|\berror(?:\[\w+\]| [A-Z]+\d+)?:|\bpanicked at\b)"
)
_LINES_PER_FAILURE = 9
_MAX_LINE = 300


def _failures(text: str, max_bytes: int) -> str:
    """The failures reported in ``text``, each with the lines that follow it."""
    kept: list[str] = []
    size = following = 0
    skipped = False
    for line in text.splitlines():
        line = line[:_MAX_LINE]
        if _FAILURE_LINE.match(line):
            following = _LINES_PER_FAILURE
        if not following:
            skipped = True
            continue
        following -= 1
        added = (["[...]"] if skipped and kept else []) + [line]
        size += sum(len(part.encode("utf-8")) + 1 for part in added)
        if size > max_bytes:
            break
        kept += added
        skipped = False
    return "\n".join(kept)


def _shortened(encoded: bytes, limit: int) -> str:
    """The end of an output, after the failures reported before it, within ``limit`` bytes."""
    separator = "\n[...]\n"
    half = limit // 2
    failures = _failures(encoded[:-(limit - half)].decode("utf-8", errors="ignore"), half - len(separator))
    if failures:
        limit -= len(failures.encode("utf-8")) + len(separator)
        failures += separator
    return failures + (encoded[-limit:].decode("utf-8", errors="ignore") if limit else "")


def _failure_details(result: ToolResult) -> tuple[str, str]:
    """Provide consistent failure details even when a runner omits its error fields."""
    if isinstance(result, CmdResult):
        code = result.error_code or COMMAND_FAILED
        message = result.error_message or (
            f"Command exited with code {result.exit_code}" if result.exit_code is not None
            else "Command failed without an exit code"
        )
        return code, message
    return result.error_code or "UNKNOWN", result.error_message or "Unknown error"


def _summarize_result(result: ToolResult) -> str:
    """Create a summary of a successful tool result for logging."""
    # Handle specific result types
    if isinstance(result, ReadResult):
        if result.is_binary:
            return f"Binary file, {result.total_bytes} bytes"
        return f"Read {result.lines_in_excerpt} lines ({result.start_line}-{result.end_line})"

    if isinstance(result, WriteResult):
        return f"Wrote {result.bytes_written} bytes"

    if isinstance(result, ListDirResult):
        qualifier = "at least " if result.count_is_lower_bound else ""
        suffix = " (scan capped)" if result.count_is_lower_bound else ""
        return f"Listed {qualifier}{result.total_count} entries{suffix}"

    if isinstance(result, CmdResult):
        return f"Exit code {result.exit_code}"

    if isinstance(result, ApplyPatchResult):
        return f"+{result.lines_added}/-{result.lines_removed} lines"

    return "Success"


def _command_output(result: CmdResult, max_bytes: int | None = None) -> str:
    """Format captured streams and indicate incomplete output."""
    parts: list[str] = []
    streams = [("stdout", result.stdout, result.stdout_truncated),
               ("stderr", result.stderr, result.stderr_truncated)]
    encoded_streams = [content.encode("utf-8") for _, content, _ in streams]
    limits = [len(content) for content in encoded_streams]
    if max_bytes is not None:
        active = sum(bool(content) for content in encoded_streams)
        share = max(0, max_bytes) // active if active else 0
        limits = [min(len(content), share) for content in encoded_streams]
        remaining = max(0, max_bytes) - sum(limits)
        for index, content in enumerate(encoded_streams):
            extra = min(len(content) - limits[index], remaining)
            limits[index] += extra
            remaining -= extra
    for (name, content, truncated), encoded, limit in zip(streams, encoded_streams, limits, strict=True):
        if len(encoded) > limit:
            content = _shortened(encoded, limit)
            truncated = True
        if truncated:
            parts.append(f"[{name} truncated; output omitted]")
        if content:
            parts.append(f"{name}:\n{content}")
    return "\n".join(parts)


def _result_to_content(result: ToolResult, *, max_command_bytes: int | None = None) -> str:
    """Convert tool result to message content."""
    if not result.success:
        error_code, error_message = _failure_details(result)
        output_limit = max_command_bytes
        if isinstance(result, CmdResult) and max_command_bytes is not None:
            code_bytes = error_code.encode("utf-8")
            code_limit = min(128, max_command_bytes // 4)
            if len(code_bytes) > code_limit:
                code_bytes = code_bytes[:code_limit]
                error_code = code_bytes.decode("utf-8", errors="ignore") + " [error code truncated]"
            message_bytes = error_message.encode("utf-8")
            message_limit = (max_command_bytes // 2 if result.stdout or result.stderr
                             else max_command_bytes - len(code_bytes))
            if len(message_bytes) > message_limit:
                message_bytes = message_bytes[-message_limit:] if message_limit else b""
                error_message = "[error message truncated; output omitted] " + message_bytes.decode(
                    "utf-8", errors="ignore"
                )
            output_limit = max(0, max_command_bytes - len(code_bytes) - len(message_bytes))
        # Use structured repair hints for errors
        message = format_error_with_hint(error_code, error_message)
        output = _command_output(result, output_limit) if isinstance(result, CmdResult) else ""
        return f"{message}\n{output}" if output else message

    # Handle specific result types
    if isinstance(result, ReadResult):
        if result.is_binary:
            return f"[Binary file, {result.total_bytes} bytes, hash: {result.content_hash}]"
        content = result.content or ""
        if result.truncated:
            content += f"\n[Truncated, showing lines {result.start_line}-{result.end_line} of {result.total_lines}]"
        elif not content and result.start_line > 1:
            content = f"[Nothing from line {result.start_line} on; the file has {result.total_lines} lines]"
        return content

    if isinstance(result, WriteResult):
        return f"File written successfully. {result.bytes_written} bytes, hash: {result.new_hash}"

    if isinstance(result, ListDirResult):
        lines = []
        for entry in result.entries:
            prefix = "[DIR]" if entry.is_dir else f"{entry.size:>8}"
            lines.append(f"{prefix} {entry.name}")
        if result.truncated:
            if result.count_is_lower_bound:
                lines.append(f"[Scan capped; at least {result.total_count} entries]")
            else:
                lines.append(f"[...and {result.total_count - len(result.entries)} more]")
        return "\n".join(lines) or "[Empty directory]"

    if isinstance(result, DeleteResult):
        return "File deleted successfully."

    if isinstance(result, ApplyPatchResult):
        return f"Patch applied. +{result.lines_added}/-{result.lines_removed} lines. New hash: {result.new_hash}"

    if isinstance(result, CmdResult):
        return _command_output(result, max_command_bytes) or f"[No output, exit code {result.exit_code}]"

    return "Success"


def tool_result_log_fields(result: ToolResult) -> tuple[str | None, str, bool]:
    """Bounded (error_code, result_summary, truncated) for a tool_result event."""
    error_code, code_truncated = _bounded_log_text(result.error_code, 256, keep_tail=False)
    if result.success:
        result_summary, summary_truncated = _bounded_log_text(_summarize_result(result), 2300)
    else:
        summary_code, summary_message = _failure_details(result)
        summary_code, _ = _bounded_log_text(summary_code, 256, keep_tail=False)
        error_message, summary_truncated = _bounded_log_text(summary_message, 2048)
        result_summary = f"Error: {summary_code}: {error_message}"
    return error_code, result_summary, code_truncated or summary_truncated
