"""Validation of model-supplied tool-call arguments and stop-tool usage."""

from __future__ import annotations

from typing import Any

from operator_core.engine.budget import _finite_nonnegative
from operator_core.policy.classifier import (
    MAX_CLASSIFIER_ARGUMENTS,
    MAX_CLASSIFIER_CHARACTERS,
)
from operator_core.provider import ToolCall

# Stop tools that terminate the agent loop
STOP_TOOLS = frozenset({"finish", "need_input", "abort"})


MAX_CMD_TIMEOUT_S = 3600


def _validate_run_cmd_args(cmd: Any, timeout_s: Any, cwd: Any) -> str | None:
    """Return an error message if run_cmd arguments are malformed, else None."""
    if not isinstance(cmd, list) or not cmd:
        return "cmd is required and must be a non-empty list of strings (argv)"
    if not isinstance(cmd[0], str) or not cmd[0]:
        return "cmd executable must be a non-empty string"
    if not all(isinstance(c, str) and "\x00" not in c for c in cmd):
        return "every cmd element must be a string without NUL bytes"
    if len(cmd) > MAX_CLASSIFIER_ARGUMENTS:
        return f"cmd exceeds the {MAX_CLASSIFIER_ARGUMENTS}-argument limit"
    if sum(len(arg) for arg in cmd) > MAX_CLASSIFIER_CHARACTERS:
        return f"cmd exceeds the {MAX_CLASSIFIER_CHARACTERS}-character limit"
    if (
        not _finite_nonnegative(timeout_s)
        or timeout_s < 1
    ):
        return "timeout_s must be a number >= 1"
    if not isinstance(cwd, str):
        return "cwd must be a string"
    return None


def validate_stop_tool(tool_calls: list[ToolCall]) -> str | None:
    """Validate stop tool usage.

    Stop tools must be the ONLY tool call in a response.

    Args:
        tool_calls: List of tool calls.

    Returns:
        Error message if invalid, None if valid.
    """
    stop_tools_present = [tc for tc in tool_calls if tc.name in STOP_TOOLS]

    if not stop_tools_present:
        return None

    if len(tool_calls) > 1:
        return f"Stop tool '{stop_tools_present[0].name}' must be the only tool call"

    return None
