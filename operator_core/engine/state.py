"""Engine state machine states, exit codes and runtime statistics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from operator_core.events import StopReason


class EngineState(str, Enum):
    """States in the engine state machine."""

    INIT = "init"
    READY = "ready"
    THINKING = "thinking"
    DISPATCH = "dispatch"
    EXECUTING = "executing"
    CHECK_BUDGETS = "check_budgets"
    DONE = "done"
    NEEDS_INPUT = "needs_input"
    ERROR = "error"


class ExitCode(int, Enum):
    """Exit codes for engine completion."""

    SUCCESS = 0
    ERROR = 1
    NEEDS_INPUT = 2
    LOOP_DETECTED = 3
    BUDGET_EXCEEDED = 4
    USER_ABORT = 5
    PROTOCOL_VIOLATION = 6
    MODEL_ABORT = 7
    CHECK_FAILED = 8


@dataclass
class EngineStats:
    """Runtime statistics for the engine."""

    steps: int = 0
    tool_calls: int = 0
    consecutive_failures: int = 0
    total_failures: int = 0
    protocol_violations: int = 0
    start_time: float = 0.0
    total_tokens: int = 0
    compactions: int = 0


def _exit_code_to_stop_reason(exit_code: ExitCode) -> StopReason:
    """Convert exit code to stop reason for logging."""
    mapping = {
        ExitCode.SUCCESS: StopReason.SUCCESS,
        ExitCode.ERROR: StopReason.ERROR,
        ExitCode.NEEDS_INPUT: StopReason.NEEDS_INPUT,
        ExitCode.LOOP_DETECTED: StopReason.LOOP,
        ExitCode.BUDGET_EXCEEDED: StopReason.BUDGET,
        ExitCode.USER_ABORT: StopReason.USER_ABORT,
        ExitCode.PROTOCOL_VIOLATION: StopReason.PROTOCOL_VIOLATION,
        ExitCode.MODEL_ABORT: StopReason.ABORT,
        ExitCode.CHECK_FAILED: StopReason.CHECK_FAILED,
    }
    return mapping.get(exit_code, StopReason.ERROR)
