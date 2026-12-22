"""Run budget configuration and limit checks."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from operator_core.engine.state import EngineStats, ExitCode


def _finite_nonnegative(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


@dataclass
class BudgetConfig:
    """Budget configuration for the engine."""

    max_steps: int = 50
    max_tool_calls: int = 100
    max_wall_time_s: float = 600
    max_consecutive_failures: int = 5
    max_total_failures: int = 20
    max_tool_calls_per_step: int = 8
    max_protocol_violations: int = 3
    max_context_tokens: int = 16_000
    compaction_cadence: int = 5
    max_output_tokens: int = 4096

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        for name in ("max_steps", "max_tool_calls", "max_consecutive_failures",
                     "max_total_failures", "max_tool_calls_per_step",
                     "max_protocol_violations", "compaction_cadence"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("max_context_tokens", "max_output_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not _finite_nonnegative(self.max_wall_time_s):
            raise ValueError("max_wall_time_s must be a finite non-negative number")


def check_budget_limits(stats: EngineStats, budget: BudgetConfig) -> tuple[ExitCode, str] | None:
    """Check if any budget is exceeded.

    Returns:
        (ExitCode, budget_reason) if budget exceeded, None to continue.
    """
    # Wall time check
    elapsed = time.monotonic() - stats.start_time
    if elapsed >= budget.max_wall_time_s:
        return (ExitCode.BUDGET_EXCEEDED, "max_wall_time_s")

    # Steps check
    if stats.steps >= budget.max_steps:
        return (ExitCode.BUDGET_EXCEEDED, "max_steps")

    # Tool calls check
    if stats.tool_calls >= budget.max_tool_calls:
        return (ExitCode.BUDGET_EXCEEDED, "max_tool_calls")

    # Consecutive failures check
    if stats.consecutive_failures >= budget.max_consecutive_failures:
        return (ExitCode.BUDGET_EXCEEDED, "max_consecutive_failures")

    # Total failures check
    if stats.total_failures >= budget.max_total_failures:
        return (ExitCode.BUDGET_EXCEEDED, "max_total_failures")

    # Protocol violations check
    if stats.protocol_violations >= budget.max_protocol_violations:
        return (ExitCode.PROTOCOL_VIOLATION, "max_protocol_violations")

    return None
