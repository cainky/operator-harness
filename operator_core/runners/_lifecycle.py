"""Track command workers so runner shutdown can await process-tree cleanup."""

from __future__ import annotations

import threading
import time

from operator_core.runners.base import normalize_command_result
from operator_core.tools.command import KILL_FAILED

_CLOSE_WAIT_S = 10.0


class _RunnerLifecycle:
    def __init__(self) -> None:
        self._cancel_event = threading.Event()
        self._activity = threading.Condition()
        self._active_commands = 0
        self._closing = False
        self._cleanup_failed = False

    def _begin_command(self) -> bool:
        with self._activity:
            if self._closing:
                return False
            self._active_commands += 1
            return True

    def _end_command(self, result: object) -> None:
        cleanup_confirmed = normalize_command_result(result).error_code not in (
            KILL_FAILED, "INVALID_RUNNER_RESULT"
        )
        with self._activity:
            if not cleanup_confirmed:
                self._cleanup_failed = True
                self._closing = True
                self._cancel_event.set()
            self._active_commands -= 1
            self._activity.notify_all()

    def _close_commands(self) -> bool:
        with self._activity:
            self._closing = True
            self._cancel_event.set()
            deadline = time.monotonic() + _CLOSE_WAIT_S
            while self._active_commands:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._activity.wait(remaining)
            return not self._cleanup_failed
