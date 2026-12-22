"""Closing the command runners a run owns."""

from __future__ import annotations

from collections.abc import Callable

from operator_core._async_cleanup import retry_cleanup
from operator_core.runners import Runner


def close_runners(runner: Runner, check_runner: Runner) -> list[str]:
    """Close the check runner (if distinct) and the runner; return unconfirmed-cleanup failures.

    Unconfirmed closes get one more best-effort retry, which never clears a failure.
    """
    failures: list[str] = []
    retry_closers: list[Callable[[], object]] = []
    if check_runner is not runner:
        try:
            if check_runner.close() is not True:
                failures.append("check runner cleanup was not confirmed")
                retry_closers.append(lambda: check_runner.close())
        except Exception as exc:
            failures.append(f"check runner cleanup raised {type(exc).__name__}")
            retry_closers.append(lambda: check_runner.close())
    try:
        if runner.close() is not True:
            failures.append("runner reported that resource removal was not confirmed")
            retry_closers.append(lambda: runner.close())
    except Exception as exc:
        failures.append(f"runner cleanup raised {type(exc).__name__}")
        retry_closers.append(lambda: runner.close())

    # Give unconfirmed resources one more chance to release their handles.
    # The first failure remains fatal even if this best-effort retry works.
    retry_cleanup(retry_closers)
    return failures
