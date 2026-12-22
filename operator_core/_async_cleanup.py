"""Await owned cleanup work without abandoning it on caller cancellation."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

SKIPPED_ON_CANCEL = object()


def retry_cleanup(closers: Iterable[Callable[[], object]]) -> None:
    """Make one best-effort retry after all resources received an initial close."""
    for close in closers:
        try:
            close()
        except Exception:
            pass


def call_unless_cancelled(
    cancelled: threading.Event, operation: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    """Skip work cancelled while waiting for an executor thread."""
    if cancelled.is_set():
        return SKIPPED_ON_CANCEL
    return operation(*args, **kwargs)


async def await_cleanup(awaitable: Awaitable[Any]) -> tuple[Any, BaseException | None, bool]:
    """Return the result, cleanup error, and whether the caller was cancelled."""
    task = asyncio.ensure_future(awaitable)
    cancelled = False
    caller = asyncio.current_task()
    initial_cancels = caller.cancelling() if caller is not None else 0
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if (task.done() and task.cancelled() and
                    (caller is None or caller.cancelling() <= initial_cancels)):
                break
            cancelled = True
        except Exception:
            break
    try:
        return task.result(), None, cancelled
    except BaseException as exc:
        return None, exc, cancelled


async def run_owned_sync(operation: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Wait for a synchronous operation to finish, including after cancellation."""
    cancelled = threading.Event()
    worker = asyncio.create_task(
        asyncio.to_thread(call_unless_cancelled, cancelled, operation, *args, **kwargs)
    )
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancelled.set()
        await await_cleanup(worker)
        raise asyncio.CancelledError
