"""Cleanup distinguishes caller cancellation from a cancelled cleanup task."""

import asyncio

import pytest

from operator_core._async_cleanup import await_cleanup


@pytest.mark.parametrize("prior_cancel", [False, True])
@pytest.mark.asyncio
async def test_cleanup_self_cancellation_is_not_caller_cancellation(prior_cancel):
    if prior_cancel:
        asyncio.current_task().cancel()
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass

    async def cancel_itself():
        raise asyncio.CancelledError

    _, error, cancelled = await await_cleanup(cancel_itself())
    assert isinstance(error, asyncio.CancelledError)
    assert cancelled is False


@pytest.mark.asyncio
async def test_cleanup_records_caller_cancellation_and_waits_for_completion():
    entered, release = asyncio.Event(), asyncio.Event()

    async def cleanup():
        entered.set()
        await release.wait()
        return "closed"

    task = asyncio.create_task(await_cleanup(cleanup()))
    await entered.wait()
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    assert await task == ("closed", None, True)


@pytest.mark.asyncio
async def test_caller_cancellation_is_retained_if_cleanup_also_cancels():
    entered, release = asyncio.Event(), asyncio.Event()

    async def cleanup():
        entered.set()
        await release.wait()
        raise asyncio.CancelledError

    task = asyncio.create_task(await_cleanup(cleanup()))
    await entered.wait()
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    _, error, cancelled = await task
    assert isinstance(error, asyncio.CancelledError)
    assert cancelled is True
