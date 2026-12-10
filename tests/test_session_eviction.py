"""A session with a request in flight is never evicted."""

from __future__ import annotations

import asyncio

from operator_core.chat.session import SessionStore


def test_busy_session_survives_lru_eviction():
    async def go():
        store = SessionStore(max_sessions=2)
        busy, busy_lock = await store.get_or_create("busy")
        busy.last_active_at = 0  # oldest: first LRU victim
        async with busy_lock:  # request in flight
            await store.get_or_create("b")
            await store.get_or_create("c")  # forces eviction
            again, again_lock = await store.get_or_create("busy")
            assert again is busy and again_lock is busy_lock
        return store

    store = asyncio.run(go())
    assert "busy" in store.list_sessions()


def test_busy_session_survives_ttl():
    async def go():
        store = SessionStore(max_sessions=10, session_ttl_s=1)
        s, lock = await store.get_or_create("busy")
        s.last_active_at = 0
        async with lock:
            await store.cleanup(now=1000)
            assert store.get("busy") is s
        await store.cleanup(now=1000)
        assert store.get("busy") is None  # idle again: normal TTL applies

    asyncio.run(go())
