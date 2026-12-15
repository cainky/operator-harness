"""Tests for SessionStore: TTL eviction, LRU eviction, bounds enforcement."""

import asyncio
import time

import pytest

from operator_core.chat.errors import SessionCapacityError
from operator_core.chat.session import SessionStore


class TestTTLEviction:
    """Sessions past TTL should be evicted on cleanup."""

    async def test_expired_session_evicted(self):
        """Session older than TTL gets removed."""
        store = SessionStore(max_sessions=100, session_ttl_s=60.0)
        session, _ = await store.get_or_create("old-session")

        # Backdate last_active_at to 2 minutes ago
        session.last_active_at = time.time() - 120.0

        evicted = await store.cleanup()
        assert evicted == 1
        assert store.get("old-session") is None
        assert store.count == 0

    async def test_active_session_survives_ttl(self):
        """Recently active session should not be evicted."""
        store = SessionStore(max_sessions=100, session_ttl_s=60.0)
        await store.get_or_create("fresh-session")

        evicted = await store.cleanup()
        assert evicted == 0
        assert store.get("fresh-session") is not None

    async def test_mixed_ttl_eviction(self):
        """Only expired sessions are removed, fresh ones survive.

        Use fixed timestamps and cleanup(now=...) to avoid
        opportunistic eviction during setup.
        """
        store = SessionStore(max_sessions=100, session_ttl_s=60.0)

        # Create all sessions first (TTL is 60s, all "fresh" at creation)
        s1, _ = await store.get_or_create("expired-1")
        s2, _ = await store.get_or_create("fresh-1")
        s3, _ = await store.get_or_create("expired-2")

        # Now backdate the expired ones
        now = time.time()
        s1.last_active_at = now - 120.0
        s2.last_active_at = now
        s3.last_active_at = now - 300.0

        # Explicit cleanup sees all 3 and evicts the 2 expired ones
        evicted = await store.cleanup(now=now)
        assert evicted == 2
        assert store.get("expired-1") is None
        assert store.get("expired-2") is None
        assert store.get("fresh-1") is not None


class TestLRUEviction:
    """When over max_sessions after TTL pass, LRU eviction kicks in."""

    async def test_oldest_evicted_when_over_max(self):
        """Creating 3rd session with max=2 evicts the oldest."""
        store = SessionStore(max_sessions=2, session_ttl_s=86400.0)
        now = time.time()

        s1, _ = await store.get_or_create("oldest")
        s1.last_active_at = now - 100.0

        s2, _ = await store.get_or_create("middle")
        s2.last_active_at = now - 50.0

        # Creating 3rd triggers cleanup with making_room=True
        # Store has 2 sessions, max=2, making_room reserves 1 slot → evict 1
        await store.get_or_create("newest")

        assert store.get("oldest") is None
        assert store.get("middle") is not None
        assert store.get("newest") is not None
        assert store.count == 2

    async def test_recently_used_survives_lru(self):
        """Most recently active session survives even at capacity."""
        store = SessionStore(max_sessions=2, session_ttl_s=86400.0)
        now = time.time()

        s1, _ = await store.get_or_create("session-a")
        s1.last_active_at = now - 10.0

        s2, _ = await store.get_or_create("session-b")
        s2.last_active_at = now

        # session-a is older → evicted
        await store.get_or_create("session-c")

        assert store.get("session-a") is None
        assert store.get("session-b") is not None
        assert store.get("session-c") is not None

    async def test_deterministic_tie_breaking(self):
        """Equal timestamps break ties by session_id (alphabetical)."""
        now = time.time()

        # Use max_sessions=2 so we can create 3 sessions with same timestamp
        # and observe which one gets evicted (the alphabetically-first LRU)
        store = SessionStore(max_sessions=2, session_ttl_s=86400.0)

        s1, _ = await store.get_or_create("charlie")
        s1.last_active_at = now - 100.0

        s2, _ = await store.get_or_create("alpha")
        s2.last_active_at = now - 100.0

        # Creating "bravo" triggers LRU: 2 sessions at capacity, making_room
        # evicts 1. Both have same timestamp → break by session_id.
        # "alpha" < "charlie" → "alpha" evicted first.
        await store.get_or_create("bravo")

        assert store.get("alpha") is None
        assert store.get("charlie") is not None
        assert store.get("bravo") is not None

    async def test_busy_sessions_cannot_push_store_over_capacity(self):
        store = SessionStore(max_sessions=1)
        _, lock = await store.get_or_create("busy")
        await lock.acquire()
        try:
            with pytest.raises(SessionCapacityError):
                await store.get_or_create("overflow")
            assert store.count == 1
            assert store.get("busy") is not None
            assert store.get("overflow") is None
        finally:
            lock.release()

    async def test_generated_session_id_has_128_bits(self):
        store = SessionStore()
        session, _ = await store.get_or_create()
        assert len(session.session_id) == 32

    async def test_delete_waits_for_in_flight_session_request(self):
        store = SessionStore(max_sessions=2)
        entered = asyncio.Event()
        finish = asyncio.Event()

        async def request():
            async with store.locked_session("in-flight") as session:
                entered.set()
                await finish.wait()
            return session

        request_task = asyncio.create_task(request())
        await entered.wait()
        deletion = asyncio.create_task(store.delete("in-flight"))
        await asyncio.sleep(0)
        assert not deletion.done()
        finish.set()
        await request_task
        assert await deletion is True
        assert store.get("in-flight") is None

    async def test_delete_does_not_split_lock_from_queued_request(self):
        store = SessionStore(max_sessions=2)
        holder_entered = asyncio.Event()
        release_holder = asyncio.Event()
        queued_entered = asyncio.Event()
        release_queued = asyncio.Event()

        async def holder():
            async with store.locked_session("queued"):
                holder_entered.set()
                await release_holder.wait()

        async def queued_request():
            async with store.locked_session("queued") as session:
                queued_entered.set()
                await release_queued.wait()
            return session

        holder_task = asyncio.create_task(holder())
        await holder_entered.wait()
        queued_task = asyncio.create_task(queued_request())
        await asyncio.sleep(0)
        assert store._active_leases["queued"] == 2

        deletion = asyncio.create_task(store.delete("queued"))
        await asyncio.sleep(0)
        assert not deletion.done()
        release_holder.set()
        await queued_entered.wait()
        assert not deletion.done()

        release_queued.set()
        queued_session = await queued_task
        await holder_task
        assert await deletion is True
        assert store.get("queued") is None

        replacement_session, replacement_lock = await store.get_or_create("queued")
        assert replacement_session is not queued_session
        assert not replacement_lock.locked()

    async def test_cancelled_queued_lease_releases_capacity_for_reset(self):
        store = SessionStore(max_sessions=2)
        holder_entered = asyncio.Event()
        release_holder = asyncio.Event()

        async def holder():
            async with store.locked_session("cancelled-lease"):
                holder_entered.set()
                await release_holder.wait()

        async def queued_request():
            async with store.locked_session("cancelled-lease"):
                pytest.fail("cancelled waiter must not enter the session")

        holder_task = asyncio.create_task(holder())
        await holder_entered.wait()
        queued_task = asyncio.create_task(queued_request())
        await asyncio.sleep(0)
        assert store._active_leases["cancelled-lease"] == 2

        queued_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued_task
        assert store._active_leases["cancelled-lease"] == 1

        deletion = asyncio.create_task(store.delete("cancelled-lease"))
        await asyncio.sleep(0)
        assert not deletion.done()
        release_holder.set()
        await holder_task
        assert await deletion is True
        assert store.get("cancelled-lease") is None


class TestEvictionCounter:
    """Eviction counter tracks cumulative evictions."""

    async def test_evictions_total_accumulates(self):
        """evictions_total should increase across multiple cleanups."""
        store = SessionStore(max_sessions=100, session_ttl_s=60.0)
        now = time.time()

        assert store.evictions_total == 0

        s1, _ = await store.get_or_create("s1")
        s1.last_active_at = now - 120.0
        await store.cleanup()
        assert store.evictions_total == 1

        # Create two more and backdate both before cleanup
        s2, _ = await store.get_or_create("s2")
        s3, _ = await store.get_or_create("s3")
        s2.last_active_at = now - 120.0
        s3.last_active_at = now - 120.0
        await store.cleanup()
        assert store.evictions_total == 3  # 1 + 2


class TestCleanupTriggering:
    """Cleanup runs opportunistically on get_or_create for new sessions."""

    async def test_cleanup_on_new_session_creation(self):
        """Expired sessions removed when a new session is created."""
        store = SessionStore(max_sessions=100, session_ttl_s=60.0)

        s1, _ = await store.get_or_create("expired")
        s1.last_active_at = time.time() - 120.0

        # Creating a NEW session triggers cleanup
        await store.get_or_create("new-one")

        assert store.get("expired") is None
        assert store.get("new-one") is not None
        assert store.count == 1
        assert store.evictions_total == 1

    async def test_no_cleanup_on_existing_session_access(self):
        """Accessing existing session does NOT trigger cleanup."""
        store = SessionStore(max_sessions=100, session_ttl_s=60.0)

        await store.get_or_create("existing")
        s2, _ = await store.get_or_create("expired")
        s2.last_active_at = time.time() - 120.0

        # Re-accessing existing session — no cleanup
        await store.get_or_create("existing")
        assert store.get("expired") is not None  # still there
        assert store.count == 2


class TestExplicitCleanup:
    """Test the explicit cleanup() API."""

    async def test_cleanup_returns_eviction_count(self):
        """cleanup() returns number of evicted sessions."""
        store = SessionStore(max_sessions=100, session_ttl_s=60.0)
        now = time.time()

        # Create all 5 sessions first, then backdate all at once
        sessions = []
        for i in range(5):
            s, _ = await store.get_or_create(f"s{i}")
            sessions.append(s)

        for s in sessions:
            s.last_active_at = now - 120.0

        evicted = await store.cleanup()
        assert evicted == 5
        assert store.count == 0

    async def test_cleanup_with_custom_now(self):
        """cleanup(now=...) allows testing with a fixed timestamp."""
        store = SessionStore(max_sessions=100, session_ttl_s=60.0)

        s1, _ = await store.get_or_create("s1")
        s1.last_active_at = 1000.0

        # At t=1050, TTL=60: 1050-1000=50 < 60 → not expired
        evicted = await store.cleanup(now=1050.0)
        assert evicted == 0

        # At t=1061: 1061-1000=61 > 60 → expired
        evicted = await store.cleanup(now=1061.0)
        assert evicted == 1

    async def test_no_eviction_when_all_fresh(self):
        """Nothing evicted when all sessions are fresh and under cap."""
        store = SessionStore(max_sessions=100, session_ttl_s=86400.0)
        for i in range(10):
            await store.get_or_create(f"s{i}")

        evicted = await store.cleanup()
        assert evicted == 0
        assert store.count == 10
