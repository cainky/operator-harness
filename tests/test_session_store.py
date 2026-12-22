"""Tests for SessionStore: TTL eviction, LRU eviction, bounds enforcement."""

import asyncio
import time

import pytest

from operator_core.chat.errors import ChatError, SessionCapacityError
from operator_core.chat.session import SessionStore


@pytest.mark.parametrize("value", [True, -1, 1.5, float("nan"), float("inf"), None, "2"])
def test_invalid_session_capacity_is_rejected_without_changing_configuration(value):
    with pytest.raises(ValueError, match="max_sessions"):
        SessionStore(max_sessions=value)
    store = SessionStore(max_sessions=2)
    with pytest.raises(ValueError, match="max_sessions"):
        store.max_sessions = value
    assert store.max_sessions == 2


@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf"), None, "2"])
def test_invalid_session_ttl_is_rejected_without_changing_configuration(value):
    with pytest.raises(ValueError, match="session_ttl_s"):
        SessionStore(session_ttl_s=value)
    store = SessionStore(session_ttl_s=2)
    with pytest.raises(ValueError, match="session_ttl_s"):
        store.session_ttl_s = value
    assert store.session_ttl_s == 2


async def test_invalid_capacity_cannot_disable_session_bound():
    store = SessionStore(max_sessions=1)
    async with store.locked_session("existing"):
        with pytest.raises(ValueError, match="max_sessions"):
            store.max_sessions = float("nan")
        with pytest.raises(SessionCapacityError):
            await store.get_or_create("other")
    assert store.list_sessions() == ["existing"]


async def test_zero_session_capacity_rejects_new_sessions():
    store = SessionStore(max_sessions=0, session_ttl_s=0)
    with pytest.raises(SessionCapacityError):
        await store.get_or_create("new")
    assert store.count == 0


async def test_reducing_capacity_evicts_oldest_idle_session():
    store = SessionStore(max_sessions=3)
    first, _ = await store.get_or_create("first")
    second, _ = await store.get_or_create("second")
    first.last_active_at = time.time() - 100
    second.last_active_at = time.time() - 50
    async with store.locked_session("active"):
        store.max_sessions = 2
        assert set(store.list_sessions()) == {"second", "active"}
        assert store.count == store.max_sessions == 2
        assert store.evictions_total == 1


async def test_reducing_capacity_below_active_session_count_is_rejected():
    store = SessionStore(max_sessions=3)
    await store.get_or_create("idle")
    async with store.locked_session("first"):
        async with store.locked_session("second"):
            with pytest.raises(ValueError, match="active sessions"):
                store.max_sessions = 1
            assert store.max_sessions == store.count == 3
            assert set(store.list_sessions()) == {"idle", "first", "second"}
            assert store.evictions_total == 0
        store.max_sessions = 1
        assert store.list_sessions() == ["first"]


class TestTTLEviction:
    """Sessions past TTL should be evicted on cleanup."""

    async def test_expired_idle_session_is_replaced_when_accessed_directly(self):
        store = SessionStore(session_ttl_s=60)
        old, old_lock = await store.get_or_create("expired")
        old.last_active_at = time.time() - 120
        replacement, replacement_lock = await store.get_or_create("expired")
        assert replacement is not old
        assert replacement_lock is not old_lock
        assert store.evictions_total == 1

    async def test_expired_busy_session_is_not_replaced_until_idle(self):
        store = SessionStore(session_ttl_s=60)
        async with store.locked_session("busy") as original:
            original.last_active_at = time.time() - 120
            same, _ = await store.get_or_create("busy")
            assert same is original
        replacement, _ = await store.get_or_create("busy")
        assert replacement is not original

    async def test_expired_lookup_does_not_evict_another_busy_session(self):
        store = SessionStore(max_sessions=2, session_ttl_s=60)
        old, _ = await store.get_or_create("expired")
        async with store.locked_session("busy") as busy:
            old.last_active_at = time.time() - 120
            replacement, _ = await store.get_or_create("expired")
            assert replacement is not old
            assert store.get("busy") is busy
            assert store.count == 2

    @pytest.mark.parametrize("session_id", ["", "\ud800"])
    async def test_invalid_session_id_cannot_create_or_delete_session(self, session_id):
        store = SessionStore()
        with pytest.raises(ChatError):
            await store.get_or_create(session_id)
        with pytest.raises(ChatError):
            await store.delete(session_id)
        assert store.count == 0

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

    async def test_repeated_cancellation_during_lease_cleanup_does_not_leak(self):
        store = SessionStore(max_sessions=1)
        entered = asyncio.Event()
        blocked = asyncio.Event()

        async def holder():
            async with store.locked_session("cancel-twice"):
                entered.set()
                await blocked.wait()

        task = asyncio.create_task(holder())
        await entered.wait()

        # Hold the bookkeeping lock so lease release waits in the context
        # manager's finally block, then cancel once to enter cleanup and again
        # while that cleanup is waiting.
        async with store._store_lock:
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)

        with pytest.raises(asyncio.CancelledError):
            await task

        assert store._active_leases == {}
        assert store._lease_idle_events == {}
        async with store.locked_session("replacement"):
            assert store._active_leases == {"replacement": 1}

    async def test_repeated_cancellation_during_reset_cleanup_unblocks_session(self):
        store = SessionStore()
        entered = asyncio.Event()
        blocked = asyncio.Event()

        async def holder():
            async with store.locked_session("reset-cancel-twice"):
                entered.set()
                await blocked.wait()

        holder_task = asyncio.create_task(holder())
        await entered.wait()
        deletion = asyncio.create_task(store.delete("reset-cancel-twice"))
        while "reset-cancel-twice" not in store._deleting:
            await asyncio.sleep(0)

        async with store._store_lock:
            deletion.cancel()
            await asyncio.sleep(0)
            deletion.cancel()
            await asyncio.sleep(0)

        with pytest.raises(asyncio.CancelledError):
            await deletion
        assert "reset-cancel-twice" not in store._deleting

        holder_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await holder_task
        async with store.locked_session("reset-cancel-twice"):
            assert store._active_leases == {"reset-cancel-twice": 1}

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

    async def test_second_reset_continues_when_first_reset_is_cancelled(self):
        store = SessionStore()
        async with store.locked_session("shared"):
            first = asyncio.create_task(store.delete("shared"))
            while "shared" not in store._deleting:
                await asyncio.sleep(0)
            second = asyncio.create_task(store.delete("shared"))
            await asyncio.sleep(0)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            await asyncio.sleep(0)
            assert not second.done()
        assert await second is True
        assert store.get("shared") is None

    async def test_waiting_reset_does_not_delete_recreated_session(self):
        store = SessionStore()
        allow_second = asyncio.Event()
        async with store.locked_session("shared"):
            first = asyncio.create_task(store.delete("shared"))
            while "shared" not in store._deleting:
                await asyncio.sleep(0)
            deletion = store._deleting["shared"]
            original_wait = deletion.wait

            async def delayed_wait():
                await original_wait()
                await allow_second.wait()

            deletion.wait = delayed_wait
            second = asyncio.create_task(store.delete("shared"))
            await asyncio.sleep(0)
        assert await first is True
        replacement, _ = await store.get_or_create("shared")
        allow_second.set()
        assert await second is False
        assert store.get("shared") is replacement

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

    async def test_cleanup_respects_zero_timestamp(self):
        store = SessionStore(session_ttl_s=60.0)
        session, _ = await store.get_or_create("zero")
        session.last_active_at = 0.0
        assert await store.cleanup(now=0.0) == 0
        assert store.get("zero") is session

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
