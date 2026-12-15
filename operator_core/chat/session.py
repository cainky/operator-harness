"""In-memory session storage for chat runtime."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field

from operator_core.chat.errors import ChatError, SessionCapacityError
from operator_core.provider import Message

logger = logging.getLogger(__name__)
MAX_SESSION_ID_LENGTH = 256


@dataclass
class SessionState:
    """State for a single chat session."""

    session_id: str
    messages: list[Message] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    turn_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_active_at: float = field(default_factory=time.time)

    def add_user_message(self, content: str, *, system: str | None = None) -> None:
        """Add a user message, optionally setting/updating system message."""
        if system is not None:
            # Replace existing system message or insert at start
            if self.messages and self.messages[0].role == "system":
                self.messages[0] = Message(role="system", content=system)
            else:
                self.messages.insert(0, Message(role="system", content=system))

        self.messages.append(Message(role="user", content=content))
        self.last_active_at = time.time()

    def add_assistant_message(self, content: str) -> None:
        """Record the assistant's response."""
        self.messages.append(Message(role="assistant", content=content))
        self.turn_count += 1
        self.last_active_at = time.time()

    def record_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        """Accumulate token usage from a completion."""
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens


class SessionStore:
    """In-memory session store with per-session async locking.

    Concurrent asks on the same session are serialized via asyncio.Lock.
    Different sessions run fully concurrently.

    Bounds:
        max_sessions: hard cap on stored sessions (default 200).
        session_ttl_s: seconds of inactivity before a session is eligible
            for eviction (default 86400 = 24h).

    Eviction is opportunistic (runs inside get_or_create under _store_lock):
        1. Remove all sessions past TTL.
        2. If still over max_sessions, evict LRU by last_active_at.
        3. Ties broken by session_id for determinism.
    """

    def __init__(
        self,
        max_sessions: int = 200,
        session_ttl_s: float = 86400.0,
    ) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._store_lock = asyncio.Lock()
        self.max_sessions = max_sessions
        self.session_ttl_s = session_ttl_s
        self.evictions_total = 0

    async def get_or_create(
        self, session_id: str | None = None
    ) -> tuple[SessionState, asyncio.Lock]:
        """Get existing session or create a new one.

        Runs opportunistic cleanup before creating new sessions.
        Returns (session, lock). Caller must use ``async with lock:`` to
        serialize access to the session across the full ask lifecycle.
        """
        if session_id is not None and (
            not isinstance(session_id, str) or len(session_id) > MAX_SESSION_ID_LENGTH
        ):
            raise ChatError(
                f"session_id must be a string of at most {MAX_SESSION_ID_LENGTH} characters",
                code="INVALID_ARGS",
            )

        async with self._store_lock:
            # Return existing session without cleanup
            if session_id and session_id in self._sessions:
                return self._sessions[session_id], self._locks[session_id]

            # About to create — run cleanup first (reserve 1 slot)
            self._cleanup_unlocked(making_room=True)

            if len(self._sessions) >= self.max_sessions:
                raise SessionCapacityError(self.max_sessions)

            sid = session_id or uuid.uuid4().hex
            session = SessionState(session_id=sid)
            self._sessions[sid] = session
            self._locks[sid] = asyncio.Lock()
            return session, self._locks[sid]

    async def delete(self, session_id: str) -> bool:
        """Delete a session and its lock. Returns True if it existed."""
        if (
            not isinstance(session_id, str)
            or not session_id
            or len(session_id) > MAX_SESSION_ID_LENGTH
        ):
            raise ChatError(
                f"session_id must be a non-empty string of at most {MAX_SESSION_ID_LENGTH} characters",
                code="INVALID_ARGS",
            )

        async with self._store_lock:
            lock = self._locks.get(session_id)
            if lock is None:
                return False

        # Keep the existing lock registered while an in-flight ask completes.
        # Otherwise a new ask with the same ID could create a second session and
        # bypass per-session serialization while the old request is still active.
        async with lock:
            async with self._store_lock:
                if self._locks.get(session_id) is not lock:
                    return False
                self._sessions.pop(session_id, None)
                self._locks.pop(session_id, None)
                return True

    async def cleanup(self, now: float | None = None) -> int:
        """Run eviction under store lock. Returns number of sessions evicted."""
        async with self._store_lock:
            return self._cleanup_unlocked(now=now)

    def _cleanup_unlocked(
        self,
        now: float | None = None,
        making_room: bool = False,
    ) -> int:
        """Evict expired and over-capacity sessions. Caller holds _store_lock.

        Args:
            now: Current timestamp (defaults to time.time()).
            making_room: If True, reserve 1 slot for an incoming session
                (used by get_or_create before adding a new session).
        """
        now = now or time.time()
        evicted = 0

        # Phase 1: TTL eviction
        # A session with a request in flight (its lock held) is never evicted: the
        # request would keep using a dropped object while a new request with the same
        # id got a fresh session and a different lock.
        expired = [
            sid
            for sid, s in self._sessions.items()
            if (now - s.last_active_at) > self.session_ttl_s and not self._busy(sid)
        ]
        for sid in expired:
            del self._sessions[sid]
            self._locks.pop(sid, None)
            evicted += 1

        # Phase 2: LRU eviction if still over capacity
        # When making_room, target max_sessions-1 so the new session fits
        target = self.max_sessions - (1 if making_room else 0)
        overage = len(self._sessions) - target
        if overage > 0:
            # Sort by (last_active_at, session_id) for deterministic LRU
            by_lru = sorted(
                ((sid, st) for sid, st in self._sessions.items() if not self._busy(sid)),
                key=lambda item: (item[1].last_active_at, item[0]),
            )
            for sid, _ in by_lru[:overage]:
                del self._sessions[sid]
                self._locks.pop(sid, None)
                evicted += 1

        if evicted:
            self.evictions_total += evicted
            logger.info("Session cleanup: evicted %d sessions", evicted)

        return evicted

    def _busy(self, session_id: str) -> bool:
        lock = self._locks.get(session_id)
        return lock is not None and lock.locked()

    def get(self, session_id: str) -> SessionState | None:
        """Get a session by ID, or None. No locking (read-only peek)."""
        return self._sessions.get(session_id)

    def list_sessions(self) -> list[str]:
        """Return all active session IDs."""
        return list(self._sessions.keys())

    @property
    def count(self) -> int:
        return len(self._sessions)


__all__ = [
    "SessionState",
    "SessionStore",
]
