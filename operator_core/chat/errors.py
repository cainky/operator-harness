"""Typed errors for the chat runtime."""

from __future__ import annotations


class ChatError(Exception):
    """Base exception for chat runtime errors."""

    def __init__(self, message: str, code: str = "CHAT_ERROR"):
        super().__init__(message)
        self.code = code


class BudgetExceededError(ChatError):
    """A budget limit has been exceeded."""

    def __init__(self, message: str, budget_type: str):
        super().__init__(message, code=f"BUDGET_EXCEEDED_{budget_type.upper()}")
        self.budget_type = budget_type


class SessionNotFoundError(ChatError):
    """Requested session does not exist."""

    def __init__(self, session_id: str):
        super().__init__(f"Session not found: {session_id}", code="SESSION_NOT_FOUND")
        self.session_id = session_id


class SessionCapacityError(ChatError):
    """The session store is full and every slot is in use."""

    def __init__(self, max_sessions: int):
        super().__init__(
            f"Session capacity reached (max {max_sessions}; all sessions are busy)",
            code="SESSION_CAPACITY",
        )


class ProviderError(ChatError):
    """Upstream provider returned an error."""

    def __init__(self, message: str, provider: str | None = None):
        super().__init__(message, code="PROVIDER_ERROR")
        self.provider = provider


class ContextOverflowError(ChatError):
    """System message alone exceeds the token budget."""

    def __init__(self, system_tokens: int, max_tokens: int):
        super().__init__(
            f"System message ({system_tokens} est. tokens) exceeds "
            f"token budget ({max_tokens})",
            code="CONTEXT_OVERFLOW",
        )
        self.system_tokens = system_tokens
        self.max_tokens = max_tokens


__all__ = [
    "BudgetExceededError",
    "ChatError",
    "ContextOverflowError",
    "ProviderError",
    "SessionNotFoundError",
    "SessionCapacityError",
]
