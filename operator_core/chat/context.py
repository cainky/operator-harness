"""Context management: token estimation and message pruning."""

from __future__ import annotations

from operator_core.provider import Message

from .errors import ContextOverflowError

# Conservative bytes-to-tokens multiplier (1 token ~ 4 bytes for English).
# Overestimates slightly to stay safely under limits.
BYTES_PER_TOKEN = 3.5


def estimate_tokens(text: str | None) -> int:
    """Estimate token count from text using byte-length heuristic.

    This is intentionally conservative (overestimates) to avoid exceeding
    context limits. Use provider-reported usage for accurate accounting.
    """
    if not text:
        return 0
    return max(1, int(len(text.encode("utf-8")) / BYTES_PER_TOKEN))


def estimate_message_tokens(msg: Message) -> int:
    """Estimate tokens for a single message (content + overhead)."""
    # ~4 tokens overhead per message for role/formatting
    overhead = 4
    return overhead + estimate_tokens(msg.content)


def estimate_messages_tokens(messages: list[Message]) -> int:
    """Estimate total tokens for a message list."""
    return sum(estimate_message_tokens(m) for m in messages)


def prune_messages(
    messages: list[Message],
    max_messages: int = 12,
    max_tokens: int | None = None,
    max_system_bytes: int = 50_000,
) -> list[Message]:
    """Prune a message list to fit within limits.

    Strategy (deterministic, no reordering):
    1. Keep at most ONE system message (the latest). Truncate if over
       max_system_bytes.
    2. Keep the most recent ``max_messages`` non-system messages.
    3. If max_tokens is set, drop oldest conversation messages until
       under budget. If system alone exceeds max_tokens, raise
       ContextOverflowError rather than silently returning empty.

    Returns a new list; does not mutate the input.
    """
    if not messages:
        return []

    # --- Separate system from conversation, keep only latest system ---
    system_msg: Message | None = None
    conversation: list[Message] = []

    for msg in messages:
        if msg.role == "system":
            system_msg = msg  # last one wins
        else:
            conversation.append(msg)

    # Cap system message size
    if system_msg is not None:
        content = system_msg.content or ""
        content_bytes = content.encode("utf-8")
        if len(content_bytes) > max_system_bytes:
            truncated = content_bytes[:max_system_bytes].decode("utf-8", errors="ignore")
            system_msg = Message(role="system", content=truncated)

    system_msgs = [system_msg] if system_msg is not None else []

    # Step 1: keep only last max_messages conversation messages
    if max_messages < 1:
        raise ValueError("max_messages must be >= 1")
    if len(conversation) > max_messages:
        conversation = conversation[-max_messages:]

    # Step 2: if token budget set, drop oldest messages until under budget
    if max_tokens is not None:
        # Check if system alone already exceeds budget
        system_tokens = estimate_messages_tokens(system_msgs)
        if system_msgs and system_tokens > max_tokens:
            raise ContextOverflowError(system_tokens, max_tokens)

        while len(conversation) > 1 and (
            estimate_messages_tokens(system_msgs + conversation) > max_tokens
        ):
            conversation.pop(0)
        # The newest message is the user's prompt: never silently drop it.
        if conversation and estimate_messages_tokens(system_msgs + conversation) > max_tokens:
            raise ContextOverflowError(
                estimate_messages_tokens(system_msgs + conversation), max_tokens
            )

    return system_msgs + conversation


__all__ = [
    "BYTES_PER_TOKEN",
    "estimate_message_tokens",
    "estimate_messages_tokens",
    "estimate_tokens",
    "prune_messages",
]
