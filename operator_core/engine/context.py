"""Context management: token estimation and the context-overflow error."""

from __future__ import annotations

import json

from operator_core.provider import Message, ToolSchema


class ContextOverflowError(Exception):
    """The context cannot be made to fit within the token budget."""

    def __init__(self, system_tokens: int, max_tokens: int):
        super().__init__(
            f"System message ({system_tokens} est. tokens) exceeds "
            f"token budget ({max_tokens})"
        )
        self.system_tokens = system_tokens
        self.max_tokens = max_tokens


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
    """Estimate message content, tool calls, and formatting overhead."""
    tokens = 4 + estimate_tokens(msg.content)
    tokens += estimate_tokens(msg.tool_call_id) + estimate_tokens(msg.name)
    for call in msg.tool_calls or []:
        # Providers may serialize either the original arguments or the parsed object.
        parsed = json.dumps(call.arguments, ensure_ascii=True) if call.arguments is not None else ""
        tokens += 4 + estimate_tokens(call.id) + estimate_tokens(call.name)
        tokens += max(estimate_tokens(call.arguments_raw), estimate_tokens(parsed))
    return tokens


def estimate_messages_tokens(messages: list[Message]) -> int:
    """Estimate total tokens for a message list."""
    return sum(estimate_message_tokens(m) for m in messages)


def estimate_tool_schemas_tokens(tools: list[ToolSchema]) -> int:
    """Estimate the schemas included alongside messages in a provider request."""
    return sum(
        estimate_tokens(json.dumps({"name": tool.name, "description": tool.description,
                                    "parameters": tool.parameters}, ensure_ascii=True)) + 8
        for tool in tools
    )


__all__ = [
    "BYTES_PER_TOKEN",
    "ContextOverflowError",
    "estimate_message_tokens",
    "estimate_messages_tokens",
    "estimate_tokens",
    "estimate_tool_schemas_tokens",
]
