"""LLM Provider abstraction with OpenAI-compatible interface."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class FinishReason(str, Enum):
    """Normalized finish reasons for LLM completions."""

    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    ERROR = "error"


@dataclass
class ToolCall:
    """A tool call from the LLM.

    If arguments parsing failed, arguments will be None and arguments_error
    will contain the error message. The engine should treat this as a
    protocol violation and ask the model to fix its JSON.
    """

    id: str
    name: str
    arguments: dict[str, Any] | None  # Parsed JSON, None if parse failed
    arguments_raw: str  # Original string (always preserved)
    arguments_error: str | None = None  # Error message if parsing failed


@dataclass
class Message:
    """A message in the conversation."""

    role: str  # "system", "user", "assistant", "tool"
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None  # For tool results
    name: str | None = None  # For tool results


@dataclass
class Usage:
    """Token usage statistics."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class CompletionResult:
    """Result from an LLM completion request."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: FinishReason = FinishReason.STOP
    finish_reason_raw: str = "stop"
    usage: Usage | None = None
    latency_ms: int = 0


@dataclass
class ToolSchema:
    """Schema for a tool that the LLM can call."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema


class LLMProvider(Protocol):
    """Protocol for LLM providers."""

    async def chat_completion(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        model: str = "",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> CompletionResult:
        """Send a chat completion request."""
        ...

    async def close(self) -> None:
        """Close the provider and release resources."""
        ...


# ---------------------------------------------------------------------------
# Provider key normalization
# ---------------------------------------------------------------------------

# Canonical provider names. Aliases map to these.
CANONICAL_PROVIDERS = frozenset({
    "ollama",
    "openai",
    "anthropic",
    "together",
    "runpod",
    "lambda",
    "vllm",
    "lmstudio",
})

# Aliases → canonical name
_PROVIDER_ALIASES: dict[str, str] = {
    "openai_compat": "openai",
    "openai-compat": "openai",
    "openai-compatible": "openai",
    "openai_compatible": "openai",
    "claude": "anthropic",
    "together_ai": "together",
    "together-ai": "together",
    "togetherai": "together",
    "lambda_labs": "lambda",
    "lambdalabs": "lambda",
    "lm-studio": "lmstudio",
    "lm_studio": "lmstudio",
}

_warned_keys: set[str] = set()


def normalize_provider_key(spec: str, default: str = "ollama") -> str:
    """Extract and canonicalize the provider key from a model spec.

    Args:
        spec: Model spec like "ollama/qwen2.5-coder:14b" or "gpt-4o".
        default: Fallback when spec has no provider prefix.

    Returns:
        Canonical provider key (e.g. "ollama", "openai", "anthropic").
    """
    spec = spec.strip()
    if "/" in spec:
        raw = spec.split("/", 1)[0]
    elif spec.lower().startswith("claude"):
        return "anthropic"  # the factory routes bare claude* names to Anthropic
    else:
        return default

    key = raw.strip().lower()

    # Check alias table first
    if key in _PROVIDER_ALIASES:
        return _PROVIDER_ALIASES[key]

    # Known canonical
    if key in CANONICAL_PROVIDERS:
        return key

    # Unknown — log once at WARN, still track under this key
    if key not in _warned_keys:
        _warned_keys.add(key)
        logger.warning(
            "Unknown provider key %r from spec %r — "
            "budget tracking will use this key as-is",
            key,
            spec,
        )
    return key


def normalize_finish_reason(raw: str) -> FinishReason:
    """Normalize various finish reason strings to our enum."""
    raw_lower = raw.lower() if raw else ""

    if raw_lower in ("stop", "end_turn", "complete"):
        return FinishReason.STOP
    elif raw_lower in ("tool_calls", "function_call", "tool_use"):
        return FinishReason.TOOL_CALLS
    elif raw_lower in ("length", "max_tokens"):
        return FinishReason.LENGTH
    elif raw_lower in ("error", "content_filter"):
        return FinishReason.ERROR
    else:
        # Default to stop for unknown reasons
        return FinishReason.STOP


def parse_tool_calls(raw_tool_calls: list[dict[str, Any]] | None) -> list[ToolCall]:
    """Parse tool calls from API response, handling various formats.

    If JSON parsing fails for a tool call's arguments, the ToolCall will have
    arguments=None and arguments_error set to the error message. The caller
    should check for this and handle appropriately (e.g., protocol violation).
    """
    if not raw_tool_calls:
        return []

    result = []
    for tc in raw_tool_calls:
        # Handle OpenAI format
        if not isinstance(tc, dict):
            continue
        if "function" in tc and isinstance(tc["function"], dict):
            func = tc["function"]
            args_raw = func.get("arguments", "{}")
            args: dict[str, Any] | None = None
            args_error: str | None = None

            try:
                parsed = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                if isinstance(parsed, dict):
                    args = parsed
                else:
                    args_error = f"Arguments must be an object, got {type(parsed).__name__}"
            except (json.JSONDecodeError, RecursionError) as e:
                args_error = f"Invalid JSON: {type(e).__name__}: {e}"

            result.append(
                ToolCall(
                    id=tc.get("id", ""),
                    name=func.get("name", ""),
                    arguments=args,
                    arguments_raw=args_raw if isinstance(args_raw, str) else json.dumps(args_raw),
                    arguments_error=args_error,
                )
            )
        # Handle direct format (some providers)
        elif "name" in tc:
            args_raw = tc.get("arguments", "{}")
            args = None
            args_error = None

            try:
                parsed = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                if isinstance(parsed, dict):
                    args = parsed
                else:
                    args_error = f"Arguments must be an object, got {type(parsed).__name__}"
            except (json.JSONDecodeError, RecursionError) as e:
                args_error = f"Invalid JSON: {type(e).__name__}: {e}"

            result.append(
                ToolCall(
                    id=tc.get("id", ""),
                    name=tc.get("name", ""),
                    arguments=args,
                    arguments_raw=args_raw if isinstance(args_raw, str) else json.dumps(args_raw),
                    arguments_error=args_error,
                )
            )

    return result


def parse_legacy_function_call(function_call: dict[str, Any] | None) -> list[ToolCall]:
    """Convert legacy function_call format to tool_calls.

    If JSON parsing fails, arguments will be None with error message set.
    """
    if not function_call:
        return []

    args_raw = function_call.get("arguments", "{}")
    args: dict[str, Any] | None = None
    args_error: str | None = None

    try:
        parsed = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
        if isinstance(parsed, dict):
            args = parsed
        else:
            args_error = f"Arguments must be an object, got {type(parsed).__name__}"
    except json.JSONDecodeError as e:
        args_error = f"Invalid JSON: {e}"

    return [
        ToolCall(
            id="fc_" + function_call.get("name", "unknown"),
            name=function_call.get("name", ""),
            arguments=args,
            arguments_raw=args_raw if isinstance(args_raw, str) else json.dumps(args_raw),
            arguments_error=args_error,
        )
    ]


__all__ = [
    "CANONICAL_PROVIDERS",
    "CompletionResult",
    "FinishReason",
    "LLMProvider",
    "Message",
    "ToolCall",
    "ToolSchema",
    "Usage",
    "normalize_finish_reason",
    "normalize_provider_key",
    "parse_legacy_function_call",
    "parse_tool_calls",
]
