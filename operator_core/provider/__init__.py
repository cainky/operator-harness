"""LLM Provider abstraction with OpenAI-compatible interface."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from operator_core._json_values import validate_json_values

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


def _validate_response_text(value: Any) -> str | None:
    """Reject response text that cannot be consumed as UTF-8 text."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("response text must be a string or null")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("response text must be valid UTF-8") from exc
    return value


def _parse_usage(
    raw: Any, *, prompt_key: str, completion_key: str, total_key: str | None = None
) -> Usage | None:
    """Normalize independent provider counters without discarding valid fields."""
    if not isinstance(raw, dict):
        return None

    def count(value: Any) -> int:
        return value if type(value) is int and 0 <= value <= 2**63 - 1 else 0

    prompt = count(raw.get(prompt_key))
    completion = count(raw.get(completion_key))
    reported_total = count(raw.get(total_key)) if total_key is not None else 0
    return Usage(prompt, completion, max(reported_total, prompt + completion))


def _read_provider_field(value: Any, name: str, default: Any = None) -> Any:
    """Read an untrusted provider field, treating an exception as missing."""
    try:
        return getattr(value, name, default)
    except Exception:
        return default


def _normalize_usage(usage: Any) -> Usage | None:
    """Normalize usage supplied by any provider implementation."""
    if usage is None:
        return None
    raw = {
        key: _read_provider_field(usage, key)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    return _parse_usage(raw, prompt_key="prompt_tokens", completion_key="completion_tokens",
                        total_key="total_tokens")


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


def normalize_finish_reason(raw: str | None) -> FinishReason:
    """Normalize various finish reason strings to our enum."""
    raw_lower = raw.lower() if raw else ""

    if raw_lower in ("stop", "end_turn", "complete", "stop_sequence"):
        return FinishReason.STOP
    elif raw_lower in ("tool_calls", "function_call", "tool_use"):
        return FinishReason.TOOL_CALLS
    elif raw_lower in ("length", "max_tokens", "model_context_window_exceeded"):
        return FinishReason.LENGTH
    else:
        return FinishReason.ERROR


def _parse_tool_arguments(
    raw: Any, *, encoded_string: bool = True
) -> tuple[dict[str, Any] | None, str, str | None]:
    """Normalize provider arguments and reject malformed or non-object values."""
    try:
        is_encoded = encoded_string and isinstance(raw, str)
        raw_text = raw if is_encoded else json.dumps(raw)
        parsed = json.loads(raw) if is_encoded else raw
    except (json.JSONDecodeError, RecursionError, TypeError, ValueError) as exc:
        return None, raw if isinstance(raw, str) else "", f"Invalid JSON: {type(exc).__name__}: {exc}"
    if not isinstance(parsed, dict):
        return None, raw_text, f"Arguments must be an object, got {type(parsed).__name__}"
    try:
        validate_json_values(parsed)
    except ValueError as exc:
        return None, raw_text, f"Invalid JSON value: {type(exc).__name__}"
    return parsed, raw_text, None


def _make_tool_call(call_id: Any, name: Any, raw: Any, *, encoded_string: bool = True) -> ToolCall:
    """Normalize tool calls before they enter the engine's protocol checks."""
    args, raw_text, error = _parse_tool_arguments(raw, encoded_string=encoded_string)
    valid_identifiers = isinstance(call_id, str) and isinstance(name, str)
    if valid_identifiers:
        try:
            validate_json_values([call_id, name])
        except ValueError:
            valid_identifiers = False
    if not valid_identifiers:
        args = None
        error = "Tool call ID and name must be valid UTF-8 strings"
    return ToolCall(
        id=call_id if valid_identifiers else "",
        name=name if valid_identifiers else "",
        arguments=args,
        arguments_raw=raw_text,
        arguments_error=error,
    )


def _malformed_tool_call(reason: str) -> ToolCall:
    return ToolCall(id="", name="", arguments=None, arguments_raw="", arguments_error=reason)


def parse_tool_calls(raw_tool_calls: list[dict[str, Any]] | None) -> list[ToolCall]:
    """Parse tool calls from API response, handling various formats.

    If JSON parsing fails for a tool call's arguments, the ToolCall will have
    arguments=None and arguments_error set to the error message. The caller
    should check for this and handle appropriately (e.g., protocol violation).
    """
    if raw_tool_calls is None:
        return []
    if not isinstance(raw_tool_calls, list):
        return [_malformed_tool_call("Tool calls must be an array")]
    if not raw_tool_calls:
        return []

    result = []
    for tc in raw_tool_calls:
        # Handle OpenAI format
        if not isinstance(tc, dict):
            result.append(_malformed_tool_call("Tool call must be an object"))
            continue
        if "function" in tc and isinstance(tc["function"], dict):
            func = tc["function"]
        elif "name" in tc:
            func = tc
        else:
            result.append(_malformed_tool_call("Tool call has no function"))
            continue
        result.append(
            _make_tool_call(
                tc.get("id", ""), func.get("name", ""), func.get("arguments", "{}")
            )
        )

    return result


def parse_legacy_function_call(function_call: dict[str, Any] | None) -> list[ToolCall]:
    """Convert legacy function_call format to tool_calls.

    If JSON parsing fails, arguments will be None with error message set.
    """
    if function_call is None:
        return []
    if not isinstance(function_call, dict):
        return [_malformed_tool_call("Function call must be an object")]
    if not function_call:
        return []

    name = function_call.get("name", "")
    id_name = function_call.get("name", "unknown")
    call_id = "fc_" + id_name if isinstance(id_name, str) else "fc_invalid"
    return [_make_tool_call(call_id, name, function_call.get("arguments", "{}"))]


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
