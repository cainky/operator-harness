"""Text Tool Fallback (TTF) - extract tool calls from model text content.

Some models return tool calls as plain text instead of structured tool_calls.
This module provides controlled fallback parsing with strict safety constraints.

SAFETY CONSTRAINTS (non-negotiable):
1. Strict JSON only - no json-repair
2. Single tool call only - multiple candidates rejected
3. Tool name must exist in registry
4. Arguments must validate against schema
5. Policy still applies after extraction

Use this as a compatibility layer, not the target state.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from operator_core._json_values import validate_json_values

_FENCE = "```"


def validate_text_tool_fallback(value: object) -> str:
    """Reject unsupported modes instead of silently changing fallback behavior."""
    if not isinstance(value, str) or value not in ("off", "on", "auto"):
        raise ValueError("text_tool_fallback must be off, on, or auto")
    return value


def _fenced_json_blocks(text: str) -> list[str]:
    """Return the {...} bodies of ```json fenced blocks, in order.

    Linear scan: fences are paired open/close left to right. (A lazy regex over the
    whole text goes quadratic on model output that repeats an unterminated fence.)
    """
    blocks: list[str] = []
    i = text.find(_FENCE)
    while i != -1:
        j = text.find(_FENCE, i + len(_FENCE))
        if j == -1:
            break
        body = text[i + len(_FENCE):j]
        if body[:4].lower() == "json":
            body = body[4:]
        body = body.strip()
        if body.startswith("{") and body.endswith("}"):
            blocks.append(body)
        i = text.find(_FENCE, j + len(_FENCE))
    return blocks


@dataclass
class TextToolParseResult:
    """Result of attempting to parse a tool call from text."""

    ok: bool
    name: str | None = None
    arguments: dict[str, Any] | None = None
    raw: str | None = None
    error: str | None = None


def _extract_json_candidates(text: str) -> list[str]:
    """Extract potential JSON object candidates from text.

    Returns a deduplicated list preserving discovery order.
    Only extracts from:
    1. Fenced ```json blocks
    2. Bare JSON if the entire text is a single object
    """
    if not text:
        return []

    candidates: list[str] = []

    # 1) Fenced json blocks
    for candidate in _fenced_json_blocks(text):
        if candidate:
            candidates.append(candidate)

    # 2) Bare object if whole message looks like JSON
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        # Only add if not already found in a fence
        if stripped not in candidates:
            candidates.append(stripped)

    # Dedupe while preserving order
    seen: set[str] = set()
    result: list[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            result.append(c)

    return result


def parse_tool_call_from_text(text: str) -> TextToolParseResult:
    """Attempt to parse a single tool call from text content.

    Supports two formats:
    - {"tool": "name", "arguments": {...}}
    - {"name": "name", "arguments": {...}}

    Args:
        text: The model's text content

    Returns:
        TextToolParseResult with ok=True if successful, error details otherwise
    """
    candidates = _extract_json_candidates(text)

    if not candidates:
        return TextToolParseResult(ok=False, error="no_json_candidate")

    if len(candidates) > 1:
        return TextToolParseResult(
            ok=False,
            error=f"multiple_json_candidates:{len(candidates)}"
        )

    raw = candidates[0]

    # Strict JSON parsing - no repair
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        return TextToolParseResult(
            ok=False,
            error=f"invalid_json:{e.msg}:{e.pos}"
        )
    except (ValueError, RecursionError):
        return TextToolParseResult(ok=False, error="invalid_json:unparseable_value")

    if not isinstance(obj, dict):
        return TextToolParseResult(
            ok=False,
            error=f"json_not_object:{type(obj).__name__}"
        )

    # Accept either {"tool": ...} or {"name": ...}
    name = obj.get("tool") or obj.get("name")
    args = obj.get("arguments")

    if not isinstance(name, str) or not name:
        return TextToolParseResult(ok=False, error="missing_tool_name")

    if args is None:
        return TextToolParseResult(ok=False, error="missing_arguments")

    if not isinstance(args, dict):
        return TextToolParseResult(
            ok=False,
            error=f"arguments_not_object:{type(args).__name__}"
        )

    try:
        validate_json_values([name, args])
        # The engine will serialize these arguments into tool-call history.
        json.dumps(args, ensure_ascii=True)
    except (ValueError, RecursionError):
        return TextToolParseResult(ok=False, error="invalid_json:invalid_value")

    return TextToolParseResult(
        ok=True,
        name=name,
        arguments=args,
        raw=raw,
    )


def make_fallback_id(name: str, raw: str) -> str:
    """Generate a unique ID for a fallback-parsed tool call.

    Format: ttf_<hash12>
    """
    content = f"{name}:{raw}"
    h = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"ttf_{h}"


# Known tool names for validation (populated by engine)
KNOWN_TOOLS: frozenset[str] = frozenset()


def validate_tool_name(name: str, known_tools: frozenset[str]) -> str | None:
    """Validate that tool name exists in registry.

    Returns:
        None if valid, error message if invalid
    """
    if name not in known_tools:
        return f"unknown_tool:{name}"
    return None


__all__ = [
    "TextToolParseResult",
    "parse_tool_call_from_text",
    "make_fallback_id",
    "validate_tool_name",
]
