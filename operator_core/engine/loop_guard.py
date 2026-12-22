"""Detection of repeated tool-call steps (agent loops)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from operator_core.provider import ToolCall


def _canonicalize_args(args: dict[str, Any]) -> str:
    """Canonicalize tool arguments for hashing.

    Produces a deterministic string representation by sorting keys.
    """
    return json.dumps(args, sort_keys=True, separators=(",", ":"))


def _compute_tool_call_hash(tool_name: str, args: dict[str, Any]) -> str:
    """Compute hash of tool call for loop detection."""
    canonical = f"{tool_name}:{_canonicalize_args(args)}"
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


_LOOP_WINDOW = 6  # enough for 3 repetitions of a 2-step cycle


def detect_loop(recent_tool_hashes: list[str], tool_calls: list[ToolCall]) -> bool:
    """Check if we're in a tool call loop, recording this step in ``recent_tool_hashes``.

    Detects the same step 3 times in a row, or a 2-step cycle repeated 3 times.

    Args:
        recent_tool_hashes: Hashes of the last steps; updated in place.
        tool_calls: List of tool calls to check.

    Returns:
        True if loop detected, False otherwise.
    """
    if not tool_calls:
        return False

    # Compute hash for this set of tool calls
    combined = "".join(
        _compute_tool_call_hash(tc.name, tc.arguments)
        for tc in tool_calls
    )
    current_hash = hashlib.sha256(combined.encode()).hexdigest()[:16]

    # A loop is the same step 3 times in a row (A A A) or the same 2-step cycle 3
    # times in a row (A B A B A B). Arguments must match exactly, so a model that
    # is making progress (different paths, edits, commands) never trips this.
    recent_tool_hashes.append(current_hash)
    del recent_tool_hashes[:-_LOOP_WINDOW]
    recent = recent_tool_hashes
    for period in (1, 2):
        window = recent[-3 * period:]
        if len(window) == 3 * period and window == window[:period] * 3:
            return True

    return False
