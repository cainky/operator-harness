"""Snapshotting and validation of untrusted provider responses and their tool calls."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from operator_core._json_values import validate_json_values
from operator_core.engine._log_text import _LOG_REDACTOR
from operator_core.provider import (
    CompletionResult,
    FinishReason,
    ToolCall,
    ToolSchema,
    _read_provider_field,
)
from operator_core.provider._http import MAX_PROVIDER_RESPONSE_BYTES
from operator_core.provider.text_tool_fallback import (
    make_fallback_id,
    parse_tool_call_from_text,
    validate_tool_name,
)


def _provider_name(provider: object) -> str:
    """Provider label for model_request events ("ollama", "anthropic", "openai")."""
    name = getattr(provider, "name", None)
    return name if isinstance(name, str) and name else "unknown"


def snapshot_provider_response(
    response: CompletionResult, finish_reason: FinishReason, usage: object,
) -> CompletionResult:
    """Copy provider-owned objects once so validation and dispatch see the same fields."""
    content = response.content
    finish_reason_raw = response.finish_reason_raw
    calls = response.tool_calls
    if not isinstance(calls, list):
        raise ValueError("provider tool calls are malformed")
    copied_calls = []
    for call in calls:
        if not isinstance(call, ToolCall):
            raise ValueError("provider tool calls are malformed")
        copied_calls.append(ToolCall(
            id=call.id, name=call.name, arguments=call.arguments,
            arguments_raw=call.arguments_raw, arguments_error=call.arguments_error,
        ))
    return CompletionResult(
        content=content, tool_calls=copied_calls, finish_reason=finish_reason,
        finish_reason_raw=finish_reason_raw, usage=usage,
        latency_ms=_read_provider_field(response, "latency_ms"),
    )


def validate_provider_response(response: CompletionResult) -> None:
    """Raise if the response text or tool calls are malformed or exceed the size limit.

    Raises UnicodeEncodeError, ValueError, TypeError, RecursionError or OverflowError.
    """
    if any(value is not None and not isinstance(value, str)
           for value in (response.content, response.finish_reason_raw)):
        raise ValueError("provider response text must be a string")
    if any(
        not isinstance(call.name, str)
        or not isinstance(call.arguments_raw, str)
        or (call.arguments is not None and not isinstance(call.arguments, dict))
        or (call.arguments_error is not None and not isinstance(call.arguments_error, str))
        for call in response.tool_calls
    ):
        raise ValueError("provider tool calls are malformed")
    validate_json_values(
        [response.content, response.finish_reason_raw, *(
            [call.name, call.arguments, call.arguments_raw, call.arguments_error]
            for call in response.tool_calls
        )],
        check_finite=False,
        max_string_chars=MAX_PROVIDER_RESPONSE_BYTES,
    )
    encoder = json.JSONEncoder(ensure_ascii=True)
    for call in response.tool_calls:
        if call.arguments is None:
            continue
        remaining = MAX_PROVIDER_RESPONSE_BYTES
        for chunk in encoder.iterencode(call.arguments):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError("provider tool arguments exceed the size limit")


def fallback_tool_call_from_text(
    content: str, tools: Sequence[ToolSchema],
) -> tuple[ToolCall | None, str | None]:
    """Parse a tool call out of text content; returns (tool_call, error)."""
    parse_result = parse_tool_call_from_text(content)
    if not parse_result.ok:
        return None, f"fallback:{parse_result.error}"
    tool_names = frozenset(t.name for t in tools)
    name_error = validate_tool_name(parse_result.name, tool_names)
    if name_error:
        return None, f"fallback:{name_error}"
    return ToolCall(
        id=make_fallback_id(parse_result.name, parse_result.raw or ""),
        name=parse_result.name,
        arguments=parse_result.arguments,
        arguments_raw=json.dumps(parse_result.arguments, ensure_ascii=True),
        arguments_error=None,
    ), None


def collect_tool_call_ids(tool_calls: Sequence[ToolCall]) -> set[str] | None:
    """Return the batch's IDs, or None if any is empty, non-UTF-8 or duplicated.

    Tool results are paired by ID; ambiguous identifiers make the entire batch invalid.
    """
    ids: set[str] = set()
    for call in tool_calls:
        if not isinstance(call.id, str) or not call.id.strip() or call.id in ids:
            return None
        try:
            call.id.encode("utf-8")
        except UnicodeEncodeError:
            return None
        ids.add(call.id)
    return ids


def assign_unique_tool_call_ids(
    tool_calls: Sequence[ToolCall], used_tool_ids: set[str], ids: set[str], step_id: int,
) -> None:
    """Rewrite unusable IDs in place and add every ID to ``used_tool_ids``.

    Keeps IDs bounded, portable and unambiguous across the run; avoids persisting
    credential-shaped IDs in logs or reports.
    """
    reserved_ids = used_tool_ids | ids
    for call in tool_calls:
        if (call.id in used_tool_ids or len(call.id) > 256
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", call.id)
                or _LOG_REDACTOR.redact(call.id)[1].applied):
            suffix = 0
            candidate = f"operator_{step_id}_{suffix}"
            while candidate in reserved_ids:
                suffix += 1
                candidate = f"operator_{step_id}_{suffix}"
            call.id = candidate
            reserved_ids.add(candidate)
        used_tool_ids.add(call.id)
