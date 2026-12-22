"""Shared message serialization and response parsing for OpenAI-compatible APIs."""

from __future__ import annotations

from typing import Any

from . import (
    CompletionResult,
    FinishReason,
    Message,
    ToolCall,
    ToolSchema,
    _parse_usage,
    _validate_response_text,
    normalize_finish_reason,
    parse_legacy_function_call,
    parse_tool_calls,
)


class OpenAIWireFormat:
    """The wire format shared by Ollama and OpenAI-compatible providers."""

    def _serialize_message(self, msg: Message) -> dict[str, Any]:
        """Convert a Message to API format."""
        result: dict[str, Any] = {"role": msg.role}

        if msg.content is not None:
            result["content"] = msg.content

        if msg.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments_raw,
                    },
                }
                for tc in msg.tool_calls
            ]

        if msg.tool_call_id is not None:
            result["tool_call_id"] = msg.tool_call_id

        if msg.name is not None:
            result["name"] = msg.name

        return result

    def _serialize_tool(self, tool: ToolSchema) -> dict[str, Any]:
        """Convert a ToolSchema to API format."""
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }

    def _parse_response(self, data: dict[str, Any], latency_ms: int) -> CompletionResult:
        """Parse the API response into CompletionResult."""
        if not isinstance(data, dict):
            raise self._http_error("Invalid provider response: expected an object")
        choices = data.get("choices", [])
        if not isinstance(choices, list):
            raise self._http_error("Invalid provider response: choices must be a list")
        if not choices:
            return CompletionResult(
                content=None,
                tool_calls=[],
                finish_reason=FinishReason.ERROR,
                finish_reason_raw="no_choices",
                usage=None,
                latency_ms=latency_ms,
            )

        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(choice.get("message", {}), dict):
            raise self._http_error("Invalid provider response: choice and message must be objects")
        message = choice.get("message", {})

        # Extract content (normalize empty string to None)
        try:
            content = _validate_response_text(message.get("content"))
        except ValueError as exc:
            raise self._http_error(f"Invalid provider response: {exc}") from exc
        if content == "":
            content = None

        # Parse tool calls
        tool_calls: list[ToolCall] = []

        # Check for modern tool_calls format
        if "tool_calls" in message:
            tool_calls = parse_tool_calls(message["tool_calls"])

        # Check for legacy function_call format
        elif "function_call" in message:
            tool_calls = parse_legacy_function_call(message["function_call"])

        # Get finish reason
        try:
            finish_reason_raw = _validate_response_text(choice.get("finish_reason")) or "missing"
        except ValueError as exc:
            raise self._http_error(f"Invalid provider finish reason: {exc}") from exc
        finish_reason = normalize_finish_reason(finish_reason_raw)

        # If we have tool calls but finish reason is stop, correct it
        if tool_calls and finish_reason == FinishReason.STOP:
            finish_reason = FinishReason.TOOL_CALLS

        # Parse usage
        usage = None
        if "usage" in data and data["usage"]:
            usage = _parse_usage(
                data["usage"], prompt_key="prompt_tokens",
                completion_key="completion_tokens", total_key="total_tokens",
            )

        return CompletionResult(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            finish_reason_raw=finish_reason_raw,
            usage=usage,
            latency_ms=latency_ms,
        )

