"""Anthropic provider for Claude models.

Uses the Anthropic Messages API (not OpenAI-compatible).
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from . import (
    CompletionResult,
    FinishReason,
    Message,
    ToolCall,
    ToolSchema,
    _make_tool_call,
    _parse_usage,
    _validate_response_text,
)
from ._http import trust_env_for
from ._retry import ProviderRetry


class AnthropicError(Exception):
    """Base exception for Anthropic provider errors."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class AnthropicRateLimitError(AnthropicError):
    """Rate limit exceeded."""

    pass


class AnthropicServerError(AnthropicError):
    """Server error (5xx)."""

    pass


class AnthropicTimeoutError(AnthropicError):
    """Request timeout."""

    pass


class AnthropicProvider(ProviderRetry):
    """Anthropic provider using the Messages API."""

    name = "anthropic"
    _resource = "messages"
    _http_error = AnthropicError
    _rate_limit_error = AnthropicRateLimitError
    _server_error = AnthropicServerError
    _timeout_error = AnthropicTimeoutError
    _invalid_json_error = AnthropicError
    max_retries_invalid_json = 0

    def _invalid_json_message(self, exc: Exception) -> str:
        return "Invalid JSON response"

    API_VERSION = "2023-06-01"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        timeout: float = 120.0,
        max_retries_rate_limit: int = 3,
        max_retries_server_error: int = 2,
        max_retries_timeout: int = 1,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.timeout = timeout
        self.max_retries_rate_limit = max_retries_rate_limit
        self.max_retries_server_error = max_retries_server_error
        self.max_retries_timeout = max_retries_timeout
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None:
            if not self.api_key:
                raise AnthropicError("ANTHROPIC_API_KEY not set")

            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                trust_env=trust_env_for(self.base_url),
                timeout=httpx.Timeout(self.timeout),
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": self.API_VERSION,
                    "content-type": "application/json",
                },
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _convert_messages(self, messages: list[Message]) -> tuple[str | None, list[dict[str, Any]]]:
        """Convert messages to Anthropic format, extracting system message."""
        system_parts = []
        converted = []
        tool_results = None

        for msg in messages:
            if msg.role != "tool":
                tool_results = None
            if msg.role == "system":
                # Anthropic wants system as separate parameter
                if msg.content:
                    system_parts.append(msg.content)
                continue

            if msg.role == "assistant" and msg.tool_calls:
                # Convert tool calls to Anthropic format
                content = []
                if msg.content:
                    content.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    content.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments or {},
                    })
                converted.append({"role": "assistant", "content": content})

            elif msg.role == "tool":
                if tool_results is None:
                    tool_results = []
                    converted.append({"role": "user", "content": tool_results})
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id,
                    "content": msg.content or "",
                })

            else:
                # Regular message
                converted.append({
                    "role": msg.role,
                    "content": msg.content or "",
                })

        return "\n\n".join(system_parts) or None, converted

    def _convert_tools(self, tools: list[ToolSchema]) -> list[dict[str, Any]]:
        """Convert tools to Anthropic format."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in tools
        ]

    async def chat_completion(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        model: str = "claude-3-5-sonnet-20241022",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> CompletionResult:
        """Send a chat completion request to Anthropic."""
        client = await self._get_client()

        # Convert messages
        system_content, converted_messages = self._convert_messages(messages)

        # Build request payload
        payload: dict[str, Any] = {
            "model": model,
            "messages": converted_messages,
            "max_tokens": max_tokens or 4096,
        }

        if system_content:
            payload["system"] = system_content

        if temperature > 0:
            payload["temperature"] = temperature

        if tools:
            payload["tools"] = self._convert_tools(tools)

        if tool_choice:
            if tool_choice == "auto":
                payload["tool_choice"] = {"type": "auto"}
            elif tool_choice == "required":
                payload["tool_choice"] = {"type": "any"}
            elif isinstance(tool_choice, dict) and "function" in tool_choice:
                payload["tool_choice"] = {
                    "type": "tool",
                    "name": tool_choice["function"]["name"],
                }

        # Execute with retry logic
        return await self._execute_with_retry(client, payload)

    def _parse_response(self, data: dict[str, Any], latency_ms: int) -> CompletionResult:
        """Parse Anthropic response into CompletionResult."""
        if not isinstance(data, dict):
            raise AnthropicError("Invalid provider response: expected an object")
        content_blocks = data.get("content", [])
        if not isinstance(content_blocks, list):
            raise AnthropicError("Invalid provider response: content must be a list")
        try:
            stop_reason = _validate_response_text(data.get("stop_reason")) or "missing"
        except ValueError as exc:
            raise AnthropicError(f"Invalid provider finish reason: {exc}") from exc

        # Extract text content and tool calls
        text_blocks: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in content_blocks:
            if not isinstance(block, dict):
                raise AnthropicError("Invalid provider response: content block must be an object")
            if block.get("type") == "text":
                try:
                    text = _validate_response_text(block.get("text"))
                except ValueError as exc:
                    raise AnthropicError(f"Invalid provider response: {exc}") from exc
                if text is not None:
                    text_blocks.append(text)
            elif block.get("type") == "tool_use":
                tool_calls.append(_make_tool_call(
                    block.get("id", ""), block.get("name", ""), block.get("input", {}),
                    encoded_string=False,
                ))

        # Map finish reason
        if stop_reason == "tool_use":
            finish_reason = FinishReason.TOOL_CALLS
        elif stop_reason in ("max_tokens", "model_context_window_exceeded"):
            finish_reason = FinishReason.LENGTH
        elif stop_reason in ("end_turn", "stop_sequence"):
            finish_reason = FinishReason.STOP
        else:
            # Refusals and paused or unknown turns cannot be dispatched as
            # completed responses. Continuation of server-tool turns is not supported.
            finish_reason = FinishReason.ERROR

        if tool_calls and finish_reason == FinishReason.STOP:
            finish_reason = FinishReason.ERROR

        # Parse usage
        usage = None
        if "usage" in data:
            usage = _parse_usage(
                data["usage"], prompt_key="input_tokens", completion_key="output_tokens"
            )

        return CompletionResult(
            content="".join(text_blocks) if text_blocks else None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            finish_reason_raw=stop_reason,
            usage=usage,
            latency_ms=latency_ms,
        )


__all__ = [
    "AnthropicError",
    "AnthropicProvider",
    "AnthropicRateLimitError",
    "AnthropicServerError",
    "AnthropicTimeoutError",
]
