"""Anthropic provider for Claude models.

Uses the Anthropic Messages API (not OpenAI-compatible).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any

import httpx

from . import (
    CompletionResult,
    FinishReason,
    Message,
    ToolCall,
    ToolSchema,
    Usage,
)
from ._http import post_bounded_json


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


class AnthropicProvider:
    """Anthropic provider using the Messages API."""

    name = "anthropic"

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
        system_content = None
        converted = []

        for msg in messages:
            if msg.role == "system":
                # Anthropic wants system as separate parameter
                system_content = msg.content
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
                # Convert tool result to Anthropic format
                converted.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id,
                        "content": msg.content or "",
                    }],
                })

            else:
                # Regular message
                converted.append({
                    "role": msg.role,
                    "content": msg.content or "",
                })

        return system_content, converted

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

    async def _execute_with_retry(
        self, client: httpx.AsyncClient, payload: dict[str, Any]
    ) -> CompletionResult:
        """Execute request with retry logic."""
        rate_limit_retries = 0
        server_error_retries = 0
        timeout_retries = 0

        while True:
            start_time = time.perf_counter()

            try:
                status_code, body = await post_bounded_json(client, "/v1/messages", payload)
                latency_ms = int((time.perf_counter() - start_time) * 1000)

                # Check for rate limit
                if status_code == 429:
                    if rate_limit_retries < self.max_retries_rate_limit:
                        rate_limit_retries += 1
                        await self._backoff(rate_limit_retries)
                        continue
                    raise AnthropicRateLimitError(
                        f"Rate limit exceeded after {rate_limit_retries} retries",
                        status_code=status_code,
                    )

                # Check for server errors
                if 500 <= status_code < 600:
                    if server_error_retries < self.max_retries_server_error:
                        server_error_retries += 1
                        await self._backoff(server_error_retries)
                        continue
                    raise AnthropicServerError(
                        f"Server error {status_code} after {server_error_retries} retries",
                        status_code=status_code,
                    )

                # Check for other errors
                if status_code != 200:
                    raise AnthropicError(
                        f"HTTP {status_code}: {body.decode('utf-8', errors='replace')}",
                        status_code=status_code,
                    )

                data = json.loads(body)
                return self._parse_response(data, latency_ms)

            except httpx.TimeoutException as e:
                if timeout_retries < self.max_retries_timeout:
                    timeout_retries += 1
                    continue
                raise AnthropicTimeoutError(f"Request timed out after {timeout_retries} retries") from e

    async def _backoff(self, retry_count: int) -> None:
        """Exponential backoff."""
        delay = min(2**retry_count + 0.1, 30)
        await asyncio.sleep(delay)

    def _parse_response(self, data: dict[str, Any], latency_ms: int) -> CompletionResult:
        """Parse Anthropic response into CompletionResult."""
        content_blocks = data.get("content", [])
        stop_reason = data.get("stop_reason", "end_turn")

        # Extract text content and tool calls
        text_content = None
        tool_calls: list[ToolCall] = []

        for block in content_blocks:
            if block.get("type") == "text":
                text_content = block.get("text")
            elif block.get("type") == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.get("id", ""),
                    name=block.get("name", ""),
                    arguments=block.get("input", {}),
                    arguments_raw=json.dumps(block.get("input", {})),
                    arguments_error=None,
                ))

        # Map finish reason
        if stop_reason == "tool_use":
            finish_reason = FinishReason.TOOL_CALLS
        elif stop_reason == "max_tokens":
            finish_reason = FinishReason.LENGTH
        else:
            finish_reason = FinishReason.STOP

        # Parse usage
        usage = None
        if "usage" in data:
            usage_data = data["usage"]
            usage = Usage(
                prompt_tokens=usage_data.get("input_tokens", 0),
                completion_tokens=usage_data.get("output_tokens", 0),
                total_tokens=usage_data.get("input_tokens", 0) + usage_data.get("output_tokens", 0),
            )

        return CompletionResult(
            content=text_content,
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
