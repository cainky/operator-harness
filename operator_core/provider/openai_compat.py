"""OpenAI-compatible LLM provider.

Works with any server that implements the OpenAI chat completions API:
- Ollama
- vLLM
- text-generation-webui
- LM Studio
- RunPod/Lambda Labs
- OpenAI itself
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
    normalize_finish_reason,
    parse_legacy_function_call,
    parse_tool_calls,
)
from ._http import post_bounded_json


class OpenAICompatError(Exception):
    """Base exception for OpenAI-compatible provider errors."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class OpenAICompatRateLimitError(OpenAICompatError):
    """Rate limit exceeded."""

    pass


class OpenAICompatServerError(OpenAICompatError):
    """Server error (5xx)."""

    pass


class OpenAICompatTimeoutError(OpenAICompatError):
    """Request timeout."""

    pass


class OpenAICompatInvalidJSONError(OpenAICompatError):
    """Invalid JSON in response."""

    pass


class OpenAICompatProvider:
    """OpenAI-compatible provider for any server implementing the chat completions API."""

    name = "openai"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries_rate_limit: int = 3,
        max_retries_server_error: int = 2,
        max_retries_timeout: int = 1,
        max_retries_invalid_json: int = 1,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout
        self.max_retries_rate_limit = max_retries_rate_limit
        self.max_retries_server_error = max_retries_server_error
        self.max_retries_timeout = max_retries_timeout
        self.max_retries_invalid_json = max_retries_invalid_json
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None:
            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout),
                headers=headers,
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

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

    async def chat_completion(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        model: str = "qwen2.5-coder:14b",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> CompletionResult:
        """Send a chat completion request."""
        client = await self._get_client()

        # Build request payload
        payload: dict[str, Any] = {
            "model": model,
            "messages": [self._serialize_message(m) for m in messages],
            "temperature": temperature,
            "stream": False,
        }

        if tools:
            payload["tools"] = [self._serialize_tool(t) for t in tools]

        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        # Execute with retry logic
        return await self._execute_with_retry(client, payload)

    async def _execute_with_retry(
        self, client: httpx.AsyncClient, payload: dict[str, Any]
    ) -> CompletionResult:
        """Execute request with retry logic for various error types."""
        rate_limit_retries = 0
        server_error_retries = 0
        timeout_retries = 0
        invalid_json_retries = 0

        while True:
            start_time = time.perf_counter()

            try:
                status_code, body = await post_bounded_json(
                    client, "/v1/chat/completions", payload
                )
                latency_ms = int((time.perf_counter() - start_time) * 1000)

                # Check for rate limit
                if status_code == 429:
                    if rate_limit_retries < self.max_retries_rate_limit:
                        rate_limit_retries += 1
                        await self._backoff(rate_limit_retries)
                        continue
                    raise OpenAICompatRateLimitError(
                        f"Rate limit exceeded after {rate_limit_retries} retries",
                        status_code=status_code,
                    )

                # Check for server errors
                if 500 <= status_code < 600:
                    if server_error_retries < self.max_retries_server_error:
                        server_error_retries += 1
                        await self._backoff(server_error_retries)
                        continue
                    raise OpenAICompatServerError(
                        f"Server error {status_code} after {server_error_retries} retries",
                        status_code=status_code,
                    )

                # Check for other errors
                if status_code != 200:
                    raise OpenAICompatError(
                        f"HTTP {status_code}: {body.decode('utf-8', errors='replace')}",
                        status_code=status_code,
                    )

                # Parse response
                try:
                    data = json.loads(body)
                except json.JSONDecodeError as e:
                    if invalid_json_retries < self.max_retries_invalid_json:
                        invalid_json_retries += 1
                        continue
                    raise OpenAICompatInvalidJSONError(f"Invalid JSON response: {e}") from e

                return self._parse_response(data, latency_ms)

            except httpx.TimeoutException as e:
                if timeout_retries < self.max_retries_timeout:
                    timeout_retries += 1
                    continue
                raise OpenAICompatTimeoutError(f"Request timed out after {timeout_retries} retries") from e

    async def _backoff(self, retry_count: int) -> None:
        """Exponential backoff with jitter."""
        delay = min(2**retry_count + 0.1, 30)  # Cap at 30 seconds
        await asyncio.sleep(delay)

    def _parse_response(self, data: dict[str, Any], latency_ms: int) -> CompletionResult:
        """Parse the API response into CompletionResult."""
        choices = data.get("choices", [])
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
        message = choice.get("message", {})

        # Extract content (normalize empty string to None)
        content = message.get("content")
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
        finish_reason_raw = choice.get("finish_reason", "stop") or "stop"
        finish_reason = normalize_finish_reason(finish_reason_raw)

        # If we have tool calls but finish reason is stop, correct it
        if tool_calls and finish_reason == FinishReason.STOP:
            finish_reason = FinishReason.TOOL_CALLS

        # Parse usage
        usage = None
        if "usage" in data and data["usage"]:
            usage_data = data["usage"]
            usage = Usage(
                prompt_tokens=usage_data.get("prompt_tokens", 0),
                completion_tokens=usage_data.get("completion_tokens", 0),
                total_tokens=usage_data.get("total_tokens", 0),
            )

        return CompletionResult(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            finish_reason_raw=finish_reason_raw,
            usage=usage,
            latency_ms=latency_ms,
        )


__all__ = [
    "OpenAICompatError",
    "OpenAICompatInvalidJSONError",
    "OpenAICompatProvider",
    "OpenAICompatRateLimitError",
    "OpenAICompatServerError",
    "OpenAICompatTimeoutError",
]
