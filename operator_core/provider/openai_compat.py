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

import os
from typing import Any
from urllib.parse import urlsplit

import httpx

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
from ._http import trust_env_for
from ._retry import ProviderRetry


class OpenAICompatError(Exception):
    """Base exception for OpenAI-compatible provider errors."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class OpenAICompatRateLimitError(OpenAICompatError):
    """Rate limit exceeded."""


class OpenAICompatServerError(OpenAICompatError):
    """Server error (5xx)."""


class OpenAICompatTimeoutError(OpenAICompatError):
    """Request timeout."""


class OpenAICompatInvalidJSONError(OpenAICompatError):
    """Invalid JSON in response."""


class OpenAICompatProvider(ProviderRetry):
    """OpenAI-compatible provider for any server implementing the chat completions API."""

    name = "openai"
    _http_error = OpenAICompatError
    _rate_limit_error = OpenAICompatRateLimitError
    _server_error = OpenAICompatServerError
    _timeout_error = OpenAICompatTimeoutError
    _invalid_json_error = OpenAICompatInvalidJSONError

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
        # The env key belongs to OpenAI: never attach it to another host on its own.
        if not api_key and self.base_url.lower().startswith("https://"):
            if urlsplit(self.base_url).hostname == "api.openai.com":
                api_key = os.environ.get("OPENAI_API_KEY")
        self.api_key = api_key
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
                trust_env=trust_env_for(self.base_url),
                timeout=httpx.Timeout(self.timeout),
                headers=headers,
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
    async def chat_completion(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        model: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> CompletionResult:
        """Send an OpenAI-compatible chat completion request."""
        client = await self._get_client()

        # Build request payload
        payload: dict[str, Any] = {
            "model": model,
            "messages": [self._serialize_message(m) for m in messages],
            "stream": False,
        }
        # Models have their own default. Thinking models tend to repeat themselves
        # endlessly at 0, and some hosted ones refuse any other value than theirs.
        if temperature is not None:
            payload["temperature"] = temperature

        if tools:
            payload["tools"] = [self._serialize_tool(t) for t in tools]

        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        # Execute with retry logic
        return await self._execute_with_retry(client, payload)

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


__all__ = [
    "OpenAICompatError",
    "OpenAICompatInvalidJSONError",
    "OpenAICompatProvider",
    "OpenAICompatRateLimitError",
    "OpenAICompatServerError",
    "OpenAICompatTimeoutError",
]
