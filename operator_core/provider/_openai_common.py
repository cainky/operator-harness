"""Shared request and retry handling for OpenAI-compatible providers."""

from __future__ import annotations

from typing import Any

from . import CompletionResult, Message, ToolSchema
from ._openai_wire import OpenAIWireFormat
from ._retry import ProviderRetry


class OpenAICompatibleAdapter(OpenAIWireFormat, ProviderRetry):
    """Share protocol handling while subclasses choose connection and error types."""

    async def chat_completion(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        model: str = "qwen2.5-coder:14b",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> CompletionResult:
        """Send an OpenAI-compatible chat completion request."""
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

