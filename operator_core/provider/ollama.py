"""Ollama through its native API.

Ollama's OpenAI-compatible endpoint cannot set the context size. It then uses the server's
default, often 4,096 tokens, and refuses or cuts off anything longer.
"""

from __future__ import annotations

from typing import Any

from . import (
    CompletionResult,
    FinishReason,
    Message,
    ToolSchema,
    _make_tool_call,
    _malformed_tool_call,
    _parse_usage,
    _validate_response_text,
)
from .openai_compat import OpenAICompatProvider


class OllamaProvider(OpenAICompatProvider):
    """Ollama's /api/chat, with the context size the engine plans for."""

    name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", *, context_tokens: int | None = None,
                 **options: Any) -> None:
        # The OpenAI-style address is a common way to write it.
        super().__init__(base_url.rstrip("/").removesuffix("/v1"), **options)
        self.context_tokens = context_tokens

    def _endpoint(self) -> str:
        return "/api/chat"

    def _serialize_message(self, msg: Message) -> dict[str, Any]:
        result: dict[str, Any] = {"role": msg.role, "content": msg.content or ""}
        if msg.tool_calls:
            result["tool_calls"] = [
                {"id": call.id, "function": {"name": call.name, "arguments": call.arguments or {}}}
                for call in msg.tool_calls
            ]
        if msg.tool_call_id is not None:
            result["tool_call_id"] = msg.tool_call_id
        if msg.name is not None:
            result["tool_name"] = msg.name
        return result

    async def chat_completion(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        model: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> CompletionResult:
        """Send a chat request. Ollama has no tool_choice, so it is ignored."""
        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if self.context_tokens is not None:
            options["num_ctx"] = self.context_tokens
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        payload: dict[str, Any] = {
            "model": model,
            "messages": [self._serialize_message(message) for message in messages],
            "options": options,
            "stream": False,
            "truncate": False,  # an error is better than a model that silently lost its task
        }
        if tools:
            payload["tools"] = [self._serialize_tool(tool) for tool in tools]
        return await self._execute_with_retry(await self._get_client(), payload)

    def _parse_response(self, data: dict[str, Any], latency_ms: int) -> CompletionResult:
        if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
            raise self._http_error("Invalid provider response: expected a message object")
        message = data["message"]
        try:
            content = _validate_response_text(message.get("content")) or None
            reason = _validate_response_text(data.get("done_reason")) or "missing"
        except ValueError as exc:
            raise self._http_error(f"Invalid provider response: {exc}") from exc

        raw_calls = message.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            raw_calls = [None]
        calls = []
        for number, raw in enumerate(raw_calls, start=1):
            function = raw.get("function") if isinstance(raw, dict) else None
            if not isinstance(function, dict):
                calls.append(_malformed_tool_call("Tool call has no function"))
                continue
            calls.append(_make_tool_call(raw.get("id") or f"call_{number}", function.get("name", ""),
                                         function.get("arguments", {}), encoded_string=False))

        finish = {"stop": FinishReason.STOP, "length": FinishReason.LENGTH}.get(reason, FinishReason.ERROR)
        if calls and finish == FinishReason.STOP:
            finish = FinishReason.TOOL_CALLS
        return CompletionResult(
            content=content, tool_calls=calls, finish_reason=finish, finish_reason_raw=reason,
            usage=_parse_usage(data, prompt_key="prompt_eval_count", completion_key="eval_count"),
            latency_ms=latency_ms,
        )


__all__ = ["OllamaProvider"]
