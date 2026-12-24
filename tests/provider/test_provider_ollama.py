"""Ollama's native API: the context size it is asked for, and its message format."""

from __future__ import annotations

import json

import httpx
import pytest

from operator_core.provider import FinishReason, Message, ToolCall, ToolSchema
from operator_core.provider.ollama import OllamaProvider
from operator_core.provider.openai_compat import OpenAICompatError


async def _chat(reply, messages=None, *, base_url="http://localhost:11434", **options):
    seen = []

    async def stream():
        yield json.dumps(reply).encode()

    def handle(request):
        seen.append(request)
        return httpx.Response(200, stream=_Stream(stream))

    provider = OllamaProvider(base_url, context_tokens=16_000)
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url=provider.base_url)
    try:
        result = await provider.chat_completion(
            messages or [Message(role="user", content="hi")], model="m", **options)
    finally:
        await provider.close()
    return result, str(seen[0].url), json.loads(seen[0].content)


class _Stream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self._chunks = chunks

    async def __aiter__(self):
        async for chunk in self._chunks():
            yield chunk


def _reply(message, reason="stop"):
    return {"message": message, "done_reason": reason, "prompt_eval_count": 7, "eval_count": 5}


@pytest.mark.parametrize("base_url", ["http://localhost:11434", "http://localhost:11434/", "http://localhost:11434/v1"])
async def test_request_sets_the_context_size_and_refuses_silent_truncation(base_url):
    _, url, body = await _chat(_reply({"content": "ok"}), base_url=base_url, max_tokens=900,
                               tools=[ToolSchema("read_file", "Read", {"type": "object"})])
    assert url == "http://localhost:11434/api/chat"
    assert body["options"] == {"temperature": 0.0, "num_ctx": 16_000, "num_predict": 900}
    assert body["truncate"] is False and body["stream"] is False
    assert body["tools"][0]["function"]["name"] == "read_file"


async def test_tool_exchange_is_sent_with_object_arguments():
    call = ToolCall("c1", "read_file", {"path": "a"}, '{"path": "a"}')
    _, _, body = await _chat(_reply({"content": "ok"}), [
        Message("assistant", None, [call]), Message("tool", "text", tool_call_id="c1", name="read_file")])
    assistant, tool = body["messages"]
    assert assistant["tool_calls"] == [{"id": "c1", "function": {"name": "read_file", "arguments": {"path": "a"}}}]
    assert tool == {"role": "tool", "content": "text", "tool_call_id": "c1", "tool_name": "read_file"}


async def test_tool_calls_without_ids_get_distinct_ones():
    call = {"function": {"name": "read_file", "arguments": {"path": "a"}}}
    result, _, _ = await _chat(_reply({"content": "", "tool_calls": [call, call]}))
    assert result.finish_reason == FinishReason.TOOL_CALLS and result.content is None
    assert [c.id for c in result.tool_calls] == ["call_1", "call_2"]
    assert result.tool_calls[0].arguments == {"path": "a"}
    assert result.usage.total_tokens == 12


@pytest.mark.parametrize(("reason", "expected"), [
    ("stop", FinishReason.STOP), ("length", FinishReason.LENGTH),
    ("load", FinishReason.ERROR), (None, FinishReason.ERROR),
])
async def test_finish_reasons(reason, expected):
    result, _, _ = await _chat(_reply({"content": "x"}, reason))
    assert result.finish_reason == expected


@pytest.mark.parametrize("calls", ["x", [None], [{}], [{"function": "x"}], [{"function": {"name": 5}}],
                                   [{"function": {"name": "a", "arguments": "x"}}]])
async def test_malformed_tool_calls_are_reported_not_run(calls):
    result, _, _ = await _chat(_reply({"content": "", "tool_calls": calls}))
    assert [c.arguments for c in result.tool_calls] == [None]


@pytest.mark.parametrize("reply", [[], {}, {"message": None}, {"message": {"content": 5}, "done_reason": "stop"}])
async def test_malformed_replies_are_errors(reply):
    with pytest.raises(OpenAICompatError):
        await _chat(reply)
