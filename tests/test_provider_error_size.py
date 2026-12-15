"""A provider's error body is quoted, not copied whole, into the error (and the run log)."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from operator_core.provider import Message
from operator_core.provider._http import (
    ProviderResponseTooLargeError,
    post_bounded_json,
)
from operator_core.provider.anthropic import AnthropicProvider
from operator_core.provider.ollama import OllamaProvider
from operator_core.provider.openai_compat import OpenAICompatProvider

HUGE = "<html>" + "x" * 5_000_000 + "</html>"


def _client(base_url):
    return httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(400, text=HUGE)),
        base_url=base_url,
    )


@pytest.mark.parametrize("make,base", [
    (lambda: AnthropicProvider(api_key="k"), "https://api.anthropic.com"),
    (lambda: OllamaProvider(), "http://localhost:11434"),
    (lambda: OpenAICompatProvider(base_url="https://api.openai.com", api_key="k"),
     "https://api.openai.com"),
])
def test_error_body_is_capped(make, base):
    provider = make()
    provider._client = _client(base)
    with pytest.raises(Exception) as exc:
        asyncio.run(provider.chat_completion([Message(role="user", content="hi")], model="m"))
    assert "HTTP 400" in str(exc.value)
    assert len(str(exc.value)) < 3000


class _LargeChunkStream(httpx.AsyncByteStream):
    def __init__(self):
        self.chunks_yielded = 0

    async def __aiter__(self):
        for _ in range(10):
            self.chunks_yielded += 1
            yield b"x" * 10

    async def aclose(self):
        pass


@pytest.mark.asyncio
async def test_success_response_is_capped_while_streaming(monkeypatch):
    import operator_core.provider._http as provider_http

    monkeypatch.setattr(provider_http, "MAX_PROVIDER_RESPONSE_BYTES", 16)
    stream = _LargeChunkStream()
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=stream)
        ),
        base_url="https://provider.example",
    )
    try:
        with pytest.raises(ProviderResponseTooLargeError):
            await post_bounded_json(client, "/chat", {})
        assert stream.chunks_yielded == 2
    finally:
        await client.aclose()
