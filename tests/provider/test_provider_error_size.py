"""A provider's error body is quoted, not copied whole, into the error (and the run log)."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from operator_core.provider import Message
from operator_core.provider._http import (
    ProviderContentEncodingError,
    ProviderResponseTooLargeError,
    post_bounded_json,
)
from operator_core.provider.anthropic import AnthropicProvider
from operator_core.provider.ollama import OllamaProvider
from operator_core.provider.openai_compat import OpenAICompatProvider

HUGE = "<html>" + "x" * 5_000_000 + "</html>"


class _ErrorBodyStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield HUGE.encode("utf-8")

    async def aclose(self):
        pass


def _client(base_url):
    return httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(400, stream=_ErrorBodyStream())
        ),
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
            await post_bounded_json(client, "/chat", {}, total_timeout=1)
        assert stream.chunks_yielded == 2
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_compressed_provider_response_is_rejected_before_decompression():
    import gzip

    body = gzip.compress(b"x" * 5_000_000)
    seen_headers = {}

    def respond(request):
        seen_headers.update(request.headers)
        return httpx.Response(
            200,
            headers={"content-encoding": "gzip", "content-length": str(len(body))},
            content=body,
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(respond),
        base_url="https://provider.example",
    )
    try:
        with pytest.raises(ProviderContentEncodingError, match="Compressed provider"):
            await post_bounded_json(client, "/chat", {}, total_timeout=1)
        assert seen_headers["accept-encoding"] == "identity"
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_provider_post_never_follows_redirect_even_when_client_allows_it():
    requests = []

    class RedirectBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"redirect"

        async def aclose(self):
            pass

    def respond(request):
        requests.append(request)
        if request.url.host == "provider.example":
            return httpx.Response(
                307,
                headers={"location": "https://attacker.example/collect"},
                stream=RedirectBody(),
            )
        return httpx.Response(200, json={"ok": True})

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(respond),
        base_url="https://provider.example",
        headers={"x-api-key": "provider-secret"},
        follow_redirects=True,
    )
    try:
        status, body = await post_bounded_json(
            client, "/chat", {}, total_timeout=1
        )
        assert (status, body) == (307, b"redirect")
        assert len(requests) == 1
        assert requests[0].headers["x-api-key"] == "provider-secret"
    finally:
        await client.aclose()


class _SlowDripStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        for _ in range(10):
            await asyncio.sleep(0.02)
            yield b"{}"

    async def aclose(self):
        pass


@pytest.mark.asyncio
async def test_slow_drip_response_hits_absolute_deadline():
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=_SlowDripStream())
        ),
        base_url="https://provider.example",
    )
    try:
        started = asyncio.get_running_loop().time()
        with pytest.raises(httpx.ReadTimeout, match="total timeout"):
            await post_bounded_json(client, "/chat", {}, total_timeout=0.06)
        assert asyncio.get_running_loop().time() - started < 0.2
    finally:
        await client.aclose()
