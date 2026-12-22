"""Environment settings must not send local prompts or the OpenAI key somewhere else."""

import asyncio
import sys

import httpx
import pytest

from operator_core.provider.anthropic import AnthropicProvider
from operator_core.provider.factory import create_provider
from operator_core.provider.ollama import OllamaProvider
from operator_core.provider.openai_compat import OpenAICompatProvider


@pytest.mark.parametrize("cls", [AnthropicProvider, OllamaProvider, OpenAICompatProvider])
@pytest.mark.parametrize(
    ("url", "trusted"),
    [
        ("http://localhost:11434", False),
        ("http://127.0.0.1:8000/v1", False),
        ("http://127.1:8000", False),
        ("http://2130706433:8000", False),
        ("http://0x7f000001:8000", False),
        ("http://service.localhost:8000", False),
        ("http://[::1]:8000", False),
        ("http://[::ffff:127.0.0.1]:8000", False),
        ("https://models.example.com", True),
    ],
)
async def test_loopback_clients_ignore_env_proxies(cls, url, trusted):
    kwargs = {"api_key": "k"} if cls is not OllamaProvider else {}
    provider = cls(base_url=url, **kwargs)
    client = await provider._get_client()
    try:
        assert client.trust_env is trusted
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_legacy_loopback_prompt_is_not_sent_to_proxy(monkeypatch):
    seen = []

    async def serve(reader, writer, label):
        headers = await reader.readuntil(b"\r\n\r\n")
        length = next((int(line.split(b":", 1)[1]) for line in headers.split(b"\r\n")
                       if line.lower().startswith(b"content-length:")), 0)
        body = await reader.readexactly(length)
        seen.append((label, body))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    target = await asyncio.start_server(lambda r, w: serve(r, w, "target"), "127.0.0.1", 0)
    proxy = await asyncio.start_server(lambda r, w: serve(r, w, "proxy"), "127.0.0.1", 0)
    target_port = target.sockets[0].getsockname()[1]
    proxy_port = proxy.sockets[0].getsockname()[1]
    for key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy_port}")
    provider = OllamaProvider(base_url=f"http://127.1:{target_port}")
    try:
        client = await provider._get_client()
        try:
            await client.post("/", content=b"private-prompt-probe")
        except httpx.ConnectError:
            # Some Windows resolvers do not accept legacy IPv4 notation.
            if sys.platform != "win32":
                raise
        else:
            assert ("target", b"private-prompt-probe") in seen
        assert all(label != "proxy" for label, _ in seen)
    finally:
        await provider.close()
        target.close()
        proxy.close()
        await asyncio.gather(target.wait_closed(), proxy.wait_closed())


@pytest.mark.parametrize(
    ("model", "base_url", "expected"),
    [
        ("ollama/qwen", None, None),
        ("qwen", None, None),
        ("runpod/qwen", "https://pod.example.com/v1", None),
        ("qwen", "http://api.openai.com", None),
        ("qwen", "https://api.openai.com.example.com", None),
        ("qwen", "https://api.openai.com/v1", "sk-env"),
        ("openai/gpt", None, "sk-env"),
        ("openai/gpt", "https://gateway.example.com", "sk-env"),
    ],
)
def test_env_openai_key_only_goes_to_openai(monkeypatch, model, base_url, expected):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    provider, _ = create_provider(model, base_url=base_url)
    assert provider.api_key == expected
