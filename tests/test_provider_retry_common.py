"""Provider adapters retain their own errors and retry behavior."""

from unittest.mock import AsyncMock

import httpx
import pytest

from operator_core.provider.anthropic import (
    AnthropicError,
    AnthropicProvider,
    AnthropicRateLimitError,
    AnthropicServerError,
    AnthropicTimeoutError,
)
from operator_core.provider.ollama import (
    OllamaInvalidJSONError,
    OllamaProvider,
    OllamaRateLimitError,
    OllamaServerError,
    OllamaTimeoutError,
)
from operator_core.provider.openai_compat import (
    OpenAICompatInvalidJSONError,
    OpenAICompatProvider,
    OpenAICompatRateLimitError,
    OpenAICompatServerError,
    OpenAICompatTimeoutError,
)

_SUCCESS = (200, b'{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}')
_PROVIDERS = [
    (OllamaProvider, (OllamaRateLimitError, OllamaServerError,
                      OllamaTimeoutError, OllamaInvalidJSONError)),
    (OpenAICompatProvider, (OpenAICompatRateLimitError, OpenAICompatServerError,
                           OpenAICompatTimeoutError, OpenAICompatInvalidJSONError)),
]


@pytest.mark.parametrize("body", [b"invalid", b"\xff"])
async def test_anthropic_invalid_json_raises_provider_error(monkeypatch, body):
    send = AsyncMock(return_value=(200, body))
    monkeypatch.setattr("operator_core.provider._retry.post_bounded_json", send)
    with pytest.raises(AnthropicError, match="Invalid JSON response"):
        await AnthropicProvider(api_key="test")._execute_with_retry(None, {})
    assert send.await_count == 1


@pytest.mark.parametrize("provider_type,errors", _PROVIDERS)
@pytest.mark.parametrize("failure", [(429, b"limited"), (503, b"unavailable"),
                                    httpx.ReadTimeout("timeout"), (200, b"invalid"),
                                    (200, b"\xff")])
async def test_retry_then_success(monkeypatch, provider_type, errors, failure):
    send = AsyncMock(side_effect=[failure, _SUCCESS])
    monkeypatch.setattr("operator_core.provider._retry.post_bounded_json", send)
    provider = provider_type()
    provider._backoff = AsyncMock()
    result = await provider._execute_with_retry(None, {})
    assert result.content == "ok"
    assert send.await_count == 2


@pytest.mark.parametrize("provider_type,errors", _PROVIDERS)
@pytest.mark.parametrize("failure,index", [((429, b"limited"), 0), ((503, b"unavailable"), 1),
                                           (httpx.ReadTimeout("timeout"), 2), ((200, b"invalid"), 3)])
async def test_exhausted_retry_uses_provider_specific_error(monkeypatch, provider_type, errors,
                                                         failure, index):
    send = AsyncMock(side_effect=[failure])
    monkeypatch.setattr("operator_core.provider._retry.post_bounded_json", send)
    provider = provider_type(max_retries_rate_limit=0, max_retries_server_error=0,
                             max_retries_timeout=0, max_retries_invalid_json=0)
    with pytest.raises(errors[index]):
        await provider._execute_with_retry(None, {})
    assert send.await_count == 1


@pytest.mark.parametrize("failure,error", [
    ((429, b"limited"), AnthropicRateLimitError),
    ((503, b"unavailable"), AnthropicServerError),
    (httpx.ReadTimeout("timeout"), AnthropicTimeoutError),
])
async def test_anthropic_retries_and_preserves_exhausted_error(monkeypatch, failure, error):
    success = (200, b'{"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}')
    send = AsyncMock(side_effect=[failure, success])
    monkeypatch.setattr("operator_core.provider._retry.post_bounded_json", send)
    provider = AnthropicProvider(api_key="test")
    provider._backoff = AsyncMock()
    assert (await provider._execute_with_retry(None, {})).content == "ok"
    assert send.await_count == 2
    assert send.await_args.args[1].endswith("/v1/messages")

    send.side_effect = [failure]
    provider.max_retries_rate_limit = provider.max_retries_server_error = provider.max_retries_timeout = 0
    with pytest.raises(error):
        await provider._execute_with_retry(None, {})
