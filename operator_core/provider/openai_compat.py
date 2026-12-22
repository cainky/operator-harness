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
from urllib.parse import urlsplit

import httpx

from ._http import trust_env_for
from ._openai_common import OpenAICompatibleAdapter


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


class OpenAICompatProvider(OpenAICompatibleAdapter):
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



__all__ = [
    "OpenAICompatError",
    "OpenAICompatInvalidJSONError",
    "OpenAICompatProvider",
    "OpenAICompatRateLimitError",
    "OpenAICompatServerError",
    "OpenAICompatTimeoutError",
]
