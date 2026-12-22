"""Ollama LLM provider using OpenAI-compatible API."""

from __future__ import annotations

import httpx

from ._http import trust_env_for
from ._openai_common import OpenAICompatibleAdapter


class OllamaError(Exception):
    """Base exception for Ollama errors."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class OllamaRateLimitError(OllamaError):
    """Rate limit exceeded."""

    pass


class OllamaServerError(OllamaError):
    """Server error (5xx)."""

    pass


class OllamaTimeoutError(OllamaError):
    """Request timeout."""

    pass


class OllamaInvalidJSONError(OllamaError):
    """Invalid JSON in response."""

    pass


class OllamaProvider(OpenAICompatibleAdapter):
    """Ollama provider using OpenAI-compatible /v1/chat/completions endpoint."""

    name = "ollama"
    _http_error = OllamaError
    _rate_limit_error = OllamaRateLimitError
    _server_error = OllamaServerError
    _timeout_error = OllamaTimeoutError
    _invalid_json_error = OllamaInvalidJSONError

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
        max_retries_rate_limit: int = 3,
        max_retries_server_error: int = 2,
        max_retries_timeout: int = 1,
        max_retries_invalid_json: int = 1,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries_rate_limit = max_retries_rate_limit
        self.max_retries_server_error = max_retries_server_error
        self.max_retries_timeout = max_retries_timeout
        self.max_retries_invalid_json = max_retries_invalid_json
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                trust_env=trust_env_for(self.base_url),
                timeout=httpx.Timeout(self.timeout),
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None



__all__ = [
    "OllamaError",
    "OllamaInvalidJSONError",
    "OllamaProvider",
    "OllamaRateLimitError",
    "OllamaServerError",
    "OllamaTimeoutError",
]
