"""Shared bounded request and retry handling for provider adapters."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx

from . import CompletionResult
from ._http import api_endpoint, post_bounded_json


def _error_message(body: bytes) -> str:
    """Return the message inside a JSON error body, or the body itself."""
    text = body.decode("utf-8", errors="replace")
    try:
        error = json.loads(text)["error"]
        message = error["message"] if isinstance(error, dict) else error
    except (ValueError, KeyError, TypeError, RecursionError):
        return text
    return message if isinstance(message, str) and message else text


class ProviderRetry:
    """Retry transport failures while adapters supply endpoint and error types."""

    _resource = "chat/completions"

    def _endpoint(self) -> str:
        return api_endpoint(self.base_url, self._resource)

    def _invalid_json_message(self, exc: Exception) -> str:
        return f"Invalid JSON response: {exc}"

    async def _execute_with_retry(
        self, client: httpx.AsyncClient, payload: dict[str, Any]
    ) -> CompletionResult:
        """Execute request with retry logic for various error types."""
        rate_limit_retries = 0
        server_error_retries = 0
        timeout_retries = 0
        invalid_json_retries = 0

        while True:
            start_time = time.perf_counter()

            try:
                status_code, body = await post_bounded_json(
                    client, self._endpoint(), payload, total_timeout=self.timeout
                )
                latency_ms = int((time.perf_counter() - start_time) * 1000)

                # Check for rate limit
                if status_code == 429:
                    if rate_limit_retries < self.max_retries_rate_limit:
                        rate_limit_retries += 1
                        await self._backoff(rate_limit_retries)
                        continue
                    raise self._rate_limit_error(
                        f"Rate limit exceeded after {rate_limit_retries} retries",
                        status_code=status_code,
                    )

                # Check for server errors
                if 500 <= status_code < 600:
                    if server_error_retries < self.max_retries_server_error:
                        server_error_retries += 1
                        await self._backoff(server_error_retries)
                        continue
                    raise self._server_error(
                        f"Server error {status_code} after {server_error_retries} retries",
                        status_code=status_code,
                    )

                # Check for other errors
                if status_code != 200:
                    raise self._http_error(
                        f"HTTP {status_code}: {_error_message(body)}",
                        status_code=status_code,
                    )

                # Parse response
                try:
                    data = json.loads(body)
                except (ValueError, RecursionError) as e:
                    if invalid_json_retries < self.max_retries_invalid_json:
                        invalid_json_retries += 1
                        continue
                    raise self._invalid_json_error(self._invalid_json_message(e)) from e

                return self._parse_response(data, latency_ms)

            except httpx.TimeoutException as e:
                if timeout_retries < self.max_retries_timeout:
                    timeout_retries += 1
                    continue
                raise self._timeout_error(f"Request timed out after {timeout_retries} retries") from e

    async def _backoff(self, retry_count: int) -> None:
        """Exponential backoff capped at 30 seconds."""
        delay = min(2**retry_count + 0.1, 30)  # Cap at 30 seconds
        await asyncio.sleep(delay)


