"""HTTP helpers for bounded reads from provider endpoints."""

from __future__ import annotations

import httpx

MAX_PROVIDER_RESPONSE_BYTES = 1 * 1024 * 1024
MAX_PROVIDER_ERROR_BYTES = 2_000


class ProviderResponseTooLargeError(Exception):
    """A provider returned a successful response larger than the configured cap."""


async def post_bounded_json(
    client: httpx.AsyncClient,
    path: str,
    payload: dict,
) -> tuple[int, bytes]:
    """POST JSON and cap the decoded response body before buffering it in memory.

    Successful responses are limited to 1 MiB by default. Error bodies are cut off
    at 2,000 bytes because callers only include a short excerpt in their exception.
    """
    async with client.stream("POST", path, json=payload) as response:
        status = response.status_code
        limit = (
            MAX_PROVIDER_RESPONSE_BYTES if status == 200 else MAX_PROVIDER_ERROR_BYTES
        )
        content_length = response.headers.get("content-length")
        if status == 200 and content_length:
            try:
                if int(content_length) > limit:
                    raise ProviderResponseTooLargeError(
                        f"Provider response exceeds {limit} bytes"
                    )
            except ValueError:
                pass

        body = bytearray()
        async for chunk in response.aiter_bytes():
            remaining = limit - len(body)
            if len(chunk) > remaining:
                body.extend(chunk[:remaining])
                if status == 200:
                    raise ProviderResponseTooLargeError(
                        f"Provider response exceeds {limit} bytes"
                    )
                break
            body.extend(chunk)
        return status, bytes(body)
