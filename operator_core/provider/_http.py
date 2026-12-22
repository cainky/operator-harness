"""HTTP helpers for bounded reads from provider endpoints."""

from __future__ import annotations

import asyncio
import socket
from ipaddress import ip_address
from urllib.parse import urlsplit

import httpx

MAX_PROVIDER_RESPONSE_BYTES = 1 * 1024 * 1024
MAX_PROVIDER_ERROR_BYTES = 2_000


class ProviderResponseTooLargeError(Exception):
    """A provider returned a successful response larger than the configured cap."""


class ProviderContentEncodingError(Exception):
    """A provider returned compressed content that would bypass the raw byte cap."""


def api_endpoint(base_url: str, resource: str) -> str:
    """Append the API version once while preserving gateway path prefixes."""
    versioned = urlsplit(base_url).path.rstrip("/").endswith("/v1")
    return f"/{resource}" if versioned else f"/v1/{resource}"


async def post_bounded_json(
    client: httpx.AsyncClient,
    path: str,
    payload: dict,
    *,
    total_timeout: float,
) -> tuple[int, bytes]:
    """POST JSON and cap the decoded response body before buffering it in memory.

    Successful responses are limited to 1 MiB of raw bytes by default. Compression is
    refused so decompression cannot allocate an unbounded chunk before the cap applies.
    Error bodies are cut off at 2,000 bytes because callers only include a short excerpt.
    `total_timeout` limits the entire request and streamed response, including servers
    that send each chunk within HTTPX's per-read inactivity timeout.
    """
    try:
        async with asyncio.timeout(total_timeout):
            async with client.stream(
                "POST",
                path,
                json=payload,
                headers={"Accept-Encoding": "identity"},
                # Credentials such as Anthropic's x-api-key are custom headers;
                # HTTPX does not strip them on cross-origin redirects. Keep the
                # provider origin fixed even if a client was configured to follow.
                follow_redirects=False,
            ) as response:
                status = response.status_code
                limit = (
                    MAX_PROVIDER_RESPONSE_BYTES if status == 200 else MAX_PROVIDER_ERROR_BYTES
                )
                content_encoding = response.headers.get("content-encoding", "identity").strip().lower()
                if content_encoding not in ("", "identity"):
                    raise ProviderContentEncodingError(
                        "Compressed provider responses are not accepted"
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
                async for chunk in response.aiter_raw():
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
    except TimeoutError as exc:
        raise httpx.ReadTimeout(
            f"Provider request exceeded total timeout of {total_timeout} seconds"
        ) from exc


def trust_env_for(base_url: str) -> bool:
    """False for loopback URLs, so HTTP_PROXY cannot carry "local" prompts off the machine."""
    host = (urlsplit(base_url).hostname or "").rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        address = ip_address(host)
    except ValueError:
        try:
            # libc also accepts shortened, octal, hexadecimal and integer IPv4.
            address = ip_address(socket.inet_aton(host))
        except (OSError, UnicodeError):
            return True
    mapped = getattr(address, "ipv4_mapped", None)
    return not (address.is_loopback or (mapped is not None and mapped.is_loopback))
