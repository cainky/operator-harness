"""MCP HTTP server with bearer auth and per-client rate limiting.

Implements MCP streamable-http transport (JSON-RPC over HTTP POST).
Exposes chat tools (if runtime provided) and/or sandbox tools (if sandbox provided).
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import logging
import math
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from operator_core._async_cleanup import await_cleanup
from operator_core._json_values import validate_json_values
from operator_core.version import CORE_API_VERSION, PACKAGE_VERSION

from .tools import TOOL_HANDLERS, TOOL_SCHEMAS

if TYPE_CHECKING:
    from operator_core.chat.runtime import ChatRuntime
    from operator_core.mcp.sandbox import SandboxManager

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2025-03-26"

# Stale bucket cleanup: evict after 10 minutes of inactivity
_BUCKET_TTL_S = 600.0
_MAX_CONCURRENT_REQUESTS = 64
_REQUEST_BODY_TIMEOUT_S = 30.0
_MAX_JSON_STRUCTURAL_CHARS = 20_000
_MAX_JSON_NESTING = 128


def _check_json_complexity(body: str) -> None:
    """Bound JSON structure before ``json.loads`` allocates Python objects.

    A 1 MiB JSON body can encode hundreds of thousands of scalar values. Their
    Python object/list overhead can be much larger than the wire representation,
    and concurrent tools may retain parsed arguments while awaiting I/O. Count
    JSON punctuation outside strings and cap container nesting before decoding.
    """
    structural = 0
    depth = 0
    in_string = escaped = False
    for char in body:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{}[],:":
            structural += 1
            if structural > _MAX_JSON_STRUCTURAL_CHARS:
                raise ValueError("JSON structure exceeds limit")
            if char in "{[":
                depth += 1
                if depth > _MAX_JSON_NESTING:
                    raise ValueError("JSON nesting exceeds limit")
            elif char in "}]":
                depth -= 1


class _ConcurrencyLimitMiddleware:
    """Reject excess HTTP requests before reading their bodies or dispatching tools."""

    def __init__(self, app, limit: int, body_timeout_s: float) -> None:
        self.app = app
        self.limit = limit
        self.body_timeout_s = body_timeout_s
        self.active = 0
        self._lock = threading.Lock()

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        with self._lock:
            if self.active >= self.limit:
                admitted = False
            else:
                self.active += 1
                admitted = True
        if not admitted:
            response = JSONResponse(
                {"error": "Server is busy"},
                status_code=503,
                headers={"Retry-After": "1"},
            )
            await response(scope, receive, send)
            return

        body_deadline = time.monotonic() + self.body_timeout_s
        body_complete = False

        async def receive_with_body_deadline():
            nonlocal body_complete
            if body_complete:
                return await receive()
            remaining = body_deadline - time.monotonic()
            if remaining <= 0:
                message = None
            else:
                try:
                    message = await asyncio.wait_for(receive(), timeout=remaining)
                except TimeoutError:
                    message = None
            if message is None:
                body_complete = True
                scope["operator.request_body_timed_out"] = True
                return {"type": "http.request", "body": b"", "more_body": False}
            if message["type"] == "http.request" and not message.get("more_body", False):
                body_complete = True
            return message

        try:
            await self.app(scope, receive_with_body_deadline, send)
        finally:
            with self._lock:
                self.active -= 1


# ---------------------------------------------------------------------------
# Rate limiter (in-memory token bucket, keyed per client)
# ---------------------------------------------------------------------------


@dataclass
class _TokenBucket:
    """Simple token-bucket rate limiter."""

    capacity: float
    refill_rate: float  # tokens per second
    tokens: float = 0.0
    last_refill: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self.tokens = self.capacity

    def allow(self) -> bool:
        """Check if a request is allowed and consume a token."""
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


class _RateLimiterPool:
    """Per-client rate limiter pool with automatic cleanup."""

    def __init__(self, rps: float, burst: int, max_buckets: int = 4096) -> None:
        if max_buckets < 1:
            raise ValueError("max_buckets must be positive")
        self._rps = rps
        self._burst = burst
        self._max_buckets = max_buckets
        self._buckets: OrderedDict[str, _TokenBucket] = OrderedDict()
        self._last_cleanup = time.monotonic()

    def allow(self, client_key: str) -> bool:
        """Check rate limit for a specific client."""
        self._maybe_cleanup()

        bucket = self._buckets.get(client_key)
        if bucket is None:
            if len(self._buckets) >= self._max_buckets:
                self._buckets.popitem(last=False)
            bucket = _TokenBucket(
                capacity=float(self._burst),
                refill_rate=self._rps,
            )
            self._buckets[client_key] = bucket
        else:
            self._buckets.move_to_end(client_key)
        return bucket.allow()

    def _maybe_cleanup(self) -> None:
        """Evict stale buckets periodically."""
        now = time.monotonic()
        if now - self._last_cleanup < 60.0:
            return
        self._last_cleanup = now
        stale = [
            k
            for k, b in self._buckets.items()
            if (now - b.last_refill) > _BUCKET_TTL_S
        ]
        for k in stale:
            del self._buckets[k]


def _host_name(host_header: str) -> str:
    """Return a syntactically valid Host authority's name, without its port.

    Invalid authorities return an empty string so they cannot match an allowlist.
    Bracketed literals must be IPv6 and any port must be decimal and in range.
    """
    h = host_header.strip().lower()
    if h.startswith("["):
        end = h.find("]")
        if end == -1:
            return ""
        try:
            address = ipaddress.IPv6Address(h[1:end])
        except ipaddress.AddressValueError:
            return ""
        suffix = h[end + 1 :]
        if suffix and not _valid_host_port(suffix):
            return ""
        return address.compressed
    if ":" in h:
        if h.count(":") != 1:
            # IPv6 literals in an HTTP Host authority must be bracketed.
            return ""
        h, raw_port = h.rsplit(":", 1)
        if not _valid_port(raw_port):
            return ""
    if not h or any(not (c.isascii() and (c.isalnum() or c in ".-")) for c in h):
        return ""
    if any(not label or len(label) > 63 for label in h.rstrip(".").split(".")):
        return ""
    return h


def _valid_host_port(suffix: str) -> bool:
    if not suffix.startswith(":"):
        return False
    return _valid_port(suffix[1:])


def _valid_port(raw_port: str) -> bool:
    return (
        bool(raw_port)
        and len(raw_port) <= 5
        and raw_port.isascii()
        and raw_port.isdecimal()
        and 0 <= int(raw_port) <= 65535
    )


LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------


class MCPServer:
    """MCP server with optional ChatRuntime and/or SandboxManager.

    Handles JSON-RPC requests at /mcp:
    - initialize
    - tools/list
    - tools/call
    - ping

    At least one of runtime or sandbox must be provided.
    """

    def __init__(
        self,
        runtime: ChatRuntime | None = None,
        sandbox: SandboxManager | None = None,
        bearer_token: str | None = None,
        rate_limit_rps: float = 10.0,
        rate_limit_burst: int = 20,
        max_request_bytes: int = 1_000_000,  # 1 MB
        max_concurrent_requests: int = _MAX_CONCURRENT_REQUESTS,
        request_body_timeout_s: float = _REQUEST_BODY_TIMEOUT_S,
        allowed_hosts: frozenset[str] | set[str] | None = None,
        allowed_origins: frozenset[str] | set[str] = frozenset(),
    ) -> None:
        if runtime is None and sandbox is None:
            raise ValueError("At least one of runtime or sandbox must be provided")
        if (
            isinstance(rate_limit_rps, bool)
            or not isinstance(rate_limit_rps, (int, float))
            or not math.isfinite(rate_limit_rps)
            or rate_limit_rps < 0
        ):
            raise ValueError("rate_limit_rps must be a finite non-negative number")
        if isinstance(rate_limit_burst, bool) or not isinstance(rate_limit_burst, int) or rate_limit_burst < 1:
            raise ValueError("rate_limit_burst must be a positive integer")
        if isinstance(max_request_bytes, bool) or not isinstance(max_request_bytes, int) or max_request_bytes < 1:
            raise ValueError("max_request_bytes must be a positive integer")
        if isinstance(max_concurrent_requests, bool) or not isinstance(max_concurrent_requests, int) or max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be a positive integer")
        if (
            isinstance(request_body_timeout_s, bool)
            or not isinstance(request_body_timeout_s, (int, float))
            or not math.isfinite(request_body_timeout_s)
            or request_body_timeout_s <= 0
        ):
            raise ValueError("request_body_timeout_s must be a finite positive number")

        if bearer_token is not None and not bearer_token.strip():
            # An empty token would silently disable auth.
            raise ValueError("bearer_token must be non-empty (or None to disable auth)")

        self.runtime = runtime
        self.sandbox = sandbox
        self.bearer_token = bearer_token
        # Authenticated calls are limited by both source IP and token prefix;
        # unauthenticated calls use the IP bucket. The IP bucket also throttles
        # failed bearer-token attempts before credential comparison.
        self._ip_rate_limiter = _RateLimiterPool(
            rps=rate_limit_rps,
            burst=rate_limit_burst,
        )
        self._token_rate_limiter = _RateLimiterPool(
            rps=rate_limit_rps,
            burst=rate_limit_burst,
            max_buckets=16,
        )
        self._max_request_bytes = max_request_bytes
        self._max_concurrent_requests = max_concurrent_requests
        self._request_body_timeout_s = request_body_timeout_s
        # Browser defences. A web page can POST to a local server (a text/plain body
        # needs no CORS preflight) and, via DNS rebinding, under a foreign Host name.
        # None = no Host check (only safe when a bearer token is required).
        self._allowed_hosts = (
            None if allowed_hosts is None else frozenset(h.lower() for h in allowed_hosts)
        )
        self._allowed_origins = frozenset(o.rstrip("/").lower() for o in allowed_origins)

        # Build merged tool schemas and handler routing
        self._tool_schemas: list[dict] = []
        self._chat_handlers: dict = {}
        self._sandbox_handlers: dict = {}

        if runtime is not None:
            self._tool_schemas.extend(TOOL_SCHEMAS)
            self._chat_handlers = TOOL_HANDLERS

        if sandbox is not None:
            from operator_core.mcp.sandbox import (
                SANDBOX_TOOL_HANDLERS,
                SANDBOX_TOOL_SCHEMAS,
            )

            self._tool_schemas.extend(SANDBOX_TOOL_SCHEMAS)
            self._sandbox_handlers = SANDBOX_TOOL_HANDLERS

    def create_app(self) -> Starlette:
        """Create the Starlette ASGI application."""
        routes = [
            Route("/mcp", self._handle_mcp, methods=["POST"]),
            Route("/health", self._handle_health, methods=["GET"]),
        ]

        @asynccontextmanager
        async def lifespan(_app):
            try:
                yield
            finally:
                cleanup_error = None
                cancelled = False
                if self.sandbox is not None:
                    cleanup_result, exc, was_cancelled = await await_cleanup(
                        asyncio.to_thread(self.sandbox.close)
                    )
                    cancelled |= was_cancelled
                    if exc is not None:
                        cleanup_error = RuntimeError(
                            "MCP shutdown sandbox cleanup raised "
                            f"{type(exc).__name__}"
                        )
                    elif exc is None and cleanup_result is not True:
                        cleanup_error = RuntimeError(
                            "MCP shutdown could not confirm sandbox container removal"
                        )

                if self.runtime is not None:
                    _, exc, was_cancelled = await await_cleanup(self.runtime.close())
                    cancelled |= was_cancelled
                    if exc is not None:
                        if cleanup_error is None:
                            cleanup_error = RuntimeError(
                                f"MCP shutdown runtime cleanup raised {type(exc).__name__}"
                            )

                if cancelled:
                    raise asyncio.CancelledError
                if cleanup_error is not None:
                    raise cleanup_error

        return _ConcurrencyLimitMiddleware(
            Starlette(routes=routes, lifespan=lifespan),
            self._max_concurrent_requests,
            self._request_body_timeout_s,
        )

    async def _handle_health(self, request: Request) -> JSONResponse:
        """Simple health check endpoint."""
        return JSONResponse({"status": "ok"})

    async def _handle_mcp(self, request: Request) -> Response:
        """Handle MCP JSON-RPC POST requests."""
        # Throttle all traffic by source IP, including browser denials and bad
        # credentials, before doing parsing or credential comparison.
        client_ip = request.client.host if request.client else "_unknown"
        if not self._ip_rate_limiter.allow(client_ip):
            return JSONResponse(
                {"error": "Rate limit exceeded"},
                status_code=429,
            )

        # --- Browser checks (before auth: a page must not even probe tokens) ---
        origin = request.headers.get("origin")
        if origin is not None and origin.rstrip("/").lower() not in self._allowed_origins:
            return JSONResponse({"error": "Origin not allowed"}, status_code=403)
        if self._allowed_hosts is not None:
            if _host_name(request.headers.get("host", "")) not in self._allowed_hosts:
                return JSONResponse({"error": "Host not allowed"}, status_code=403)
        media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if media_type != "application/json":
            return JSONResponse(
                {"error": "Content-Type must be application/json"}, status_code=415
            )

        # --- Auth check ---
        if self.bearer_token is not None:
            auth_header = request.headers.get("authorization", "")
            if not auth_header.startswith("Bearer "):
                return JSONResponse(
                    {"error": "Missing bearer token"},
                    status_code=401,
                )
            token = auth_header[7:]
            if not hmac.compare_digest(token.encode(), self.bearer_token.encode()):
                return JSONResponse(
                    {"error": "Invalid bearer token"},
                    status_code=401,
                )
            client_key = f"token:{token[:16]}"  # Truncated token as bucket key
        else:
            # No auth — key by client IP
            client_key = None

        # --- Rate limit (per client) ---
        if client_key is not None and not self._token_rate_limiter.allow(client_key):
            return JSONResponse(
                {"error": "Rate limit exceeded"},
                status_code=429,
            )

        # --- Content-Length safety ---
        content_length_raw = request.headers.get("content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw)
            except (ValueError, OverflowError):
                return JSONResponse(
                    {"error": "Invalid Content-Length"},
                    status_code=400,
                )
            if content_length < 0:
                return JSONResponse(
                    {"error": "Invalid Content-Length"},
                    status_code=400,
                )
            if content_length > self._max_request_bytes:
                return JSONResponse(
                    {"error": "Request too large"},
                    status_code=413,
                )

        # --- Parse JSON-RPC ---
        try:
            # Stream the body so an oversized chunked request is cut off early.
            chunks: list[bytes] = []
            received = 0
            async for chunk in request.stream():
                received += len(chunk)
                if received > self._max_request_bytes:
                    return JSONResponse(
                        {"error": "Request too large"}, status_code=413
                    )
                chunks.append(chunk)
            if request.scope.get("operator.request_body_timed_out"):
                return JSONResponse({"error": "Request body timed out"}, status_code=408)
            body = b"".join(chunks).decode("utf-8")
            _check_json_complexity(body)
            data = json.loads(body)
            validate_json_values(data)
        except (ValueError, RecursionError) as exc:
            return self._jsonrpc_error(
                None, -32700, f"Parse error: {type(exc).__name__}"
            )

        # --- Validate JSON-RPC envelope is a dict ---
        if not isinstance(data, dict):
            return self._jsonrpc_error(
                None, -32600, "Invalid request: expected JSON object"
            )

        # --- Route to handler ---
        method = data.get("method", "")
        req_id = data.get("id")
        # bool is an int subclass in Python, but not a JSON-RPC numeric ID.
        if isinstance(req_id, bool) or not isinstance(req_id, (str, int, float, type(None))):
            return self._jsonrpc_error(None, -32600, "Invalid request: invalid id")
        if data.get("jsonrpc") != "2.0" or not isinstance(method, str) or "method" not in data:
            return self._jsonrpc_error(None, -32600, "Invalid request: expected JSON-RPC 2.0 method")
        # A missing ID denotes a notification; an explicit null is a request.
        is_notification = "id" not in data
        params = data.get("params", {})
        if not isinstance(params, dict):
            if is_notification:
                return Response(status_code=204)
            return self._jsonrpc_error(
                req_id, -32602, "Invalid params: expected an object"
            )

        # JSON-RPC method names and string IDs are caller-controlled. Quote control
        # characters and truncate them so requests cannot forge or inflate logs.
        log_method = method[:128]
        log_req_id = req_id[:128] if isinstance(req_id, str) else req_id
        logger.info("MCP request: method=%r id=%r", log_method, log_req_id)

        if method == "initialize":
            response = self._handle_initialize(req_id, params)
        elif method == "ping":
            response = self._jsonrpc_result(req_id, {})
        elif method == "tools/list":
            response = self._handle_tools_list(req_id)
        elif method == "tools/call":
            response = await self._handle_tools_call(req_id, params)
        elif is_notification:
            # All notifications (including notifications/initialized): 204
            return Response(status_code=204)
        else:
            return self._jsonrpc_error(
                req_id, -32601, f"Method not found: {method[:128]!r}"
            )
        return Response(status_code=204) if is_notification else response

    def _handle_initialize(
        self, req_id: str | int | None, params: dict
    ) -> JSONResponse:
        """Handle MCP initialize request."""
        return self._jsonrpc_result(
            req_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {"listChanged": False},
                },
                "serverInfo": {
                    "name": "operator-mcp",
                    "version": PACKAGE_VERSION,
                    "coreApiVersion": CORE_API_VERSION,
                },
            },
        )

    def _handle_tools_list(self, req_id: str | int | None) -> JSONResponse:
        """Handle tools/list request."""
        return self._jsonrpc_result(req_id, {"tools": self._tool_schemas})

    async def _handle_tools_call(
        self, req_id: str | int | None, params: dict
    ) -> JSONResponse:
        """Handle tools/call request."""
        tool_name = params.get("name", "")
        arguments = params.get("arguments", {})
        if not isinstance(tool_name, str) or not isinstance(arguments, dict):
            return self._jsonrpc_error(
                req_id, -32602,
                "Invalid params: name must be a string and arguments an object",
            )

        # Route to sandbox or chat handler
        if tool_name in self._sandbox_handlers:
            handler = self._sandbox_handlers[tool_name]
            context = self.sandbox
        elif tool_name in self._chat_handlers:
            handler = self._chat_handlers[tool_name]
            context = self.runtime
        else:
            return self._jsonrpc_error(
                req_id, -32602, f"Unknown tool: {tool_name[:128]!r}"
            )

        try:
            result = await handler(context, arguments)
        except Exception as exc:
            logger.error(
                "Tool call failed: name=%s error_type=%s",
                tool_name,
                type(exc).__name__,
            )
            result = {
                "isError": True,
                # Keep internal exception details out of both logs and responses.
                "content": [{"type": "text", "text": f"Internal error: {type(exc).__name__}"}],
            }

        return self._jsonrpc_result(req_id, result)

    @staticmethod
    def _jsonrpc_result(
        req_id: str | int | None, result: dict
    ) -> JSONResponse:
        """Build a JSON-RPC success response."""
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": result,
            }
        )

    @staticmethod
    def _jsonrpc_error(
        req_id: str | int | None, code: int, message: str
    ) -> JSONResponse:
        """Build a JSON-RPC error response."""
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": code, "message": message},
            }
        )


__all__ = [
    "MCPServer",
]
