"""MCP HTTP server with bearer auth and per-client rate limiting.

Implements MCP streamable-http transport (JSON-RPC over HTTP POST).
Exposes chat tools (if runtime provided) and/or sandbox tools (if sandbox provided).
"""

from __future__ import annotations

import hmac
import json
import logging
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from operator_core.version import CORE_API_VERSION, PACKAGE_VERSION

from .tools import TOOL_HANDLERS, TOOL_SCHEMAS

if TYPE_CHECKING:
    from operator_core.chat.runtime import ChatRuntime
    from operator_core.mcp.sandbox import SandboxManager

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2025-03-26"

# Stale bucket cleanup: evict after 10 minutes of inactivity
_BUCKET_TTL_S = 600.0


def _validate_json_values(data: object) -> None:
    """Reject values Python accepts but the UTF-8 JSON response cannot represent.

    Validate before dispatch: a bad request ID must never cause a tool to run
    successfully and then fail while serializing its response. Check arguments
    too so malformed strings/numbers cannot reach providers or filesystem tools.
    """
    pending = [data]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            value.encode("utf-8")  # rejects unpaired surrogate escapes
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Non-finite JSON number")
        elif isinstance(value, dict):
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)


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
    """Host header -> lowercase host name without port ("[::1]:8741" -> "::1")."""
    h = host_header.strip().lower()
    if h.startswith("["):
        end = h.find("]")
        return h[1:end] if end != -1 else h
    if h.count(":") == 1:
        h = h.split(":", 1)[0]
    return h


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
        return Starlette(routes=routes)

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
            data = json.loads(b"".join(chunks))
            _validate_json_values(data)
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
        params = data.get("params", {})
        if not isinstance(params, dict):
            return self._jsonrpc_error(
                req_id, -32602, "Invalid params: expected an object"
            )

        # JSON-RPC notifications have no id — don't send a response
        is_notification = "id" not in data

        # JSON-RPC method names and string IDs are caller-controlled. Quote control
        # characters and truncate them so requests cannot forge or inflate logs.
        log_method = method[:128]
        log_req_id = req_id[:128] if isinstance(req_id, str) else req_id
        logger.info("MCP request: method=%r id=%r", log_method, log_req_id)

        if method == "initialize":
            return self._handle_initialize(req_id, params)
        elif method == "ping":
            return self._jsonrpc_result(req_id, {})
        elif method == "tools/list":
            return self._handle_tools_list(req_id)
        elif method == "tools/call":
            return await self._handle_tools_call(req_id, params)
        elif is_notification:
            # All notifications (including notifications/initialized): 204
            return Response(status_code=204)
        else:
            return self._jsonrpc_error(
                req_id, -32601, f"Method not found: {method[:128]!r}"
            )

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
