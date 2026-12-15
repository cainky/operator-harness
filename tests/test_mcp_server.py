"""Tests for MCP server: auth, rate limiting, and tool dispatch."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from operator_core.chat.runtime import AskResult, ChatRuntime
from operator_core.mcp.server import MCPServer, _TokenBucket


def _make_runtime_mock() -> ChatRuntime:
    """Create a mock ChatRuntime for testing."""
    runtime = MagicMock(spec=ChatRuntime)
    runtime.ask = AsyncMock(
        return_value=AskResult(
            text="Hello from mock",
            session_id="test-session",
            model="test-model",
            provider="ollama",
            prompt_tokens=10,
            completion_tokens=5,
            latency_ms=50,
        )
    )
    runtime.reset_session = AsyncMock(return_value=True)
    runtime.get_status = MagicMock(return_value={
        "default_provider": "ollama/test",
        "active_sessions": 0,
        "providers": {},
    })
    return runtime


@pytest.fixture
def mcp_server():
    """Create an MCPServer with mock runtime and bearer auth."""
    runtime = _make_runtime_mock()
    return MCPServer(
        runtime=runtime,
        bearer_token="test-token-123",
        rate_limit_rps=10.0,
        rate_limit_burst=5,
    )


@pytest.fixture
def mcp_server_no_auth():
    """Create an MCPServer without auth."""
    runtime = _make_runtime_mock()
    return MCPServer(runtime=runtime, bearer_token=None)


@pytest.fixture
def app(mcp_server):
    """Create the Starlette test app."""
    return mcp_server.create_app()


@pytest.fixture
def app_no_auth(mcp_server_no_auth):
    return mcp_server_no_auth.create_app()


class TestAuth:
    """Must-have test: authentication enforcement."""

    async def test_no_token_returns_401(self, app):
        """Request without bearer token should get 401."""
        from starlette.testclient import TestClient

        client = TestClient(app)
        response = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert response.status_code == 401

    async def test_wrong_token_returns_401(self, app):
        """Request with wrong bearer token should get 401."""
        from starlette.testclient import TestClient

        client = TestClient(app)
        response = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert response.status_code == 401

    async def test_correct_token_returns_200(self, app):
        """Request with correct bearer token should succeed."""
        from starlette.testclient import TestClient

        client = TestClient(app)
        response = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Authorization": "Bearer test-token-123"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["jsonrpc"] == "2.0"
        assert data["id"] == 1

    async def test_invalid_tokens_are_rate_limited_by_client_ip(self):
        from starlette.testclient import TestClient

        server = MCPServer(
            runtime=_make_runtime_mock(),
            bearer_token="test-token-123",
            rate_limit_rps=0.0,
            rate_limit_burst=1,
        )
        client = TestClient(server.create_app())
        payload = {"jsonrpc": "2.0", "id": 1, "method": "ping"}

        first = client.post(
            "/mcp", json=payload, headers={"Authorization": "Bearer wrong"}
        )
        second = client.post(
            "/mcp", json=payload, headers={"Authorization": "Bearer also-wrong"}
        )

        assert first.status_code == 401
        assert second.status_code == 429

    async def test_no_auth_mode_allows_all(self, app_no_auth):
        """Server with no bearer token set should allow all requests."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert response.status_code == 200


class TestRateLimiting:
    """Must-have test: rate limiting enforcement."""

    def test_token_bucket_allows_within_burst(self):
        """Requests within burst should be allowed."""
        bucket = _TokenBucket(capacity=3.0, refill_rate=1.0)
        assert bucket.allow() is True
        assert bucket.allow() is True
        assert bucket.allow() is True

    def test_token_bucket_rejects_over_burst(self):
        """Requests over burst should be rejected."""
        bucket = _TokenBucket(capacity=2.0, refill_rate=0.0)  # No refill
        assert bucket.allow() is True
        assert bucket.allow() is True
        assert bucket.allow() is False

    def test_client_bucket_storage_is_bounded(self):
        from operator_core.mcp.server import _RateLimiterPool

        pool = _RateLimiterPool(rps=1.0, burst=1, max_buckets=2)
        assert pool.allow("client-a") is True
        assert pool.allow("client-b") is True
        assert pool.allow("client-a") is False  # Refresh A's LRU position.
        assert pool.allow("client-c") is True

        assert len(pool._buckets) == 2
        assert list(pool._buckets) == ["client-a", "client-c"]

    @pytest.mark.parametrize("rate", [float("inf"), float("nan"), -1.0])
    def test_invalid_refill_rates_are_rejected(self, rate):
        with pytest.raises(ValueError, match="rate_limit_rps"):
            MCPServer(runtime=_make_runtime_mock(), rate_limit_rps=rate)

    @pytest.mark.parametrize("burst", [0, -1, 1.5, True])
    def test_invalid_bursts_are_rejected(self, burst):
        with pytest.raises(ValueError, match="rate_limit_burst"):
            MCPServer(runtime=_make_runtime_mock(), rate_limit_burst=burst)

    async def test_burst_over_limit_returns_429(self):
        """Bursting over the rate limit should return 429."""
        from starlette.testclient import TestClient

        runtime = _make_runtime_mock()
        server = MCPServer(
            runtime=runtime,
            bearer_token=None,
            rate_limit_rps=0.0,  # No refill
            rate_limit_burst=2,
        )
        client = TestClient(server.create_app())

        payload = {"jsonrpc": "2.0", "id": 1, "method": "ping"}

        # First 2 should succeed
        r1 = client.post("/mcp", json=payload)
        r2 = client.post("/mcp", json=payload)
        assert r1.status_code == 200
        assert r2.status_code == 200

        # Third should be rate limited
        r3 = client.post("/mcp", json=payload)
        assert r3.status_code == 429


class TestMCPProtocol:
    """Test MCP JSON-RPC protocol handling."""

    async def test_initialize(self, app_no_auth):
        """Initialize should return server info."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "clientInfo": {"name": "test", "version": "1.0"},
                },
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["result"]["protocolVersion"] == "2025-03-26"
        assert data["result"]["serverInfo"]["name"] == "operator-mcp"
        assert "tools" in data["result"]["capabilities"]

    async def test_tools_list(self, app_no_auth):
        """tools/list should return all tool schemas."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )
        assert response.status_code == 200
        data = response.json()
        tools = data["result"]["tools"]
        tool_names = {t["name"] for t in tools}
        assert "ask_model" in tool_names
        assert "chat_reset" in tool_names
        assert "model_status" in tool_names

    async def test_unknown_method(self, app_no_auth):
        """Unknown method should return method-not-found error."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 3, "method": "nonexistent/method"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "error" in data
        assert data["error"]["code"] == -32601

    async def test_invalid_json(self, app_no_auth):
        """Invalid JSON should return parse error."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            content=b"not json",
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "error" in data
        assert data["error"]["code"] == -32700

    async def test_notification_returns_204(self, app_no_auth):
        """JSON-RPC notification (no id) should return 204."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert response.status_code == 204


class TestToolCalls:
    """Test tool call dispatch."""

    async def test_ask_model(self, app_no_auth, mcp_server_no_auth):
        """ask_model should call runtime.ask and return text."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "ask_model",
                    "arguments": {"prompt": "hello"},
                },
            },
        )
        assert response.status_code == 200
        data = response.json()
        result = data["result"]
        assert result["content"][0]["type"] == "text"
        assert result["content"][0]["text"] == "Hello from mock"

        # Verify runtime.ask was called
        mcp_server_no_auth.runtime.ask.assert_called_once()

    async def test_chat_reset(self, app_no_auth, mcp_server_no_auth):
        """chat_reset should call runtime.reset_session."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "chat_reset",
                    "arguments": {"session_id": "my-session"},
                },
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "reset" in data["result"]["content"][0]["text"].lower()

    async def test_model_status(self, app_no_auth):
        """model_status should return status dict."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "model_status",
                    "arguments": {},
                },
            },
        )
        assert response.status_code == 200
        data = response.json()
        status_text = data["result"]["content"][0]["text"]
        status = json.loads(status_text)
        assert "default_provider" in status
        assert "active_sessions" in status

    async def test_unknown_tool(self, app_no_auth):
        """Unknown tool should return error."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "nonexistent_tool",
                    "arguments": {},
                },
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "error" in data
        assert data["error"]["code"] == -32602


class TestContentLengthSafety:
    """P0.4: Malformed Content-Length must not crash the server."""

    async def test_malformed_content_length_returns_400(self, app_no_auth):
        """Non-integer Content-Length should return 400, not 500."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            content=b'{"jsonrpc":"2.0","id":1,"method":"ping"}',
            headers={
                "content-type": "application/json",
                "content-length": "lol",
            },
        )
        assert response.status_code == 400

    async def test_negative_content_length_returns_400(self, app_no_auth):
        """Negative Content-Length should return 400."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            content=b'{"jsonrpc":"2.0","id":1,"method":"ping"}',
            headers={
                "content-type": "application/json",
                "content-length": "-5",
            },
        )
        assert response.status_code == 400

    async def test_oversized_content_length_returns_413(self, app_no_auth):
        """Content-Length exceeding max should return 413."""
        from starlette.testclient import TestClient

        # Server default is 1MB
        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            content=b'{"jsonrpc":"2.0","id":1,"method":"ping"}',
            headers={
                "content-type": "application/json",
                "content-length": "999999999",
            },
        )
        assert response.status_code == 413


class TestJsonRpcEnvelopeValidation:
    """Non-dict JSON payloads must not crash the server."""

    async def test_array_payload_returns_error(self, app_no_auth):
        """JSON array should return invalid-request error, not 500."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            content=b'[1, 2, 3]',
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "error" in data
        assert data["error"]["code"] == -32600

    async def test_string_payload_returns_error(self, app_no_auth):
        """JSON string should return invalid-request error."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            content=b'"just a string"',
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "error" in data
        assert data["error"]["code"] == -32600

    async def test_integer_payload_returns_error(self, app_no_auth):
        """JSON integer should return invalid-request error."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            content=b'42',
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "error" in data
        assert data["error"]["code"] == -32600


class TestHealthEndpoint:
    """Test health check endpoint."""

    async def test_health_returns_ok(self, app_no_auth):
        """Health endpoint should return 200 with ok status."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
