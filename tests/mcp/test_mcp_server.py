"""Tests for MCP server: auth, rate limiting, and tool dispatch."""

import asyncio
import json
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from operator_core.mcp.sandbox import SANDBOX_TOOL_SCHEMAS
from operator_core.mcp.server import MCPServer, _check_json_complexity, _TokenBucket


def test_mcp_serve_requires_sandbox_workspace(monkeypatch):
    from typer.testing import CliRunner

    from operator_core.cli import app

    started = []
    monkeypatch.setattr("uvicorn.run", lambda *_a, **_kw: started.append(True))
    result = CliRunner().invoke(app, ["mcp-serve"])
    assert result.exit_code == 1
    assert "--sandbox-workspace is required" in result.output
    assert started == []


@pytest.mark.parametrize(
    "option",
    [
        ["--model", "ollama/model"],
        ["--base-url", "http://localhost:1"],
        ["--api-key", "k"],
        ["--allow-model", "ollama/model"],
        ["--provider-token-limit", "5000"],
        ["--max-context-messages", "4"],
        ["--log-prompts"],
    ],
)
def test_mcp_serve_rejects_removed_chat_options(monkeypatch, tmp_path, option):
    from typer.testing import CliRunner

    from operator_core.cli import app

    started = []
    monkeypatch.setattr("uvicorn.run", lambda *_a, **_kw: started.append(True))
    result = CliRunner().invoke(
        app, ["mcp-serve", "--sandbox-workspace", str(tmp_path), *option]
    )
    assert result.exit_code != 0
    assert started == []


def test_mcp_serve_help_lists_only_server_and_sandbox_options():
    from click import unstyle
    from typer.testing import CliRunner

    from operator_core.cli import app

    result = CliRunner().invoke(app, ["mcp-serve", "--help"])
    assert result.exit_code == 0
    output = unstyle(result.output)
    assert "--sandbox-workspace" in output
    for removed in ("--model", "--allow-model", "--provider-token-limit", "--log-prompts"):
        assert removed not in output


def _make_sandbox_mock():
    """Create a mock SandboxManager whose shutdown cleanup succeeds."""
    sandbox = MagicMock()
    sandbox.close.return_value = True
    return sandbox


@pytest.fixture
def mcp_server():
    """Create an MCPServer with a mock sandbox and bearer auth."""
    return MCPServer(
        sandbox=_make_sandbox_mock(),
        bearer_token="test-token-123",
        rate_limit_rps=10.0,
        rate_limit_burst=5,
    )


@pytest.fixture
def mcp_server_no_auth():
    """Create an MCPServer without auth."""
    return MCPServer(sandbox=_make_sandbox_mock(), bearer_token=None)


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


class TestMCPServerShutdown:
    async def test_self_cancelled_cleanup_is_reported_as_failure(self):
        sandbox = _make_sandbox_mock()
        sandbox.close.side_effect = asyncio.CancelledError
        app = MCPServer(sandbox=sandbox).create_app()
        starlette_app = app.app
        lifespan = starlette_app.router.lifespan_context(starlette_app)
        await lifespan.__aenter__()
        with pytest.raises(RuntimeError, match="sandbox cleanup raised CancelledError"):
            await lifespan.__aexit__(None, None, None)
        sandbox.close.assert_called_once_with()

    def test_app_lifespan_closes_sandbox(self):
        from starlette.testclient import TestClient

        sandbox = _make_sandbox_mock()
        app = MCPServer(sandbox=sandbox).create_app()

        with TestClient(app):
            pass

        sandbox.close.assert_called_once_with()

    @pytest.mark.parametrize("cleanup_result", [False, None, 1, "yes"])
    def test_app_lifespan_reports_sandbox_cleanup_failure(self, cleanup_result):
        from starlette.testclient import TestClient

        sandbox = MagicMock()
        sandbox.close.return_value = cleanup_result
        app = MCPServer(sandbox=sandbox).create_app()

        with pytest.raises(RuntimeError, match="could not confirm sandbox container removal"):
            with TestClient(app):
                pass

        sandbox.close.assert_called_once_with()

    async def test_app_lifespan_finishes_cleanup_when_cancelled(self):
        sandbox = MagicMock()
        started = threading.Event()
        release = threading.Event()
        cleanup_finished = threading.Event()

        def blocking_close():
            started.set()
            release.wait(timeout=5)
            cleanup_finished.set()
            return True

        sandbox.close.side_effect = blocking_close
        app = MCPServer(sandbox=sandbox).create_app()
        starlette_app = app.app
        lifespan = starlette_app.router.lifespan_context(starlette_app)
        await lifespan.__aenter__()
        shutdown = asyncio.create_task(lifespan.__aexit__(None, None, None))

        assert await asyncio.to_thread(started.wait, 1)
        shutdown.cancel()
        await asyncio.sleep(0)
        assert not shutdown.done()
        shutdown.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await shutdown

        assert cleanup_finished.is_set()

    async def test_invalid_tokens_are_rate_limited_by_client_ip(self):
        from starlette.testclient import TestClient

        server = MCPServer(
            sandbox=_make_sandbox_mock(),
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
            MCPServer(sandbox=_make_sandbox_mock(), rate_limit_rps=rate)

    @pytest.mark.parametrize("burst", [0, -1, 1.5, True])
    def test_invalid_bursts_are_rejected(self, burst):
        with pytest.raises(ValueError, match="rate_limit_burst"):
            MCPServer(sandbox=_make_sandbox_mock(), rate_limit_burst=burst)

    @pytest.mark.parametrize("limit", [0, -1, 1.5, True])
    def test_invalid_request_size_limits_are_rejected(self, limit):
        with pytest.raises(ValueError, match="max_request_bytes"):
            MCPServer(sandbox=_make_sandbox_mock(), max_request_bytes=limit)

    async def test_burst_over_limit_returns_429(self):
        """Bursting over the rate limit should return 429."""
        from starlette.testclient import TestClient

        server = MCPServer(
            sandbox=_make_sandbox_mock(),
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

    @pytest.mark.parametrize("limit", [0, -1, 1.5, True])
    def test_invalid_concurrency_limits_are_rejected(self, limit):
        with pytest.raises(ValueError, match="max_concurrent_requests"):
            MCPServer(sandbox=_make_sandbox_mock(), max_concurrent_requests=limit)

    @pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
    def test_invalid_request_body_timeouts_are_rejected(self, timeout):
        with pytest.raises(ValueError, match="request_body_timeout_s"):
            MCPServer(sandbox=_make_sandbox_mock(), request_body_timeout_s=timeout)

    async def test_concurrency_limit_rejects_before_tool_dispatch(self):
        import httpx

        server = MCPServer(
            sandbox=_make_sandbox_mock(),
            rate_limit_rps=10.0,
            rate_limit_burst=5,
            max_concurrent_requests=1,
        )
        entered = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def blocked_handler(_sandbox, _arguments):
            nonlocal calls
            calls += 1
            entered.set()
            await release.wait()
            return {"content": [{"type": "text", "text": "done"}]}

        server._sandbox_handlers = {"blocked": blocked_handler}
        transport = httpx.ASGITransport(app=server.create_app())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "blocked", "arguments": {}},
            }
            first_task = asyncio.create_task(client.post("/mcp", json=payload))
            await asyncio.wait_for(entered.wait(), timeout=1)
            rejected = await client.post("/mcp", json={**payload, "id": 2})
            assert rejected.status_code == 503
            assert rejected.headers["retry-after"] == "1"
            assert calls == 1
            release.set()
            first = await first_task

        assert first.status_code == 200

    async def test_stalled_request_body_times_out_and_releases_concurrency_slot(self):
        server = MCPServer(
            sandbox=_make_sandbox_mock(),
            max_concurrent_requests=1,
            request_body_timeout_s=0.01,
        )
        app = server.create_app()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/mcp",
            "raw_path": b"/mcp",
            "query_string": b"",
            "headers": [
                (b"host", b"127.0.0.1"),
                (b"content-type", b"application/json"),
            ],
            "client": ("127.0.0.1", 1234),
            "server": ("127.0.0.1", 8741),
        }
        receive_calls = 0
        sent = []

        async def receive():
            nonlocal receive_calls
            receive_calls += 1
            if receive_calls == 1:
                return {"type": "http.request", "body": b'{"jsonrpc":"2.0",', "more_body": True}
            await asyncio.Event().wait()

        async def send(message):
            sent.append(message)

        await app(scope, receive, send)

        response_start = next(message for message in sent if message["type"] == "http.response.start")
        assert response_start["status"] == 408
        assert app.active == 0

    @pytest.mark.parametrize("cleanup_result", [False, None, 1, "yes"])
    def test_mcp_serve_fails_if_shutdown_container_cleanup_is_unconfirmed(
        self, tmp_path, monkeypatch, cleanup_result
    ):
        from typer.testing import CliRunner

        from operator_core.cli import app

        class Sandbox:
            workspace = tmp_path

            def close(self):
                return cleanup_result

        monkeypatch.setattr(
            "operator_core.mcp.sandbox.SandboxManager",
            lambda **_kwargs: Sandbox(),
        )
        monkeypatch.setattr("uvicorn.run", lambda *_args, **_kwargs: None)

        result = CliRunner().invoke(
            app, ["mcp-serve", "--sandbox-workspace", str(tmp_path)]
        )

        assert result.exit_code == 1
        assert "could not confirm sandbox container removal" in result.output.lower()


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
        """tools/list should return exactly the five sandbox tools."""
        from starlette.testclient import TestClient

        client = TestClient(app_no_auth)
        response = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )
        assert response.status_code == 200
        data = response.json()
        tools = data["result"]["tools"]
        assert tools == SANDBOX_TOOL_SCHEMAS
        assert {t["name"] for t in tools} == {
            "sandbox_exec",
            "sandbox_read",
            "sandbox_write",
            "sandbox_list",
            "sandbox_patch",
        }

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

    async def test_tool_call_dispatches_to_sandbox_handler(self):
        from starlette.testclient import TestClient

        sandbox = _make_sandbox_mock()
        server = MCPServer(sandbox=sandbox)
        handler = AsyncMock(return_value={"content": [{"type": "text", "text": "ok"}]})
        server._sandbox_handlers = {"sandbox_list": handler}

        response = TestClient(server.create_app()).post("/mcp", json={
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "sandbox_list", "arguments": {"path": "."}},
        })

        assert response.status_code == 200
        assert response.json()["result"]["content"][0]["text"] == "ok"
        handler.assert_awaited_once_with(sandbox, {"path": "."})

    @pytest.mark.parametrize("name", ["ask_model", "chat_reset", "model_status"])
    async def test_chat_tools_are_not_served(self, app_no_auth, name):
        from starlette.testclient import TestClient

        response = TestClient(app_no_auth).post("/mcp", json={
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": name, "arguments": {"prompt": "hello"}},
        })

        assert response.status_code == 200
        assert response.json()["error"]["code"] == -32602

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


class TestJsonComplexityLimits:
    def test_structure_scanner_ignores_punctuation_inside_strings(self):
        _check_json_complexity('{"text":"{ [ , : } ]\\\""}')

    @pytest.mark.parametrize(
        "body",
        [
            "[" * 129 + "0" + "]" * 129,
            "[" + "0," * 20_000 + "0]",
        ],
    )
    def test_structure_scanner_rejects_pathological_json_before_decode(self, body):
        with pytest.raises(ValueError, match="JSON (structure|nesting) exceeds limit"):
            _check_json_complexity(body)

    async def test_pathological_json_does_not_dispatch_a_tool(self):
        from starlette.testclient import TestClient

        handler = AsyncMock()
        server = MCPServer(sandbox=_make_sandbox_mock())
        server._sandbox_handlers = {"sandbox_exec": handler}
        client = TestClient(server.create_app())
        payload = (
            b'{"jsonrpc":"2.0","id":1,"method":"tools/call",'
            b'"params":{"name":"sandbox_exec","arguments":{"command":"true",'
            b'"ignored":[' + b"0," * 20_000 + b"0]}}}"
        )

        response = client.post(
            "/mcp", content=payload, headers={"content-type": "application/json"}
        )

        assert response.status_code == 200
        assert response.json()["error"]["code"] == -32700
        handler.assert_not_awaited()

    async def test_utf16_json_cannot_bypass_complexity_guard(self):

        from starlette.testclient import TestClient

        handler = AsyncMock()
        server = MCPServer(sandbox=_make_sandbox_mock())
        server._sandbox_handlers = {"sandbox_exec": handler}
        client = TestClient(server.create_app())
        nested = 0
        for _ in range(140):
            nested = [nested]
        payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "sandbox_exec",
                    "arguments": {"command": "true", "ignored": ['"', nested]},
                },
            },
            separators=(",", ":"),
        ).encode("utf-16le")

        response = client.post(
            "/mcp", content=payload, headers={"content-type": "application/json"}
        )

        assert response.status_code == 200
        assert response.json()["error"]["code"] == -32700
        handler.assert_not_awaited()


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
