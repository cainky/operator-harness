"""Tests for MCP server: auth, rate limiting, and tool dispatch."""

import asyncio
import json
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from operator_core.chat.runtime import AskResult, ChatRuntime
from operator_core.mcp.server import MCPServer, _check_json_complexity, _TokenBucket


def test_mcp_cli_configures_provider_token_cap(monkeypatch):
    from typer.testing import CliRunner

    from operator_core.chat.errors import BudgetExceededError
    from operator_core.cli import app

    created = []
    original = ChatRuntime

    def capture_runtime(**kwargs):
        runtime = original(**kwargs)
        created.append(runtime)
        return runtime

    monkeypatch.setattr("operator_core.chat.runtime.ChatRuntime", capture_runtime)
    monkeypatch.setattr("uvicorn.run", lambda *_args, **_kwargs: None)
    result = CliRunner().invoke(app, [
        "mcp-serve", "--model", "ollama/model", "--allow-model", "runpod/model",
        "--provider-token-limit", "5000",
    ])
    assert result.exit_code == 0, result.output
    for provider in ("ollama", "runpod"):
        with pytest.raises(BudgetExceededError):
            created[0]._budget.check_provider(provider, planned_tokens=5000)


def test_mcp_cli_help_explains_provider_token_limit():
    from typer.testing import CliRunner

    from operator_core.cli import app

    result = CliRunner().invoke(app, ["mcp-serve", "--help"])
    assert result.exit_code == 0
    assert "provider-token-limit" in result.output
    assert "Per-provider token cap" in result.output


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
def test_mcp_cli_rejects_invalid_provider_token_limit(monkeypatch, value):
    from typer.testing import CliRunner

    from operator_core.cli import app

    started = []
    monkeypatch.setattr("uvicorn.run", lambda *_a, **_kw: started.append(True))
    result = CliRunner().invoke(app, [
        "mcp-serve", "--model", "ollama/model", "--provider-token-limit", value,
    ])
    assert result.exit_code != 0
    assert started == []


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


class TestMCPServerShutdown:
    @pytest.mark.parametrize("source", ["sandbox", "runtime"])
    async def test_self_cancelled_cleanup_is_reported_as_failure(self, source):
        runtime = MagicMock()
        runtime.close = AsyncMock()
        sandbox = MagicMock()
        sandbox.close.return_value = True
        if source == "sandbox":
            sandbox.close.side_effect = asyncio.CancelledError
        else:
            runtime.close.side_effect = asyncio.CancelledError
        app = MCPServer(runtime=runtime, sandbox=sandbox).create_app()
        starlette_app = app.app
        lifespan = starlette_app.router.lifespan_context(starlette_app)
        await lifespan.__aenter__()
        with pytest.raises(RuntimeError, match=f"{source} cleanup raised CancelledError"):
            await lifespan.__aexit__(None, None, None)
        sandbox.close.assert_called_once_with()
        runtime.close.assert_awaited_once_with()

    def test_app_lifespan_closes_sandbox_and_runtime(self):
        from starlette.testclient import TestClient

        runtime = MagicMock()
        runtime.close = AsyncMock()
        sandbox = MagicMock()
        sandbox.close.return_value = True
        app = MCPServer(runtime=runtime, sandbox=sandbox).create_app()

        with TestClient(app):
            pass

        sandbox.close.assert_called_once_with()
        runtime.close.assert_awaited_once_with()

    @pytest.mark.parametrize("cleanup_result", [False, None, 1, "yes"])
    def test_app_lifespan_reports_sandbox_cleanup_failure_and_closes_runtime(self, cleanup_result):
        from starlette.testclient import TestClient

        runtime = MagicMock()
        runtime.close = AsyncMock()
        sandbox = MagicMock()
        sandbox.close.return_value = cleanup_result
        app = MCPServer(runtime=runtime, sandbox=sandbox).create_app()

        with pytest.raises(RuntimeError, match="could not confirm sandbox container removal"):
            with TestClient(app):
                pass

        sandbox.close.assert_called_once_with()
        runtime.close.assert_awaited_once_with()

    async def test_app_lifespan_finishes_cleanup_and_runtime_close_when_cancelled(self):
        runtime = MagicMock()
        runtime.close = AsyncMock()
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
        app = MCPServer(runtime=runtime, sandbox=sandbox).create_app()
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
        runtime.close.assert_awaited_once_with()

    async def test_app_lifespan_finishes_runtime_close_before_propagating_cancellation(self):
        runtime = MagicMock()
        started = asyncio.Event()
        release = asyncio.Event()

        async def blocking_runtime_close():
            started.set()
            await release.wait()

        runtime.close = AsyncMock(side_effect=blocking_runtime_close)
        sandbox = MagicMock()
        sandbox.close.return_value = True
        app = MCPServer(runtime=runtime, sandbox=sandbox).create_app()
        starlette_app = app.app
        lifespan = starlette_app.router.lifespan_context(starlette_app)
        await lifespan.__aenter__()
        shutdown = asyncio.create_task(lifespan.__aexit__(None, None, None))

        await started.wait()
        shutdown.cancel()
        await asyncio.sleep(0)
        assert not shutdown.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await shutdown

        runtime.close.assert_awaited_once_with()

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

    @pytest.mark.parametrize("limit", [0, -1, 1.5, True])
    def test_invalid_request_size_limits_are_rejected(self, limit):
        with pytest.raises(ValueError, match="max_request_bytes"):
            MCPServer(runtime=_make_runtime_mock(), max_request_bytes=limit)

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

    @pytest.mark.parametrize("limit", [0, -1, 1.5, True])
    def test_invalid_concurrency_limits_are_rejected(self, limit):
        with pytest.raises(ValueError, match="max_concurrent_requests"):
            MCPServer(runtime=_make_runtime_mock(), max_concurrent_requests=limit)

    @pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
    def test_invalid_request_body_timeouts_are_rejected(self, timeout):
        with pytest.raises(ValueError, match="request_body_timeout_s"):
            MCPServer(runtime=_make_runtime_mock(), request_body_timeout_s=timeout)

    async def test_concurrency_limit_rejects_before_tool_dispatch(self):
        import httpx

        server = MCPServer(
            runtime=_make_runtime_mock(),
            rate_limit_rps=10.0,
            rate_limit_burst=5,
            max_concurrent_requests=1,
        )
        entered = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def blocked_handler(_runtime, _arguments):
            nonlocal calls
            calls += 1
            entered.set()
            await release.wait()
            return {"content": [{"type": "text", "text": "done"}]}

        server._chat_handlers = {"blocked": blocked_handler}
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
            runtime=_make_runtime_mock(),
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
        for tool in tools:
            if tool["name"] in ("ask_model", "chat_reset"):
                schema = tool["inputSchema"]["properties"]["session_id"]
                assert schema["minLength"] == 1
                assert schema["maxLength"] == 256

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

    @pytest.mark.parametrize("session_id", ["", "\ud800"])
    async def test_invalid_session_id_is_rejected_at_mcp_boundary(self, session_id):
        from starlette.testclient import TestClient

        runtime = ChatRuntime()
        provider = AsyncMock()
        runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "model")
        payload = {
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "ask_model", "arguments": {
                "prompt": "hello", "session_id": session_id,
            }},
        }
        response = TestClient(MCPServer(runtime=runtime).create_app()).post(
            "/mcp", content=json.dumps(payload).encode("ascii"),
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 200
        result = response.json()
        if session_id:
            assert result["error"]["code"] == -32700
        else:
            assert result["result"]["metadata"]["error_code"] == "INVALID_ARGS"
            assert "non-empty" in result["result"]["content"][0]["text"]
        provider.chat_completion.assert_not_awaited()
        assert runtime._sessions.count == 0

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

    async def test_truncated_answer_warning_reaches_mcp_client(self, app_no_auth, mcp_server_no_auth):
        from starlette.testclient import TestClient

        mcp_server_no_auth.runtime.ask.return_value.finish_reason = "length"
        response = TestClient(app_no_auth).post("/mcp", json={
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "ask_model", "arguments": {"prompt": "hello"}},
        })
        result = response.json()["result"]
        assert result["content"][0]["text"] == (
            "Response was truncated. Try asking for a shorter answer."
        )
        assert result["content"][1]["text"] == "Hello from mock"
        assert result["metadata"]["finish_reason"] == "length"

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

        runtime = _make_runtime_mock()
        server = MCPServer(runtime=runtime)
        client = TestClient(server.create_app())
        payload = (
            b'{"jsonrpc":"2.0","id":1,"method":"tools/call",'
            b'"params":{"name":"ask_model","arguments":{"prompt":"hello",'
            b'"ignored":[' + b"0," * 20_000 + b"0]}}}"
        )

        response = client.post(
            "/mcp", content=payload, headers={"content-type": "application/json"}
        )

        assert response.status_code == 200
        assert response.json()["error"]["code"] == -32700
        runtime.ask.assert_not_awaited()

    async def test_utf16_json_cannot_bypass_complexity_guard(self):
        import json

        from starlette.testclient import TestClient

        runtime = _make_runtime_mock()
        server = MCPServer(runtime=runtime)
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
                    "name": "ask_model",
                    "arguments": {"prompt": "hello", "ignored": ['"', nested]},
                },
            },
            separators=(",", ":"),
        ).encode("utf-16le")

        response = client.post(
            "/mcp", content=payload, headers={"content-type": "application/json"}
        )

        assert response.status_code == 200
        assert response.json()["error"]["code"] == -32700
        runtime.ask.assert_not_awaited()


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
