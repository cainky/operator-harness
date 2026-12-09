"""Tests for Ollama LLM provider."""

import json

import httpx
import pytest

from operator_core.provider import (
    FinishReason,
    Message,
    ToolCall,
    ToolSchema,
    normalize_finish_reason,
    parse_legacy_function_call,
    parse_tool_calls,
)
from operator_core.provider.ollama import (
    OllamaError,
    OllamaInvalidJSONError,
    OllamaProvider,
    OllamaRateLimitError,
    OllamaServerError,
    OllamaTimeoutError,
)


# Helper to create a mocked client with base_url
def create_mock_client(handler, base_url: str = "http://localhost:11434") -> httpx.AsyncClient:
    """Create a mock httpx client with proper base_url."""
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url=base_url,
    )


class TestMessageSerialization:
    """Tests for message serialization."""

    def test_simple_user_message(self):
        """Should serialize a simple user message."""
        provider = OllamaProvider()
        msg = Message(role="user", content="Hello")
        result = provider._serialize_message(msg)
        assert result == {"role": "user", "content": "Hello"}

    def test_system_message(self):
        """Should serialize a system message."""
        provider = OllamaProvider()
        msg = Message(role="system", content="You are helpful")
        result = provider._serialize_message(msg)
        assert result == {"role": "system", "content": "You are helpful"}

    def test_assistant_message_with_content(self):
        """Should serialize an assistant message with content."""
        provider = OllamaProvider()
        msg = Message(role="assistant", content="I can help")
        result = provider._serialize_message(msg)
        assert result == {"role": "assistant", "content": "I can help"}

    def test_assistant_message_with_tool_calls(self):
        """Should serialize an assistant message with tool calls."""
        provider = OllamaProvider()
        tool_call = ToolCall(
            id="tc_123",
            name="read_file",
            arguments={"path": "/test.txt"},
            arguments_raw='{"path": "/test.txt"}',
        )
        msg = Message(role="assistant", content=None, tool_calls=[tool_call])
        result = provider._serialize_message(msg)

        assert result["role"] == "assistant"
        assert len(result["tool_calls"]) == 1
        assert result["tool_calls"][0]["id"] == "tc_123"
        assert result["tool_calls"][0]["type"] == "function"
        assert result["tool_calls"][0]["function"]["name"] == "read_file"
        assert result["tool_calls"][0]["function"]["arguments"] == '{"path": "/test.txt"}'

    def test_tool_result_message(self):
        """Should serialize a tool result message."""
        provider = OllamaProvider()
        msg = Message(
            role="tool",
            content="file contents here",
            tool_call_id="tc_123",
            name="read_file",
        )
        result = provider._serialize_message(msg)

        assert result["role"] == "tool"
        assert result["content"] == "file contents here"
        assert result["tool_call_id"] == "tc_123"
        assert result["name"] == "read_file"

    def test_message_none_content_not_included(self):
        """Should not include content key when None."""
        provider = OllamaProvider()
        msg = Message(role="assistant", content=None, tool_calls=[])
        result = provider._serialize_message(msg)
        assert "content" not in result


class TestToolSerialization:
    """Tests for tool schema serialization."""

    def test_serialize_tool(self):
        """Should serialize a tool schema."""
        provider = OllamaProvider()
        tool = ToolSchema(
            name="read_file",
            description="Read a file",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        )
        result = provider._serialize_tool(tool)

        assert result["type"] == "function"
        assert result["function"]["name"] == "read_file"
        assert result["function"]["description"] == "Read a file"
        assert result["function"]["parameters"]["properties"]["path"]["type"] == "string"


class TestToolCallParsing:
    """Tests for parsing tool calls from API responses."""

    def test_parse_openai_format(self):
        """Should parse OpenAI-style tool calls."""
        raw = [
            {
                "id": "call_123",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{"path": "/test.txt"}',
                },
            }
        ]
        result = parse_tool_calls(raw)

        assert len(result) == 1
        assert result[0].id == "call_123"
        assert result[0].name == "read_file"
        assert result[0].arguments == {"path": "/test.txt"}
        assert result[0].arguments_raw == '{"path": "/test.txt"}'

    def test_parse_multiple_tool_calls(self):
        """Should parse multiple tool calls."""
        raw = [
            {
                "id": "call_1",
                "function": {"name": "tool_a", "arguments": "{}"},
            },
            {
                "id": "call_2",
                "function": {"name": "tool_b", "arguments": '{"x": 1}'},
            },
        ]
        result = parse_tool_calls(raw)

        assert len(result) == 2
        assert result[0].name == "tool_a"
        assert result[1].name == "tool_b"
        assert result[1].arguments == {"x": 1}

    def test_parse_direct_format(self):
        """Should parse direct tool call format."""
        raw = [
            {
                "id": "tc_1",
                "name": "write_file",
                "arguments": '{"path": "/out.txt", "content": "hi"}',
            }
        ]
        result = parse_tool_calls(raw)

        assert len(result) == 1
        assert result[0].name == "write_file"
        assert result[0].arguments["path"] == "/out.txt"

    def test_parse_invalid_json_arguments(self):
        """Should preserve parse error for invalid JSON in arguments."""
        raw = [
            {
                "id": "call_1",
                "function": {"name": "test", "arguments": "not valid json"},
            }
        ]
        result = parse_tool_calls(raw)

        assert len(result) == 1
        assert result[0].arguments is None  # None indicates parse failure
        assert result[0].arguments_raw == "not valid json"
        assert result[0].arguments_error is not None
        assert "Invalid JSON" in result[0].arguments_error

    def test_parse_json_array_arguments_rejected(self):
        """Should reject JSON array as arguments (must be object)."""
        raw = [
            {
                "id": "call_1",
                "function": {"name": "test", "arguments": "[1, 2, 3]"},
            }
        ]
        result = parse_tool_calls(raw)

        assert len(result) == 1
        assert result[0].arguments is None
        assert "must be an object" in result[0].arguments_error

    def test_parse_json_string_arguments_rejected(self):
        """Should reject JSON string as arguments (must be object)."""
        raw = [
            {
                "id": "call_1",
                "function": {"name": "test", "arguments": '"just a string"'},
            }
        ]
        result = parse_tool_calls(raw)

        assert len(result) == 1
        assert result[0].arguments is None
        assert "must be an object" in result[0].arguments_error

    def test_parse_valid_json_has_no_error(self):
        """Should have no error for valid JSON arguments."""
        raw = [
            {
                "id": "call_1",
                "function": {"name": "test", "arguments": '{"key": "value"}'},
            }
        ]
        result = parse_tool_calls(raw)

        assert len(result) == 1
        assert result[0].arguments == {"key": "value"}
        assert result[0].arguments_error is None

    def test_parse_dict_arguments(self):
        """Should handle arguments already parsed as dict."""
        raw = [
            {
                "id": "call_1",
                "function": {"name": "test", "arguments": {"already": "parsed"}},
            }
        ]
        result = parse_tool_calls(raw)

        assert len(result) == 1
        assert result[0].arguments == {"already": "parsed"}

    def test_parse_empty_list(self):
        """Should return empty list for empty input."""
        assert parse_tool_calls([]) == []
        assert parse_tool_calls(None) == []


class TestLegacyFunctionCallParsing:
    """Tests for parsing legacy function_call format."""

    def test_parse_legacy_function_call(self):
        """Should convert function_call to tool_calls."""
        function_call = {
            "name": "read_file",
            "arguments": '{"path": "/test.txt"}',
        }
        result = parse_legacy_function_call(function_call)

        assert len(result) == 1
        assert result[0].name == "read_file"
        assert result[0].arguments == {"path": "/test.txt"}
        assert "fc_" in result[0].id

    def test_parse_none_function_call(self):
        """Should return empty list for None."""
        assert parse_legacy_function_call(None) == []


class TestFinishReasonNormalization:
    """Tests for finish reason normalization."""

    def test_normalize_stop(self):
        """Should normalize stop variants."""
        assert normalize_finish_reason("stop") == FinishReason.STOP
        assert normalize_finish_reason("end_turn") == FinishReason.STOP
        assert normalize_finish_reason("complete") == FinishReason.STOP
        assert normalize_finish_reason("STOP") == FinishReason.STOP

    def test_normalize_tool_calls(self):
        """Should normalize tool call variants."""
        assert normalize_finish_reason("tool_calls") == FinishReason.TOOL_CALLS
        assert normalize_finish_reason("function_call") == FinishReason.TOOL_CALLS
        assert normalize_finish_reason("tool_use") == FinishReason.TOOL_CALLS

    def test_normalize_length(self):
        """Should normalize length variants."""
        assert normalize_finish_reason("length") == FinishReason.LENGTH
        assert normalize_finish_reason("max_tokens") == FinishReason.LENGTH

    def test_normalize_error(self):
        """Should normalize error variants."""
        assert normalize_finish_reason("error") == FinishReason.ERROR
        assert normalize_finish_reason("content_filter") == FinishReason.ERROR

    def test_normalize_unknown(self):
        """Should default to stop for unknown reasons."""
        assert normalize_finish_reason("unknown") == FinishReason.STOP
        assert normalize_finish_reason("") == FinishReason.STOP
        assert normalize_finish_reason(None) == FinishReason.STOP


class TestOllamaProviderBasic:
    """Basic tests for OllamaProvider."""

    def test_default_config(self):
        """Should have sensible defaults."""
        provider = OllamaProvider()
        assert provider.base_url == "http://localhost:11434"
        assert provider.timeout == 120.0
        assert provider.max_retries_rate_limit == 3
        assert provider.max_retries_server_error == 2

    def test_custom_config(self):
        """Should accept custom configuration."""
        provider = OllamaProvider(
            base_url="http://custom:8080/",
            timeout=60.0,
            max_retries_rate_limit=5,
        )
        assert provider.base_url == "http://custom:8080"  # Trailing slash stripped
        assert provider.timeout == 60.0
        assert provider.max_retries_rate_limit == 5


class TestOllamaProviderHTTP:
    """Tests for HTTP handling with mocked responses."""

    async def test_successful_completion(self):
        """Should handle successful completion."""
        response_data = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=response_data)

        provider = OllamaProvider()
        provider._client = create_mock_client(handler)

        result = await provider.chat_completion(
            messages=[Message(role="user", content="Hi")],
            model="test-model",
        )

        assert result.content == "Hello!"
        assert result.finish_reason == FinishReason.STOP
        assert result.usage is not None
        assert result.usage.total_tokens == 15
        assert result.latency_ms >= 0  # Can be 0 on fast machines with mocked requests

        await provider.close()

    async def test_completion_with_tool_calls(self):
        """Should handle completion with tool calls."""
        response_data = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "tc_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "/test.txt"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=response_data)

        provider = OllamaProvider()
        provider._client = create_mock_client(handler)

        result = await provider.chat_completion(
            messages=[Message(role="user", content="Read test.txt")],
            tools=[
                ToolSchema(
                    name="read_file",
                    description="Read a file",
                    parameters={"type": "object"},
                )
            ],
        )

        assert result.content is None
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "read_file"
        assert result.finish_reason == FinishReason.TOOL_CALLS

        await provider.close()

    async def test_empty_content_normalized_to_none(self):
        """Should normalize empty string content to None."""
        response_data = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": ""},
                    "finish_reason": "stop",
                }
            ],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=response_data)

        provider = OllamaProvider()
        provider._client = create_mock_client(handler)

        result = await provider.chat_completion(
            messages=[Message(role="user", content="Hi")]
        )

        assert result.content is None

        await provider.close()

    async def test_tool_calls_with_stop_finish_reason_corrected(self):
        """Should correct finish_reason when tool_calls present but reason is stop."""
        response_data = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "tc_1",
                                "function": {"name": "test", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "stop",  # Wrong - should be tool_calls
                }
            ],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=response_data)

        provider = OllamaProvider()
        provider._client = create_mock_client(handler)

        result = await provider.chat_completion(
            messages=[Message(role="user", content="Hi")]
        )

        assert len(result.tool_calls) == 1
        assert result.finish_reason == FinishReason.TOOL_CALLS
        assert result.finish_reason_raw == "stop"

        await provider.close()


class TestRetryOnRateLimit:
    """Tests for rate limit retry behavior."""

    async def test_retry_on_rate_limit(self):
        """Should retry on 429 rate limit."""
        call_count = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                return httpx.Response(429, text="Rate limited")
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Success"}, "finish_reason": "stop"}
                    ]
                },
            )

        provider = OllamaProvider(max_retries_rate_limit=3)
        provider._client = create_mock_client(handler)

        result = await provider.chat_completion(
            messages=[Message(role="user", content="Hi")]
        )

        assert call_count == 3
        assert result.content == "Success"

        await provider.close()

    async def test_rate_limit_exhausted(self):
        """Should raise after max retries."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, text="Rate limited")

        provider = OllamaProvider(max_retries_rate_limit=2)
        provider._client = create_mock_client(handler)

        with pytest.raises(OllamaRateLimitError) as exc_info:
            await provider.chat_completion(messages=[Message(role="user", content="Hi")])

        assert exc_info.value.status_code == 429

        await provider.close()


class TestRetryOnServerError:
    """Tests for server error retry behavior."""

    async def test_retry_on_500(self):
        """Should retry on 500 server error."""
        call_count = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                return httpx.Response(500, text="Server error")
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ]
                },
            )

        provider = OllamaProvider(max_retries_server_error=2)
        provider._client = create_mock_client(handler)

        result = await provider.chat_completion(
            messages=[Message(role="user", content="Hi")]
        )

        assert call_count == 2
        assert result.content == "OK"

        await provider.close()

    async def test_retry_on_503(self):
        """Should retry on 503 service unavailable."""
        call_count = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                return httpx.Response(503, text="Service unavailable")
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ]
                },
            )

        provider = OllamaProvider(max_retries_server_error=2)
        provider._client = create_mock_client(handler)

        result = await provider.chat_completion(
            messages=[Message(role="user", content="Hi")]
        )

        assert call_count == 2

        await provider.close()

    async def test_server_error_exhausted(self):
        """Should raise after max server error retries."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(502, text="Bad gateway")

        provider = OllamaProvider(max_retries_server_error=1)
        provider._client = create_mock_client(handler)

        with pytest.raises(OllamaServerError) as exc_info:
            await provider.chat_completion(messages=[Message(role="user", content="Hi")])

        assert exc_info.value.status_code == 502

        await provider.close()


class TestTimeoutHandling:
    """Tests for timeout handling."""

    async def test_retry_on_timeout(self):
        """Should retry on timeout."""
        call_count = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise httpx.TimeoutException("Timeout")
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ]
                },
            )

        provider = OllamaProvider(max_retries_timeout=1)
        provider._client = create_mock_client(handler)

        result = await provider.chat_completion(
            messages=[Message(role="user", content="Hi")]
        )

        assert call_count == 2
        assert result.content == "OK"

        await provider.close()

    async def test_timeout_exhausted(self):
        """Should raise after max timeout retries."""

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.TimeoutException("Timeout")

        provider = OllamaProvider(max_retries_timeout=0)
        provider._client = create_mock_client(handler)

        with pytest.raises(OllamaTimeoutError):
            await provider.chat_completion(messages=[Message(role="user", content="Hi")])

        await provider.close()


class TestInvalidJSONHandling:
    """Tests for invalid JSON response handling."""

    async def test_retry_on_invalid_json(self):
        """Should retry on invalid JSON response."""
        call_count = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                return httpx.Response(200, content=b"not json")
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ]
                },
            )

        provider = OllamaProvider(max_retries_invalid_json=1)
        provider._client = create_mock_client(handler)

        result = await provider.chat_completion(
            messages=[Message(role="user", content="Hi")]
        )

        assert call_count == 2
        assert result.content == "OK"

        await provider.close()

    async def test_invalid_json_exhausted(self):
        """Should raise after max invalid JSON retries."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"not json")

        provider = OllamaProvider(max_retries_invalid_json=0)
        provider._client = create_mock_client(handler)

        with pytest.raises(OllamaInvalidJSONError):
            await provider.chat_completion(messages=[Message(role="user", content="Hi")])

        await provider.close()


class TestRequestPayload:
    """Tests for request payload construction."""

    async def test_request_includes_model(self):
        """Should include model in request."""
        captured_request = None

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal captured_request
            captured_request = json.loads(request.content)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]},
            )

        provider = OllamaProvider()
        provider._client = create_mock_client(handler)

        await provider.chat_completion(
            messages=[Message(role="user", content="Hi")],
            model="qwen2.5-coder:14b",
        )

        assert captured_request["model"] == "qwen2.5-coder:14b"
        assert captured_request["temperature"] == 0.0
        assert captured_request["stream"] is False

        await provider.close()

    async def test_request_includes_tools(self):
        """Should include tools when provided."""
        captured_request = None

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal captured_request
            captured_request = json.loads(request.content)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]},
            )

        provider = OllamaProvider()
        provider._client = create_mock_client(handler)

        await provider.chat_completion(
            messages=[Message(role="user", content="Hi")],
            tools=[
                ToolSchema(name="test", description="A test", parameters={"type": "object"})
            ],
        )

        assert "tools" in captured_request
        assert len(captured_request["tools"]) == 1
        assert captured_request["tools"][0]["function"]["name"] == "test"

        await provider.close()

    async def test_request_includes_max_tokens(self):
        """Should include max_tokens when provided."""
        captured_request = None

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal captured_request
            captured_request = json.loads(request.content)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]},
            )

        provider = OllamaProvider()
        provider._client = create_mock_client(handler)

        await provider.chat_completion(
            messages=[Message(role="user", content="Hi")],
            max_tokens=100,
        )

        assert captured_request["max_tokens"] == 100

        await provider.close()

    async def test_request_includes_tool_choice(self):
        """Should include tool_choice when provided."""
        captured_request = None

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal captured_request
            captured_request = json.loads(request.content)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]},
            )

        provider = OllamaProvider()
        provider._client = create_mock_client(handler)

        await provider.chat_completion(
            messages=[Message(role="user", content="Hi")],
            tool_choice="auto",
        )

        assert captured_request["tool_choice"] == "auto"

        await provider.close()


class TestEdgeCases:
    """Tests for edge cases."""

    async def test_no_choices_in_response(self):
        """Should handle response with no choices."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": []})

        provider = OllamaProvider()
        provider._client = create_mock_client(handler)

        result = await provider.chat_completion(
            messages=[Message(role="user", content="Hi")]
        )

        assert result.content is None
        assert result.finish_reason == FinishReason.ERROR
        assert result.finish_reason_raw == "no_choices"

        await provider.close()

    async def test_missing_usage(self):
        """Should handle response without usage."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Hi"}, "finish_reason": "stop"}
                    ]
                },
            )

        provider = OllamaProvider()
        provider._client = create_mock_client(handler)

        result = await provider.chat_completion(
            messages=[Message(role="user", content="Hi")]
        )

        assert result.usage is None

        await provider.close()

    async def test_other_http_error(self):
        """Should raise OllamaError for non-retryable HTTP errors."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, text="Bad request")

        provider = OllamaProvider()
        provider._client = create_mock_client(handler)

        with pytest.raises(OllamaError) as exc_info:
            await provider.chat_completion(messages=[Message(role="user", content="Hi")])

        assert exc_info.value.status_code == 400

        await provider.close()

    async def test_close_idempotent(self):
        """Should handle multiple close calls."""
        provider = OllamaProvider()
        await provider.close()  # No client yet
        await provider.close()  # Still no client

        # Create client
        await provider._get_client()
        await provider.close()
        await provider.close()  # Already closed
