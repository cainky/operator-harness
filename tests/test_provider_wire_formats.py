"""Both OpenAI-compatible adapters must preserve the same wire contract."""

import json
import re

import httpx
import pytest

from operator_core.engine import AgentEngine, ExitCode
from operator_core.policy.engine import Mode, PolicyEngine
from operator_core.provider import FinishReason, Message, ToolCall, ToolSchema
from operator_core.provider.anthropic import AnthropicError, AnthropicProvider
from operator_core.provider.ollama import OllamaProvider
from operator_core.provider.openai_compat import OpenAICompatProvider
from operator_core.run_log import RunLog


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_class", [OllamaProvider, OpenAICompatProvider, AnthropicProvider])
@pytest.mark.parametrize(("base_path", "expected_prefix"), [
    ("", "/v1"), ("/v1", "/v1"), ("/gateway", "/gateway/v1"), ("/gateway/v1/", "/gateway/v1"),
])
async def test_provider_base_url_version_is_added_once(provider_class, base_path, expected_prefix):
    seen = []
    anthropic = provider_class is AnthropicProvider
    base_url = "http://provider.test" + base_path

    class ResponseStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            response = ({"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"}
                        if anthropic else {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]})
            yield json.dumps(response).encode()

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200, stream=ResponseStream())

    kwargs = {"api_key": "test"} if anthropic else {}
    provider = provider_class(base_url=base_url, **kwargs)
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=base_url)
    try:
        await provider.chat_completion(messages=[Message(role="user", content="hello")], model="model")
    finally:
        await provider.close()
    assert seen == [expected_prefix + ("/messages" if anthropic else "/chat/completions")]


@pytest.mark.parametrize("provider", [OllamaProvider(), OpenAICompatProvider()])
def test_openai_wire_tool_call_round_trip(provider):
    call = ToolCall(id="c1", name="read_file", arguments={"path": "a"},
                    arguments_raw='{"path":"a"}')
    message = provider._serialize_message(Message(role="assistant", tool_calls=[call]))
    schema = provider._serialize_tool(ToolSchema(name="read_file", description="Read", parameters={}))
    assert message["tool_calls"][0]["function"]["arguments"] == '{"path":"a"}'
    assert schema["function"]["name"] == "read_file"

    parsed = provider._parse_response({
        "choices": [{"message": {"content": "", "tool_calls": message["tool_calls"]},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }, 12)
    assert parsed.content is None
    assert parsed.finish_reason == FinishReason.TOOL_CALLS
    assert parsed.tool_calls[0].arguments == {"path": "a"}
    assert parsed.usage.total_tokens == 5


def test_anthropic_groups_consecutive_tool_results_in_one_user_message():
    calls = [ToolCall(id="a", name="read_file", arguments={"path": "a"}, arguments_raw="{}"),
             ToolCall(id="b", name="read_file", arguments={"path": "b"}, arguments_raw="{}")]
    messages = [Message(role="user", content="task"), Message(role="assistant", tool_calls=calls),
                Message(role="tool", tool_call_id="a", content="first"),
                Message(role="tool", tool_call_id="b", content="second"),
                Message(role="user", content="follow-up")]
    _, wire = AnthropicProvider(api_key="test")._convert_messages(messages)
    assert len(wire) == 4
    assert wire[2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "a", "content": "first"},
        {"type": "tool_result", "tool_use_id": "b", "content": "second"},
    ]}
    assert wire[3] == {"role": "user", "content": "follow-up"}


@pytest.mark.asyncio
async def test_anthropic_request_preserves_all_system_instructions():
    captured = []

    class ResponseStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield json.dumps({"content": [{"type": "text", "text": "done"}],
                              "stop_reason": "end_turn"}).encode()

    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, stream=ResponseStream())

    provider = AnthropicProvider(api_key="test")
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                         base_url="https://api.anthropic.com")
    try:
        await provider.chat_completion(messages=[
            Message(role="system", content="First instruction"),
            Message(role="system", content="Second instruction"),
            Message(role="system", content=None),
            Message(role="user", content="task"),
        ], model="model")
    finally:
        await provider.close()
    assert captured[0]["system"] == "First instruction\n\nSecond instruction"
    assert captured[0]["messages"] == [{"role": "user", "content": "task"}]


@pytest.mark.asyncio
async def test_anthropic_request_sends_tool_batch_together():
    captured = []

    class ResponseStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield json.dumps({"content": [{"type": "text", "text": "done"}],
                              "stop_reason": "end_turn"}).encode()

    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, stream=ResponseStream())

    calls = [ToolCall(id="a", name="read_file", arguments={"path": "a"}, arguments_raw="{}"),
             ToolCall(id="b", name="read_file", arguments={"path": "b"}, arguments_raw="{}")]
    messages = [Message(role="user", content="task"), Message(role="assistant", tool_calls=calls),
                Message(role="tool", tool_call_id="a", content="first"),
                Message(role="tool", tool_call_id="b", content="second")]
    provider = AnthropicProvider(api_key="test")
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                         base_url="https://api.anthropic.com")
    try:
        await provider.chat_completion(messages=messages, tools=[], model="claude-test")
    finally:
        await provider.close()
    batch = captured[0]["messages"][-1]
    assert batch["role"] == "user"
    assert [block["tool_use_id"] for block in batch["content"]] == ["a", "b"]


@pytest.mark.parametrize("original_id", ["function:0", "tool.id", "tool id", "工具"])
@pytest.mark.asyncio
async def test_engine_sends_portable_paired_ids_to_anthropic(tmp_path, original_id):
    captured = []

    class ResponseStream(httpx.AsyncByteStream):
        def __init__(self, body):
            self.body = body

        async def __aiter__(self):
            yield json.dumps(self.body).encode()

    def handler(request):
        body = json.loads(request.content)
        captured.append(body)
        if len(captured) == 1:
            response = {"content": [{"type": "tool_use", "id": original_id,
                                     "name": "list_dir", "input": {"path": "."}}],
                        "stop_reason": "tool_use"}
        else:
            blocks = [block for message in body["messages"] if isinstance(message["content"], list)
                      for block in message["content"]]
            use = next(block for block in blocks if block["type"] == "tool_use")
            result = next(block for block in blocks if block["type"] == "tool_result")
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", use["id"]) or result["tool_use_id"] != use["id"]:
                return httpx.Response(400, stream=ResponseStream({"error": {"message": "invalid tool ID"}}))
            response = {"content": [{"type": "tool_use", "id": "end", "name": "finish",
                                     "input": {"message": "done"}}], "stop_reason": "tool_use"}
        return httpx.Response(200, stream=ResponseStream(response))

    provider = AnthropicProvider(api_key="test")
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                         base_url="https://api.anthropic.com")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    engine = AgentEngine(provider=provider, workspace=workspace,
                         run_log=RunLog(runs_dir=tmp_path / "runs", run_id="test"),
                         policy=PolicyEngine(mode=Mode.YOLO, interactive=False))
    try:
        outcome = await engine.run("list the workspace")
        assert outcome == ExitCode.SUCCESS, [e.get("error_message") for e in engine.run_log.read_events() if e["event"] == "error"]
        assert len(captured) == 2
    finally:
        await provider.close()


@pytest.mark.parametrize("invalid_input", [None, [], 1, "{}"])
def test_anthropic_rejects_non_object_tool_inputs(invalid_input):
    provider = AnthropicProvider(api_key="test")
    parsed = provider._parse_response({
        "content": [{"type": "tool_use", "id": "c1", "name": "finish", "input": invalid_input}],
        "stop_reason": "tool_use",
    }, 0)
    assert parsed.tool_calls[0].arguments is None
    assert "object" in parsed.tool_calls[0].arguments_error


def test_anthropic_rejects_non_string_tool_identifiers():
    provider = AnthropicProvider(api_key="test")
    parsed = provider._parse_response({
        "content": [{"type": "tool_use", "id": [], "name": {}, "input": {}}],
        "stop_reason": "tool_use",
    }, 0)
    call = parsed.tool_calls[0]
    assert call.arguments is None
    assert isinstance(call.name, str) and isinstance(call.id, str)
    assert call.arguments_error


def test_anthropic_preserves_valid_tool_input():
    provider = AnthropicProvider(api_key="test")
    parsed = provider._parse_response({
        "content": [{"type": "tool_use", "id": "c1", "name": "finish",
                     "input": {"message": "done"}}],
        "stop_reason": "tool_use",
    }, 0)
    call = parsed.tool_calls[0]
    assert (call.id, call.name, call.arguments) == ("c1", "finish", {"message": "done"})
    assert call.arguments_error is None


def test_anthropic_preserves_all_text_blocks_in_order():
    parsed = AnthropicProvider(api_key="test")._parse_response({
        "content": [{"type": "text", "text": "first "},
                    {"type": "tool_use", "id": "c1", "name": "finish",
                     "input": {"message": "done"}},
                    {"type": "text", "text": "second"}],
        "stop_reason": "tool_use",
    }, 0)
    assert parsed.content == "first second"
    assert parsed.tool_calls[0].name == "finish"


@pytest.mark.parametrize("raw,expected", [
    ("end_turn", FinishReason.STOP), ("stop_sequence", FinishReason.STOP),
    ("tool_use", FinishReason.TOOL_CALLS), ("max_tokens", FinishReason.LENGTH),
    ("model_context_window_exceeded", FinishReason.LENGTH),
    ("refusal", FinishReason.ERROR), ("pause_turn", FinishReason.ERROR),
    ("future_unrecognized_reason", FinishReason.ERROR),
])
def test_anthropic_stop_reason_mapping(raw, expected):
    parsed = AnthropicProvider(api_key="test")._parse_response(
        {"content": [], "stop_reason": raw}, 0
    )
    assert parsed.finish_reason == expected
    assert parsed.finish_reason_raw == raw


@pytest.mark.parametrize("reason", ["pause_turn", "future_reason", None, ""])
@pytest.mark.parametrize("provider", [OllamaProvider(), OpenAICompatProvider()])
def test_openai_compatible_ambiguous_finish_does_not_authorize_tools(provider, reason):
    parsed = provider._parse_response({"choices": [{
        "message": {"tool_calls": [{"id": "c1", "function": {
            "name": "finish", "arguments": '{"message":"done"}',
        }}]},
        "finish_reason": reason,
    }]}, 0)
    assert parsed.finish_reason == FinishReason.ERROR


@pytest.mark.parametrize("reason", [None, "", "end_turn", "stop_sequence"])
def test_anthropic_missing_or_contradictory_finish_does_not_authorize_tools(reason):
    parsed = AnthropicProvider(api_key="test")._parse_response({
        "content": [{"type": "tool_use", "id": "c1", "name": "finish", "input": {"message": "done"}}],
        "stop_reason": reason,
    }, 0)
    assert parsed.finish_reason == FinishReason.ERROR


@pytest.mark.parametrize("value", [[], {}, 42, "\ud800"])
@pytest.mark.parametrize("provider", [OllamaProvider(), OpenAICompatProvider()])
def test_openai_rejects_malformed_response_text(provider, value):
    with pytest.raises(provider._http_error, match="Invalid provider response"):
        provider._parse_response({"choices": [{"message": {"content": value}}]}, 0)


@pytest.mark.parametrize("value", [[], {}, 42, "\ud800"])
def test_anthropic_rejects_malformed_response_text(value):
    with pytest.raises(AnthropicError, match="Invalid provider response"):
        AnthropicProvider(api_key="test")._parse_response(
            {"content": [{"type": "text", "text": value}]}, 0
        )


@pytest.mark.parametrize("provider", [OllamaProvider(), OpenAICompatProvider()])
@pytest.mark.parametrize("body", [[], {"choices": {}}, {"choices": [1]},
                                  {"choices": [{"message": []}]},
                                  {"choices": [{"finish_reason": []}]},
                                  {"choices": [{"finish_reason": "\ud800"}]}])
def test_openai_rejects_malformed_response_envelopes(provider, body):
    with pytest.raises(provider._http_error, match="Invalid provider"):
        provider._parse_response(body, 0)


@pytest.mark.parametrize("body", [[], {"content": {}}, {"content": [1]},
                                  {"stop_reason": []}, {"stop_reason": "\ud800"}])
def test_anthropic_rejects_malformed_response_envelopes(body):
    with pytest.raises(AnthropicError, match="Invalid provider"):
        AnthropicProvider(api_key="test")._parse_response(body, 0)


@pytest.mark.parametrize("provider", [OllamaProvider(), OpenAICompatProvider()])
def test_openai_usage_keeps_valid_fields_and_repairs_total(provider):
    parsed = provider._parse_response({
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 42, "completion_tokens": "invalid", "total_tokens": None},
    }, 0)
    assert parsed.usage.prompt_tokens == 42
    assert parsed.usage.completion_tokens == 0
    assert parsed.usage.total_tokens == 42


@pytest.mark.parametrize("provider", [OllamaProvider(), OpenAICompatProvider()])
def test_openai_usage_total_cannot_understate_its_components(provider):
    parsed = provider._parse_response({
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 17, "total_tokens": 1},
    }, 0)
    assert parsed.usage.total_tokens == 59


def test_anthropic_usage_keeps_valid_fields_when_one_is_invalid():
    parsed = AnthropicProvider(api_key="test")._parse_response({
        "content": [{"type": "text", "text": "ok"}],
        "usage": {"input_tokens": 42, "output_tokens": "invalid"},
    }, 0)
    assert parsed.usage.prompt_tokens == 42
    assert parsed.usage.completion_tokens == 0
    assert parsed.usage.total_tokens == 42


@pytest.mark.parametrize("provider,data", [
    (OpenAICompatProvider(), {"choices": [{"message": {"content": "ok"}}], "usage": [1]}),
    (AnthropicProvider(api_key="test"), {"content": [{"type": "text", "text": "ok"}], "usage": [1]}),
])
def test_non_object_usage_is_ignored(provider, data):
    assert provider._parse_response(data, 0).usage is None


@pytest.mark.parametrize("provider", [OllamaProvider(), OpenAICompatProvider()])
def test_openai_wire_rejects_non_string_tool_name_and_id(provider):
    parsed = provider._parse_response({
        "choices": [{"message": {"tool_calls": [
            {"id": [], "function": {"name": {}, "arguments": "{}"}},
        ]}, "finish_reason": "tool_calls"}],
    }, 0)
    call = parsed.tool_calls[0]
    assert call.arguments is None
    assert isinstance(call.name, str) and isinstance(call.id, str)
    assert call.arguments_error


@pytest.mark.parametrize("field", ["id", "name"])
def test_openai_wire_rejects_invalid_unicode_in_tool_identifiers(field):
    tool = {"id": "c1", "function": {"name": "finish", "arguments": "{}"}}
    if field == "id":
        tool["id"] = "\ud800"
    else:
        tool["function"]["name"] = "\ud800"
    parsed = OpenAICompatProvider()._parse_response({
        "choices": [{"message": {"tool_calls": [tool]}, "finish_reason": "tool_calls"}],
    }, 0)
    assert parsed.tool_calls[0].arguments is None
    assert parsed.tool_calls[0].arguments_error


def test_legacy_non_string_function_name_is_malformed():
    provider = OpenAICompatProvider()
    parsed = provider._parse_response({
        "choices": [{"message": {"function_call": {"name": [], "arguments": "{}"}},
                     "finish_reason": "function_call"}],
    }, 0)
    assert parsed.tool_calls[0].arguments is None
    assert parsed.tool_calls[0].arguments_error


@pytest.mark.parametrize("message", [
    {"tool_calls": {"id": "c1"}},
    {"tool_calls": ["not a tool call"]},
    {"tool_calls": [{"id": "c1"}]},
    {"function_call": ["not a function call"]},
    {"function_call": []},
    {"function_call": False},
])
def test_malformed_tool_call_shapes_are_reported(message):
    parsed = OpenAICompatProvider()._parse_response({
        "choices": [{"message": message, "finish_reason": "tool_calls"}],
    }, 0)
    assert parsed.tool_calls[0].arguments is None
    assert parsed.tool_calls[0].arguments_error


@pytest.mark.parametrize("arguments", [
    '{"nested": [NaN]}',
    {"nested": [float("inf")]},
    '{"message": "\\ud800"}',
])
def test_unrepresentable_tool_arguments_are_rejected(arguments):
    parsed = OpenAICompatProvider()._parse_response({
        "choices": [{"message": {"tool_calls": [
            {"id": "c1", "function": {"name": "finish", "arguments": arguments}},
        ]}, "finish_reason": "tool_calls"}],
    }, 0)
    assert parsed.tool_calls[0].arguments is None
    assert parsed.tool_calls[0].arguments_error


@pytest.mark.asyncio
async def test_rejected_tool_call_produces_valid_retry_request(tmp_path):
    requests = []

    class ResponseStream(httpx.AsyncByteStream):
        def __init__(self, data):
            self.data = data

        async def __aiter__(self):
            yield self.data

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert 0 < payload["max_tokens"] <= 4096
        if len(requests) == 1:
            arguments = "[]"
        else:
            previous = payload["messages"][-2]
            assert previous["role"] == "assistant"
            assert "tool_calls" not in previous
            arguments = '{"message":"done"}'
        response = {"choices": [{
            "message": {"tool_calls": [{"id": "c1", "function": {
                "name": "finish", "arguments": arguments,
            }}]},
            "finish_reason": "tool_calls",
        }]}
        return httpx.Response(200, stream=ResponseStream(json.dumps(response).encode()))

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = OpenAICompatProvider()
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                         base_url="http://localhost:11434")
    try:
        engine = AgentEngine(provider=provider, workspace=workspace,
                             run_log=RunLog(tmp_path / "runs", "retry"),
                             policy=PolicyEngine(Mode.NORMAL, interactive=False))
        assert await engine.run("task") == ExitCode.SUCCESS
        assert len(requests) == 2
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_anthropic_engine_sends_reserved_output_limit(tmp_path):
    requests = []

    class ResponseStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield json.dumps({
                "content": [{"type": "tool_use", "id": "c1", "name": "finish", "input": {"message": "done"}}],
                "stop_reason": "tool_use",
            }).encode()

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, stream=ResponseStream())

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = AnthropicProvider(api_key="test")
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://api.anthropic.com")
    try:
        engine = AgentEngine(provider=provider, workspace=workspace,
                             run_log=RunLog(tmp_path / "runs", "anthropic-output"),
                             policy=PolicyEngine(Mode.NORMAL, interactive=False))
        assert await engine.run("task") == ExitCode.SUCCESS
        assert 0 < requests[0]["max_tokens"] <= 4096
    finally:
        await provider.close()
