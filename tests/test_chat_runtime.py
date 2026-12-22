"""Tests for ChatRuntime: concurrency, budget ordering, usage accounting."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from operator_core.chat.budgets import BudgetPolicy, ProviderBudget, RequestBudget, SessionBudget
from operator_core.chat.errors import BudgetExceededError, ChatError, SessionCapacityError
from operator_core.chat.runtime import ChatRuntime
from operator_core.provider import CompletionResult, FinishReason, Usage


def _mock_provider(content="hello", usage=None):
    """Create a mock provider that returns a fixed response."""
    provider = AsyncMock()
    provider.chat_completion = AsyncMock(
        return_value=CompletionResult(
            content=content,
            finish_reason=FinishReason.STOP,
            usage=usage,
        )
    )
    provider.close = AsyncMock()
    return provider


@pytest.mark.parametrize("session_id", ["", "\ud800"])
async def test_invalid_session_id_is_rejected_before_provider_call(session_id):
    from operator_core.mcp.tools import handle_ask_model

    runtime = ChatRuntime()
    provider = _mock_provider()
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "model")
    result = await handle_ask_model(runtime, {"prompt": "hello", "session_id": session_id})
    assert result["isError"]
    assert result["metadata"]["error_code"] == "INVALID_ARGS"
    assert runtime._sessions.count == 0
    provider.chat_completion.assert_not_awaited()


async def test_reset_rejects_invalid_unicode_without_echoing_it():
    import json

    from operator_core.mcp.tools import handle_chat_reset

    result = await handle_chat_reset(ChatRuntime(), {"session_id": "\ud800"})
    assert result["isError"]
    assert "valid Unicode" in result["content"][0]["text"]
    json.dumps(result, ensure_ascii=False).encode("utf-8")


async def test_reset_validates_session_id_before_calling_runtime():
    from operator_core.mcp.tools import handle_chat_reset

    runtime = AsyncMock()
    result = await handle_chat_reset(runtime, {"session_id": "\ud800"})
    assert result["isError"]
    runtime.reset_session.assert_not_awaited()


async def test_reset_reports_success_after_another_reset_is_cancelled():
    from operator_core.mcp.tools import handle_chat_reset

    runtime = ChatRuntime()
    async with runtime._sessions.locked_session("shared"):
        first = asyncio.create_task(runtime.reset_session("shared"))
        while "shared" not in runtime._sessions._deleting:
            await asyncio.sleep(0)
        second = asyncio.create_task(handle_chat_reset(runtime, {"session_id": "shared"}))
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        await asyncio.sleep(0)
        assert not second.done()
    response = await second
    assert response["content"][0]["text"] == "Session shared reset."
    assert runtime._sessions.get("shared") is None


async def test_failed_call_preserves_session_and_retry_history():
    runtime = ChatRuntime()
    provider = _mock_provider()
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")
    await runtime.ask("first", session_id="retry", system="original")
    session = runtime._sessions.get("retry")
    before = list(session.messages)
    provider.chat_completion.side_effect = RuntimeError("offline")

    with pytest.raises(ChatError):
        await runtime.ask("failed", session_id="retry", system="replacement")
    assert session.messages == before
    assert session.turn_count == 1

    provider.chat_completion.side_effect = None
    await runtime.ask("retry", session_id="retry")
    sent = provider.chat_completion.await_args.kwargs["messages"]
    assert [message.content for message in sent] == ["original", "first", "hello", "retry"]


async def test_expired_session_history_is_not_sent_on_next_request():
    import time

    runtime = ChatRuntime()
    provider = _mock_provider()
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "model")
    await runtime.ask("old message", session_id="expired")
    runtime._sessions.get("expired").last_active_at = time.time() - 86401
    await runtime.ask("new message", session_id="expired")
    sent = provider.chat_completion.await_args.kwargs["messages"]
    assert [message.content for message in sent] == ["new message"]


@pytest.mark.parametrize("fail", [False, True])
async def test_provider_cannot_mutate_existing_session_messages(fail):
    runtime = ChatRuntime()
    provider = _mock_provider()
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")
    await runtime.ask("first", session_id="detached", system="original system")
    session = runtime._sessions.get("detached")
    before = [(message.role, message.content) for message in session.messages]

    async def mutate(*, messages, **_kwargs):
        messages[0].content = "modified system"
        messages[1].content = "modified earlier prompt"
        messages.clear()
        if fail:
            raise RuntimeError("provider failed after mutation")
        return CompletionResult(content="answer", finish_reason=FinishReason.STOP)

    provider.chat_completion.side_effect = mutate
    if fail:
        with pytest.raises(ChatError):
            await runtime.ask("second", session_id="detached")
        assert [(message.role, message.content) for message in session.messages] == before
    else:
        await runtime.ask("second", session_id="detached")
        assert [(message.role, message.content) for message in session.messages] == (
            before + [("user", "second"), ("assistant", "answer")]
        )


async def test_mutated_provider_budget_fails_closed_through_mcp():
    from operator_core.chat.budgets import ProviderBudget
    from operator_core.mcp.tools import handle_ask_model

    budget = ProviderBudget(max_total_tokens=10_000)
    policy = BudgetPolicy(provider_budgets={"ollama": budget})
    runtime = ChatRuntime(budget_policy=policy)
    provider = _mock_provider()
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "model")
    budget.max_total_tokens = float("nan")
    result = await handle_ask_model(runtime, {"prompt": "hello", "session_id": "invalid"})
    assert result["metadata"]["error_code"] == "INVALID_BUDGET_CONFIG"
    assert result["content"][0]["text"] == "Chat error: Chat budget configuration is invalid."
    provider.chat_completion.assert_not_awaited()
    assert runtime._sessions.get("invalid").messages == []


async def test_falsy_budget_policy_is_not_replaced():
    class FalsyPolicy(BudgetPolicy):
        def __bool__(self):
            return False

    policy = FalsyPolicy(request_budget=RequestBudget(max_prompt_bytes=0))
    runtime = ChatRuntime(budget_policy=policy)
    provider = _mock_provider()
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "model")
    with pytest.raises(BudgetExceededError):
        await runtime.ask("hello")
    provider.chat_completion.assert_not_awaited()


async def test_default_provider_cap_survives_session_reset():
    from operator_core.mcp.tools import handle_ask_model

    runtime = ChatRuntime()
    provider = _mock_provider()
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "model")
    await runtime.ask("first", session_id="limited", max_tokens=1)
    used = runtime._budget.get_provider_usage("ollama").total_tokens
    runtime._budget.record_usage("ollama", 2_000_000 - used - 1, 0)
    assert await runtime.reset_session("limited")
    result = await handle_ask_model(runtime, {
        "prompt": "again", "session_id": "limited", "max_tokens": 1,
    })
    assert result["metadata"]["error_code"] == "BUDGET_EXCEEDED_PROVIDER"
    assert provider.chat_completion.await_count == 1


def test_default_provider_cap_covers_all_allowed_provider_keys():
    runtime = ChatRuntime(default_provider="ollama/model", allowed_models=[
        "runpod/model", "openai/model", "openai_compat/other",
    ])
    assert set(runtime._budget._provider_budgets) == {"ollama", "runpod", "openai"}
    for provider in ("ollama", "runpod", "openai"):
        with pytest.raises(BudgetExceededError):
            runtime._budget.check_provider(provider, planned_tokens=2_000_000)


async def test_configured_provider_cap_warns_before_reaching_limit():
    runtime = ChatRuntime(provider_token_limit=100)
    provider = _mock_provider()
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "model")
    runtime._budget.record_usage("ollama", 75, 0)
    result = await runtime.ask("hello", max_tokens=1)
    assert result.budget_warning == "warn"


async def test_pruned_session_sends_complete_recent_turns():
    runtime = ChatRuntime(max_context_messages=4)
    provider = _mock_provider()
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")

    for prompt in ("first", "second", "third"):
        await runtime.ask(prompt, session_id="turns")

    sent = provider.chat_completion.await_args.kwargs["messages"]
    assert [message.content for message in sent] == ["second", "hello", "third"]


async def test_cancelled_call_does_not_commit_session_message():
    runtime = ChatRuntime()
    provider = _mock_provider()
    entered = asyncio.Event()

    async def blocked(**kwargs):
        entered.set()
        await asyncio.Event().wait()

    provider.chat_completion.side_effect = blocked
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")
    task = asyncio.create_task(runtime.ask("cancelled", session_id="cancelled"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    session = runtime._sessions.get("cancelled")
    assert session.messages == []
    assert session.turn_count == 0
    assert runtime._budget._reserved_tokens.get("ollama", 0) == 0


@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_provider_call_charges_reserved_usage(cancel):
    budget = ProviderBudget(max_total_tokens=40, warn_at_tokens=30)
    runtime = ChatRuntime(budget_policy=BudgetPolicy(provider_budgets={"ollama": budget}))
    provider = _mock_provider()
    entered = asyncio.Event()

    async def fail_after_dispatch(**kwargs):
        entered.set()
        if cancel:
            await asyncio.Event().wait()
        raise RuntimeError("response lost")

    provider.chat_completion.side_effect = fail_after_dispatch
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "model")
    task = asyncio.create_task(runtime.ask("hello", session_id="failed-charge", max_tokens=17))
    await entered.wait()
    if cancel:
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else ChatError):
        await task
    session = runtime._sessions.get("failed-charge")
    usage = runtime._budget.get_provider_usage("ollama")
    assert session.messages == []
    assert session.total_prompt_tokens > 0
    assert session.total_completion_tokens == 17
    assert usage.prompt_tokens == session.total_prompt_tokens
    assert usage.completion_tokens == 17
    assert runtime._budget._reserved_tokens.get("ollama", 0) == 0
    with pytest.raises(BudgetExceededError):
        await runtime.ask("hello", session_id="another-session", max_tokens=17)
    assert provider.chat_completion.await_count == 1


@pytest.mark.parametrize("reason", [FinishReason.ERROR, FinishReason.TOOL_CALLS])
async def test_unsuccessful_provider_result_is_error_but_usage_is_recorded(reason):
    from operator_core.mcp.tools import handle_ask_model

    runtime = ChatRuntime()
    provider = _mock_provider(usage=Usage(prompt_tokens=12, completion_tokens=8, total_tokens=20))
    provider.chat_completion.return_value.finish_reason = reason
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")

    result = await handle_ask_model(runtime, {"prompt": "hi", "session_id": "failed"})
    assert result["isError"] is True
    assert result["metadata"]["error_code"] == "PROVIDER_ERROR"
    session = runtime._sessions.get("failed")
    assert session.messages == []
    assert session.total_prompt_tokens == 12
    assert session.total_completion_tokens == 8
    assert runtime._budget.get_provider_usage("ollama").total_tokens == 20


async def test_chat_rejects_unexpected_tool_calls_even_with_stop_reason():
    from operator_core.provider import ToolCall

    runtime = ChatRuntime()
    provider = _mock_provider(usage=Usage(prompt_tokens=12, completion_tokens=8, total_tokens=20))
    provider.chat_completion.return_value.tool_calls = [
        ToolCall(id="call", name="finish", arguments={"message": "done"}, arguments_raw='{"message":"done"}'),
    ]
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")

    with pytest.raises(ChatError):
        await runtime.ask("hello", session_id="unexpected-tool")
    session = runtime._sessions.get("unexpected-tool")
    assert session.messages == []
    assert session.total_prompt_tokens == 12
    assert session.total_completion_tokens == 8


@pytest.mark.parametrize("reason", [None, "stop"])
async def test_chat_rejects_invalid_provider_finish_reason_without_committing(reason):
    runtime = ChatRuntime()
    provider = _mock_provider(usage=Usage(prompt_tokens=12, completion_tokens=8, total_tokens=20))
    provider.chat_completion.return_value.finish_reason = reason
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")

    with pytest.raises(ChatError):
        await runtime.ask("hello", session_id="invalid-reason")
    session = runtime._sessions.get("invalid-reason")
    assert session.messages == []
    assert session.total_prompt_tokens == 12
    assert session.total_completion_tokens == 8


async def test_provider_exception_details_are_not_exposed_to_mcp():
    from operator_core.mcp.tools import handle_ask_model

    runtime = ChatRuntime()
    provider = _mock_provider()
    provider.chat_completion.side_effect = RuntimeError("secret credential and private path")
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")

    response = await handle_ask_model(runtime, {"prompt": "hello", "session_id": "error"})
    assert response["isError"]
    assert response["metadata"]["error_code"] == "PROVIDER_ERROR"
    assert "secret" not in str(response)
    assert "private" not in str(response)
    assert runtime._sessions.get("error").messages == []


@pytest.mark.parametrize("field", ["prompt", "system", "provider", "model"])
async def test_invalid_unicode_chat_input_is_a_clean_error_before_provider(field):
    from operator_core.mcp.tools import handle_ask_model

    runtime = ChatRuntime()
    provider = _mock_provider()
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")
    arguments = {"prompt": "hello", "session_id": "invalid-text", field: "\ud800"}
    result = await handle_ask_model(runtime, arguments)
    assert result["isError"]
    assert result["metadata"]["error_code"] == "INVALID_ARGS"
    provider.chat_completion.assert_not_awaited()
    assert runtime._sessions.get("invalid-text") is None


@pytest.mark.parametrize("content", ["\ud800", 0, ["not", "text"],
                                     "x" * 1_048_577, "😀" * 300_000])
async def test_invalid_provider_text_rejects_turn_but_records_usage(content):
    runtime = ChatRuntime()
    provider = _mock_provider(content=content, usage=Usage(prompt_tokens=12, completion_tokens=8, total_tokens=20))
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")

    with pytest.raises(ChatError):
        await runtime.ask("hello", session_id="bad-text")
    session = runtime._sessions.get("bad-text")
    assert session.messages == []
    assert session.total_prompt_tokens == 12
    assert session.total_completion_tokens == 8
    assert runtime._budget.get_provider_usage("ollama").total_tokens == 20


async def test_invalid_provider_text_without_usage_charges_reserved_completion():
    runtime = ChatRuntime()
    provider = _mock_provider(content="\ud800", usage=None)
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")

    with pytest.raises(ChatError):
        await runtime.ask("hello", session_id="bad-text-no-usage", max_tokens=17)
    session = runtime._sessions.get("bad-text-no-usage")
    assert session.messages == []
    assert session.total_completion_tokens == 17
    assert runtime._budget.get_provider_usage("ollama").completion_tokens == 17


@pytest.mark.parametrize("kind", ["none", "mapping", "missing_calls", "bad_finish"])
async def test_malformed_provider_result_is_rejected_and_charged(kind):
    runtime = ChatRuntime()
    provider = _mock_provider()
    if kind == "none":
        provider.chat_completion.return_value = None
    elif kind == "mapping":
        provider.chat_completion.return_value = {"content": "untrusted"}
    elif kind == "missing_calls":
        provider.chat_completion.return_value.tool_calls = None
    else:
        provider.chat_completion.return_value.finish_reason = "stop"
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")

    with pytest.raises(ChatError):
        await runtime.ask("hello", session_id="bad-object", max_tokens=17)
    session = runtime._sessions.get("bad-object")
    assert session.messages == []
    assert session.total_completion_tokens == 17
    assert runtime._budget.get_provider_usage("ollama").completion_tokens == 17


async def test_malformed_provider_result_keeps_valid_reported_usage():
    runtime = ChatRuntime()
    provider = _mock_provider(usage=Usage(prompt_tokens=12, completion_tokens=8, total_tokens=20))
    provider.chat_completion.return_value.tool_calls = None
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")
    with pytest.raises(ChatError):
        await runtime.ask("hello", session_id="bad-object-reported", max_tokens=17)
    session = runtime._sessions.get("bad-object-reported")
    assert session.messages == []
    assert session.total_prompt_tokens == 12
    assert session.total_completion_tokens == 8


@pytest.mark.parametrize("field", ["tool_calls", "finish_reason", "content"])
async def test_unreadable_provider_response_field_is_rejected_and_charged(field):
    class BrokenResult(CompletionResult):
        def __getattribute__(self, name):
            if name == field:
                raise RuntimeError("unreadable response field")
            return super().__getattribute__(name)

    runtime = ChatRuntime()
    provider = _mock_provider()
    provider.chat_completion.return_value = BrokenResult(
        content="hello", usage=Usage(prompt_tokens=12, completion_tokens=8, total_tokens=20)
    )
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "model")
    with pytest.raises(ChatError):
        await runtime.ask("hello", session_id="unreadable-response")
    session = runtime._sessions.get("unreadable-response")
    assert session.messages == []
    assert session.total_prompt_tokens == 12
    assert session.total_completion_tokens == 8
    assert runtime._budget.get_provider_usage("ollama").total_tokens == 20


async def test_unreadable_usage_counter_preserves_other_counter_and_records_usage():
    class BrokenUsage:
        completion_tokens = 8

        @property
        def prompt_tokens(self):
            raise RuntimeError("unreadable usage")

    runtime = ChatRuntime()
    provider = _mock_provider(usage=BrokenUsage())
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "model")
    result = await runtime.ask("hello", session_id="unreadable-usage")
    assert result.completion_tokens == 8
    assert runtime._sessions.get("unreadable-usage").total_completion_tokens == 8
    assert runtime._budget.get_provider_usage("ollama").completion_tokens == 8


async def test_truncated_answer_is_identified_in_mcp_response():
    from operator_core.mcp.tools import handle_ask_model

    runtime = ChatRuntime()
    provider = _mock_provider(content="partial answer")
    provider.chat_completion.return_value.finish_reason = FinishReason.LENGTH
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")

    result = await handle_ask_model(runtime, {"prompt": "hi", "session_id": "truncated"})
    assert result["content"][0]["text"] == (
        "Response was truncated. Try asking for a shorter answer."
    )
    assert result["content"][1]["text"] == "partial answer"
    assert result["metadata"]["finish_reason"] == "length"
    assert runtime._sessions.get("truncated").messages[-1].content == "partial answer"


async def test_close_attempts_all_providers_and_retains_failures():
    runtime = ChatRuntime()
    broken = _mock_provider()
    broken.close.side_effect = RuntimeError("close failed")
    healthy = _mock_provider()
    runtime._providers = {"broken": (broken, "one"), "healthy": (healthy, "two")}

    with pytest.raises(RuntimeError, match="close failed"):
        await runtime.close()
    broken.close.assert_awaited_once()
    healthy.close.assert_awaited_once()
    assert set(runtime._providers) == {"broken"}

    broken.close.side_effect = None
    await runtime.close()
    assert runtime._providers == {}


async def test_self_cancelled_provider_close_is_reported_as_failure_and_retained():
    runtime = ChatRuntime()
    broken = _mock_provider()
    broken.close.side_effect = asyncio.CancelledError
    healthy = _mock_provider()
    runtime._providers = {"broken": (broken, "one"), "healthy": (healthy, "two")}

    with pytest.raises(RuntimeError, match="Provider cleanup was cancelled"):
        await runtime.close()
    broken.close.assert_awaited_once()
    healthy.close.assert_awaited_once()
    assert set(runtime._providers) == {"broken"}
    broken.close.side_effect = None
    await runtime.close()
    assert runtime._providers == {}


async def test_caller_cancellation_wins_over_self_cancelled_provider_cleanup():
    runtime = ChatRuntime()
    broken = _mock_provider()
    broken.close.side_effect = asyncio.CancelledError
    healthy = _mock_provider()
    entered, release = asyncio.Event(), asyncio.Event()

    async def slow_close():
        entered.set()
        await release.wait()

    healthy.close.side_effect = slow_close
    runtime._providers = {"broken": (broken, "one"), "healthy": (healthy, "two")}
    task = asyncio.create_task(runtime.close())
    await entered.wait()
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert set(runtime._providers) == {"broken"}


@pytest.mark.parametrize("cancel_close", [False, True])
async def test_close_waits_for_inflight_request_and_rejects_new_requests(cancel_close):
    from operator_core.mcp.tools import handle_ask_model

    runtime = ChatRuntime()
    provider = _mock_provider()
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_completion(**_kwargs):
        started.set()
        await release.wait()
        return CompletionResult(content="finished", finish_reason=FinishReason.STOP)

    provider.chat_completion.side_effect = slow_completion
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")
    ask_task = asyncio.create_task(runtime.ask("first", session_id="first"))
    close_task = None
    try:
        await started.wait()
        close_task = asyncio.create_task(runtime.close())
        await asyncio.sleep(0)
        provider.close.assert_not_awaited()
        result = await asyncio.wait_for(
            handle_ask_model(runtime, {"prompt": "late", "session_id": "late"}), timeout=0.5
        )
        assert result["metadata"]["error_code"] == "RUNTIME_CLOSED"
        assert result["content"][0]["text"] == "Chat error: Chat service is closed."
        if cancel_close:
            close_task.cancel()
            await asyncio.sleep(0)
            close_task.cancel()
            await asyncio.sleep(0)
            assert not close_task.done()
            provider.close.assert_not_awaited()
        release.set()
        assert (await ask_task).text == "finished"
        if cancel_close:
            with pytest.raises(asyncio.CancelledError):
                await close_task
        else:
            await close_task
        provider.close.assert_awaited_once()
        with pytest.raises(ChatError) as exc:
            await runtime.ask("after close")
        assert exc.value.code == "RUNTIME_CLOSED"
    finally:
        release.set()
        await asyncio.gather(ask_task, *([close_task] if close_task else []), return_exceptions=True)


async def test_close_drains_requests_already_queued_for_the_same_session():
    runtime = ChatRuntime()
    provider = _mock_provider()
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def complete(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await release.wait()
        return CompletionResult(content=f"answer {calls}", finish_reason=FinishReason.STOP)

    provider.chat_completion.side_effect = complete
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "model")
    first = asyncio.create_task(runtime.ask("first", session_id="shared"))
    second = close_task = None
    try:
        await entered.wait()
        second = asyncio.create_task(runtime.ask("second", session_id="shared"))
        await asyncio.sleep(0)
        assert runtime._active_requests == 2
        close_task = asyncio.create_task(runtime.close())
        await asyncio.sleep(0)
        provider.close.assert_not_awaited()
        release.set()
        assert (await first).text == "answer 1"
        assert (await second).text == "answer 2"
        await close_task
        provider.close.assert_awaited_once()
    finally:
        release.set()
        tasks = [task for task in (first, second, close_task) if task is not None]
        await asyncio.gather(*tasks, return_exceptions=True)


async def test_concurrent_close_calls_do_not_close_provider_twice():
    runtime = ChatRuntime()
    provider = _mock_provider()
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_close():
        started.set()
        await release.wait()

    provider.close.side_effect = slow_close
    runtime._providers = {"model": (provider, "model")}
    first = asyncio.create_task(runtime.close())
    second = None
    try:
        await started.wait()
        second = asyncio.create_task(runtime.close())
        await asyncio.sleep(0.05)
        assert provider.close.await_count == 1
        release.set()
        await asyncio.gather(first, second)
        assert provider.close.await_count == 1
    finally:
        release.set()
        await asyncio.gather(first, *([second] if second else []), return_exceptions=True)


async def test_provider_usage_normalization_preserves_valid_accounting():
    from operator_core.provider.anthropic import AnthropicProvider

    response = AnthropicProvider(api_key="test")._parse_response({
        "content": [{"type": "text", "text": "response"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 42, "output_tokens": "invalid"},
    }, 0)
    provider = _mock_provider()
    provider.chat_completion.return_value = response
    runtime = ChatRuntime()
    runtime._providers["ollama/qwen2.5-coder:14b"] = (provider, "model")
    result = await runtime.ask("hi")
    assert result.prompt_tokens == 42
    assert result.completion_tokens > 0


async def test_close_finishes_all_providers_when_repeatedly_cancelled():
    runtime = ChatRuntime()
    started = asyncio.Event()
    release = asyncio.Event()
    first = _mock_provider()
    second = _mock_provider()

    async def slow_close():
        started.set()
        await release.wait()

    first.close.side_effect = slow_close
    runtime._providers = {"first": (first, "one"), "second": (second, "two")}
    task = asyncio.create_task(runtime.close())
    await started.wait()
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    first.close.assert_awaited_once()
    second.close.assert_awaited_once()
    assert runtime._providers == {}


class TestBudgetRejectDoesNotMutateSession:
    """P0 test: budget rejection must not leave stale user messages."""

    async def test_request_budget_reject_no_session_mutation(self):
        """If request budget rejects, session message count must not change."""
        runtime = ChatRuntime(
            budget_policy=BudgetPolicy(
                request_budget=RequestBudget(max_prompt_bytes=10),
            ),
        )

        # Inject a mock provider
        mock_prov = _mock_provider()
        runtime._providers["ollama/qwen2.5-coder:14b"] = (mock_prov, "qwen2.5-coder:14b")

        # First call: small prompt (fits)
        result = await runtime.ask("hi", session_id="s1")
        assert result.text == "hello"

        # Check session has 2 messages (user + assistant)
        session = runtime._sessions.get("s1")
        assert session is not None
        assert len(session.messages) == 2

        # Second call: huge prompt (exceeds 10 byte limit)
        with pytest.raises(BudgetExceededError) as exc_info:
            await runtime.ask("x" * 100, session_id="s1")

        assert "REQUEST" in exc_info.value.code

        # Session must still have exactly 2 messages (no stale user msg)
        assert len(session.messages) == 2

    async def test_invalid_arguments_are_rejected_before_provider_use(self):
        runtime = ChatRuntime()
        mock_prov = _mock_provider()
        runtime._providers["ollama/qwen2.5-coder:14b"] = (mock_prov, "qwen2.5-coder:14b")

        invalid_calls = [
            {"prompt": "hi", "session_id": ["unhashable"]},
            {"prompt": "hi", "session_id": "x" * 257},
            {"prompt": ["not text"]},
            {"prompt": "hi", "system": ["not text"]},
            {"prompt": "hi", "provider": ["not text"]},
            {"prompt": "hi", "model": ["not text"]},
            {"prompt": "hi", "temperature": 3.0},
        ]
        for kwargs in invalid_calls:
            with pytest.raises(ChatError) as exc_info:
                await runtime.ask(**kwargs)
            assert exc_info.value.code == "INVALID_ARGS"

        assert runtime._sessions.count == 0
        mock_prov.chat_completion.assert_not_awaited()

    async def test_full_busy_session_store_rejects_new_session(self):
        runtime = ChatRuntime()
        runtime._sessions.max_sessions = 1
        mock_prov = _mock_provider()
        runtime._providers["ollama/qwen2.5-coder:14b"] = (mock_prov, "qwen2.5-coder:14b")
        _, lock = await runtime._sessions.get_or_create("busy")
        await lock.acquire()
        try:
            with pytest.raises(SessionCapacityError):
                await runtime.ask("hi", session_id="overflow")
            assert runtime._sessions.count == 1
            mock_prov.chat_completion.assert_not_awaited()
        finally:
            lock.release()

    async def test_session_budget_reject_no_mutation(self):
        """If session budget rejects, no new user message should be added."""
        runtime = ChatRuntime(
            budget_policy=BudgetPolicy(
                session_budget=SessionBudget(max_total_tokens=50, max_turns=100),
            ),
        )

        mock_prov = _mock_provider(
            usage=Usage(prompt_tokens=30, completion_tokens=25, total_tokens=55),
        )
        runtime._providers["ollama/qwen2.5-coder:14b"] = (mock_prov, "qwen2.5-coder:14b")

        # First call uses 55 tokens (over 50 limit after recording)
        result = await runtime.ask("hi", session_id="s2")
        assert result.text == "hello"
        assert mock_prov.chat_completion.await_args.kwargs["max_tokens"] < 50

        session = runtime._sessions.get("s2")
        msg_count_after_first = len(session.messages)

        # Second call should fail budget check (55 >= 50)
        with pytest.raises(BudgetExceededError):
            await runtime.ask("another question", session_id="s2")

        # No new messages added
        assert len(session.messages) == msg_count_after_first

    async def test_session_budget_rejects_prompt_without_response_room(self):
        runtime = ChatRuntime(budget_policy=BudgetPolicy(
            session_budget=SessionBudget(max_total_tokens=10, max_turns=100)))
        mock_prov = _mock_provider()
        runtime._providers["ollama/qwen2.5-coder:14b"] = (mock_prov, "qwen2.5-coder:14b")

        with pytest.raises(BudgetExceededError):
            await runtime.ask("x" * 100, session_id="no-room")
        mock_prov.chat_completion.assert_not_awaited()
        assert runtime._sessions.get("no-room").messages == []


class TestConcurrentSessionSerialization:
    """P0 test: concurrent asks on same session must serialize."""

    async def test_concurrent_asks_ordered(self):
        """Two concurrent asks on same session produce correct ordering."""
        call_order = []

        async def slow_completion(messages, **kwargs):
            # Record which prompt was sent
            user_msgs = [m.content for m in messages if m.role == "user"]
            call_order.append(user_msgs[-1] if user_msgs else "?")
            # Simulate latency to allow interleaving
            await asyncio.sleep(0.05)
            return CompletionResult(
                content=f"reply to {user_msgs[-1]}",
                finish_reason=FinishReason.STOP,
                usage=Usage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            )

        mock_prov = AsyncMock()
        mock_prov.chat_completion = slow_completion
        mock_prov.close = AsyncMock()

        runtime = ChatRuntime()
        runtime._providers["ollama/qwen2.5-coder:14b"] = (
            mock_prov,
            "qwen2.5-coder:14b",
        )

        # Launch two asks concurrently on same session
        r1, r2 = await asyncio.gather(
            runtime.ask("first", session_id="concurrent-test"),
            runtime.ask("second", session_id="concurrent-test"),
        )

        # Both should complete
        assert "first" in r1.text or "second" in r1.text
        assert "first" in r2.text or "second" in r2.text

        # Messages must not be interleaved: should be
        # user1, assistant1, user2, assistant2
        session = runtime._sessions.get("concurrent-test")
        assert session is not None
        messages = session.messages
        assert len(messages) == 4

        # Verify alternating user/assistant pattern
        assert messages[0].role == "user"
        assert messages[1].role == "assistant"
        assert messages[2].role == "user"
        assert messages[3].role == "assistant"

        # Verify each assistant follows its user
        assert messages[1].content == f"reply to {messages[0].content}"
        assert messages[3].content == f"reply to {messages[2].content}"

    async def test_reset_waits_for_queued_asks_and_new_asks_use_live_session(self):
        started = [asyncio.Event() for _ in range(3)]
        releases = [asyncio.Event() for _ in range(3)]
        active_calls = 0
        max_active_calls = 0
        call_index = 0

        async def controlled_completion(messages, **kwargs):
            nonlocal active_calls, max_active_calls, call_index
            index = call_index
            call_index += 1
            active_calls += 1
            max_active_calls = max(max_active_calls, active_calls)
            started[index].set()
            await releases[index].wait()
            active_calls -= 1
            return CompletionResult(
                content=f"reply-{index}",
                finish_reason=FinishReason.STOP,
                usage=Usage(prompt_tokens=2, completion_tokens=2, total_tokens=4),
            )

        mock_prov = AsyncMock()
        mock_prov.chat_completion = controlled_completion
        mock_prov.close = AsyncMock()
        runtime = ChatRuntime()
        runtime._providers["ollama/qwen2.5-coder:14b"] = (
            mock_prov,
            "qwen2.5-coder:14b",
        )

        first = asyncio.create_task(runtime.ask("first", session_id="reset-race"))
        await started[0].wait()
        second = asyncio.create_task(runtime.ask("second", session_id="reset-race"))
        await asyncio.sleep(0)
        assert runtime._sessions._active_leases["reset-race"] == 2

        reset = asyncio.create_task(runtime.reset_session("reset-race"))
        await asyncio.sleep(0)
        assert not reset.done()

        releases[0].set()
        await started[1].wait()
        third = asyncio.create_task(runtime.ask("third", session_id="reset-race"))
        await asyncio.sleep(0)
        assert not started[2].is_set()
        assert not reset.done()

        releases[1].set()
        await first
        await second
        assert await reset is True

        await started[2].wait()
        session = runtime._sessions.get("reset-race")
        assert session is not None
        assert session.messages == []
        releases[2].set()
        await third
        assert [message.content for message in session.messages if message.role == "user"] == [
            "third"
        ]
        assert max_active_calls == 1


class TestMissingUsageAccounting:
    """P0 test: provider returning no usage must still count tokens."""

    async def test_missing_usage_estimates_completion_tokens(self):
        """When provider returns usage=None, completion tokens must be estimated."""
        runtime = ChatRuntime()

        # Provider returns no usage
        response_text = "a" * 350  # ~100 tokens at 3.5 bytes/token
        mock_prov = _mock_provider(content=response_text, usage=None)
        runtime._providers["ollama/qwen2.5-coder:14b"] = (mock_prov, "qwen2.5-coder:14b")

        result = await runtime.ask("hi", session_id="no-usage-test")

        # completion_tokens must be > 0 (estimated from response text)
        assert result.completion_tokens > 0

        # Provider usage must also be recorded
        provider_usage = runtime._budget.get_provider_usage("ollama")
        assert provider_usage.completion_tokens > 0
        assert provider_usage.prompt_tokens > 0

    async def test_with_usage_uses_actual_values(self):
        """When provider returns usage, actual values should be used."""
        runtime = ChatRuntime()

        mock_prov = _mock_provider(
            content="response",
            usage=Usage(prompt_tokens=42, completion_tokens=17, total_tokens=59),
        )
        runtime._providers["ollama/qwen2.5-coder:14b"] = (mock_prov, "qwen2.5-coder:14b")

        result = await runtime.ask("hi", session_id="with-usage-test")

        assert result.prompt_tokens == 42
        assert result.completion_tokens == 17

    async def test_implausible_provider_usage_cannot_poison_future_session_budget(self):
        runtime = ChatRuntime()
        mock_prov = _mock_provider(
            content="ok",
            usage=Usage(prompt_tokens=5_000_000, completion_tokens=5_000_000, total_tokens=10_000_000),
        )
        runtime._providers["ollama/qwen2.5-coder:14b"] = (mock_prov, "qwen2.5-coder:14b")

        first = await runtime.ask("hi", session_id="usage-poison")
        second = await runtime.ask("again", session_id="usage-poison")

        assert first.prompt_tokens < 100_000
        assert first.completion_tokens < 4_096
        assert second.session_id == "usage-poison"
        assert mock_prov.chat_completion.await_count == 2

    async def test_implausible_completion_usage_does_not_discard_plausible_prompt_usage(self):
        runtime = ChatRuntime()
        mock_prov = _mock_provider(
            content="ok",
            usage=Usage(prompt_tokens=42, completion_tokens=5_000_000, total_tokens=5_000_042),
        )
        runtime._providers["ollama/qwen2.5-coder:14b"] = (mock_prov, "qwen2.5-coder:14b")

        result = await runtime.ask("hi", session_id="mixed-usage")

        assert result.prompt_tokens == 42
        assert result.completion_tokens < 4_096

    async def test_implausible_prompt_usage_does_not_discard_plausible_completion_usage(self):
        runtime = ChatRuntime()
        mock_prov = _mock_provider(
            content="response",
            usage=Usage(prompt_tokens=5_000_000, completion_tokens=17, total_tokens=5_000_017),
        )
        runtime._providers["ollama/qwen2.5-coder:14b"] = (mock_prov, "qwen2.5-coder:14b")

        result = await runtime.ask("hi", session_id="mixed-usage-reverse")

        assert result.prompt_tokens < 100_000
        assert result.completion_tokens == 17

    @pytest.mark.parametrize(
        "usage",
        [
            Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            Usage(prompt_tokens=-100, completion_tokens=-100, total_tokens=-200),
        ],
    )
    async def test_untrusted_low_usage_cannot_bypass_session_budget(self, usage):
        runtime = ChatRuntime(
            budget_policy=BudgetPolicy(
                session_budget=SessionBudget(max_total_tokens=10, max_turns=100),
            ),
        )
        mock_prov = _mock_provider(content="x" * 200, usage=usage)
        runtime._providers["ollama/qwen2.5-coder:14b"] = (mock_prov, "qwen2.5-coder:14b")

        result = await runtime.ask("hi", session_id="untrusted-usage")

        assert result.completion_tokens > 0
        with pytest.raises(BudgetExceededError):
            await runtime.ask("another turn", session_id="untrusted-usage")
        assert mock_prov.chat_completion.await_count == 1
