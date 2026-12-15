"""Tests for ChatRuntime: concurrency, budget ordering, usage accounting."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from operator_core.chat.budgets import BudgetPolicy, RequestBudget, SessionBudget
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

        session = runtime._sessions.get("s2")
        msg_count_after_first = len(session.messages)

        # Second call should fail budget check (55 >= 50)
        with pytest.raises(BudgetExceededError):
            await runtime.ask("another question", session_id="s2")

        # No new messages added
        assert len(session.messages) == msg_count_after_first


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
        assert [message.content for message in session.messages if message.role == "user"] == [
            "third"
        ]
        releases[2].set()
        await third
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
