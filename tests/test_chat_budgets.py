"""Tests for chat budget enforcement."""

import pytest

from operator_core.chat.budgets import (
    BudgetPolicy,
    ProviderBudget,
    ProviderUsage,
    RequestBudget,
    SessionBudget,
)
from operator_core.chat.errors import BudgetExceededError
from operator_core.chat.session import SessionState


@pytest.mark.parametrize("budget_type,field", [
    (RequestBudget, "max_prompt_bytes"), (RequestBudget, "max_response_tokens"),
    (SessionBudget, "max_total_tokens"), (SessionBudget, "max_turns"),
    (ProviderBudget, "max_total_tokens"), (ProviderBudget, "warn_at_tokens"),
])
@pytest.mark.parametrize("value", [-1, True, 1.5, float("nan"), float("inf")])
def test_budget_limits_reject_invalid_values(budget_type, field, value):
    with pytest.raises(ValueError, match=field):
        budget_type(**{field: value})


def test_zero_limits_are_supported_except_response_tokens():
    RequestBudget(max_prompt_bytes=0)
    SessionBudget(max_total_tokens=0, max_turns=0)
    ProviderBudget(max_total_tokens=0, warn_at_tokens=0)
    with pytest.raises(ValueError, match="max_response_tokens"):
        RequestBudget(max_response_tokens=0)


def test_falsy_budget_instances_are_not_replaced_or_skipped():
    class FalsyRequest(RequestBudget):
        def __bool__(self):
            return False

    class FalsySession(SessionBudget):
        def __bool__(self):
            return False

    class FalsyProvider(ProviderBudget):
        def __bool__(self):
            return False

    request = FalsyRequest(max_prompt_bytes=0)
    session = FalsySession(max_turns=0)
    provider = FalsyProvider(max_total_tokens=0)
    policy = BudgetPolicy(request_budget=request, session_budget=session,
                          provider_budgets={"openai": provider})
    assert policy.request is request
    assert policy.session is session
    with pytest.raises(BudgetExceededError):
        policy.check_request(1)
    with pytest.raises(BudgetExceededError):
        policy.check_session(SessionState(session_id="test"))
    with pytest.raises(BudgetExceededError):
        policy.check_provider("openai", planned_tokens=1)


def test_provider_budget_mapping_is_copied():
    budgets = {"openai": ProviderBudget(max_total_tokens=0)}
    policy = BudgetPolicy(provider_budgets=budgets)
    budgets.clear()
    with pytest.raises(BudgetExceededError):
        policy.check_provider("openai", planned_tokens=1)


def test_subclass_cannot_skip_budget_validation():
    from operator_core.chat.errors import ChatError

    class UncheckedProvider(ProviderBudget):
        def _validate(self):
            pass

    with pytest.raises(ChatError, match="budget configuration is invalid"):
        BudgetPolicy(provider_budgets={"openai": UncheckedProvider(max_total_tokens=float("nan"))})


@pytest.mark.parametrize("source", ["one", "all"])
def test_usage_views_cannot_modify_accounting(source):
    policy = BudgetPolicy(provider_budgets={
        "openai": ProviderBudget(max_total_tokens=100, warn_at_tokens=90),
    })
    policy.record_usage("openai", 40, 40)
    view = policy.get_provider_usage("openai") if source == "one" else policy.get_all_usage()["openai"]
    view.prompt_tokens = view.completion_tokens = 0
    with pytest.raises(BudgetExceededError):
        policy.check_provider("openai", planned_tokens=20)
    assert policy.get_provider_usage("openai").total_tokens == 80


@pytest.mark.parametrize("value", [-1, True, 1.5, float("nan"), float("inf")])
def test_usage_and_reservation_counts_reject_invalid_values(value):
    policy = BudgetPolicy()
    with pytest.raises(ValueError):
        policy.record_usage("openai", value, 0)
    with pytest.raises(ValueError):
        policy.check_provider("openai", planned_tokens=value)
    with pytest.raises(ValueError):
        policy.release_provider("openai", planned_tokens=value)


def test_reservation_cannot_release_more_than_is_held():
    policy = BudgetPolicy(provider_budgets={
        "openai": ProviderBudget(max_total_tokens=100, warn_at_tokens=90),
    })
    policy.reserve_provider("openai", 80)
    with pytest.raises(ValueError, match="reservation"):
        policy.release_provider("openai", 81)
    with pytest.raises(BudgetExceededError):
        policy.reserve_provider("openai", 20)
    policy.release_provider("openai", 80)
    assert "openai" not in policy._reserved_tokens


class TestRequestBudget:
    """Test per-request budget enforcement."""

    def test_request_within_limit(self):
        """Request under limit should pass."""
        policy = BudgetPolicy(request_budget=RequestBudget(max_prompt_bytes=1000))
        # Should not raise
        policy.check_request(500)

    def test_request_exceeds_limit(self):
        """Request over limit should raise."""
        policy = BudgetPolicy(request_budget=RequestBudget(max_prompt_bytes=1000))
        with pytest.raises(BudgetExceededError) as exc_info:
            policy.check_request(1500)
        assert "REQUEST" in exc_info.value.code

    def test_request_at_exact_limit(self):
        """Request at exact limit should pass."""
        policy = BudgetPolicy(request_budget=RequestBudget(max_prompt_bytes=1000))
        policy.check_request(1000)


class TestSessionBudget:
    """Test per-session budget enforcement."""

    def test_session_within_limit(self):
        """Session under limit should pass."""
        policy = BudgetPolicy(session_budget=SessionBudget(max_total_tokens=1000, max_turns=10))
        session = SessionState(session_id="test")
        session.total_prompt_tokens = 200
        session.total_completion_tokens = 300
        session.turn_count = 5

        # Should not raise
        policy.check_session(session)

    def test_session_token_limit_exceeded(self):
        """Must-have test: session token cap triggers clean error."""
        policy = BudgetPolicy(session_budget=SessionBudget(max_total_tokens=100, max_turns=100))
        session = SessionState(session_id="test")

        # First call: use 60 tokens
        session.record_usage(30, 30)
        policy.check_session(session)  # Should pass

        # Second call: use 60 more tokens -> total 120 > 100
        session.record_usage(30, 30)
        with pytest.raises(BudgetExceededError) as exc_info:
            policy.check_session(session)

        assert "SESSION" in exc_info.value.code
        assert exc_info.value.budget_type == "session"

    def test_session_turn_limit_exceeded(self):
        """Session turn cap should trigger clean error."""
        policy = BudgetPolicy(session_budget=SessionBudget(max_total_tokens=999999, max_turns=2))
        session = SessionState(session_id="test")
        session.turn_count = 2

        with pytest.raises(BudgetExceededError) as exc_info:
            policy.check_session(session)

        assert "SESSION" in exc_info.value.code


class TestProviderBudget:
    """Test per-provider budget enforcement."""

    def test_provider_within_limit(self):
        """Provider under limit returns None."""
        policy = BudgetPolicy(
            provider_budgets={
                "openai": ProviderBudget(max_total_tokens=10000, warn_at_tokens=8000)
            }
        )
        policy.record_usage("openai", 1000, 500)
        result = policy.check_provider("openai")
        assert result is None

    def test_provider_warning_threshold(self):
        """Provider at warn threshold returns 'warn'."""
        policy = BudgetPolicy(
            provider_budgets={
                "openai": ProviderBudget(max_total_tokens=10000, warn_at_tokens=5000)
            }
        )
        policy.record_usage("openai", 3000, 3000)
        result = policy.check_provider("openai")
        assert result == "warn"

    def test_provider_hard_cap_exceeded(self):
        """Provider over hard cap raises BudgetExceededError."""
        policy = BudgetPolicy(
            provider_budgets={
                "openai": ProviderBudget(max_total_tokens=1000, warn_at_tokens=800)
            }
        )
        policy.record_usage("openai", 600, 500)

        with pytest.raises(BudgetExceededError) as exc_info:
            policy.check_provider("openai")

        assert "PROVIDER" in exc_info.value.code

    def test_unknown_provider_passes(self):
        """Provider with no budget set should pass."""
        policy = BudgetPolicy(provider_budgets={})
        result = policy.check_provider("ollama")
        assert result is None

    def test_provider_precheck_with_planned_tokens(self):
        """Planned tokens should cause rejection before actual call."""
        policy = BudgetPolicy(
            provider_budgets={
                "openai": ProviderBudget(max_total_tokens=1000, warn_at_tokens=800)
            }
        )
        policy.record_usage("openai", 300, 200)  # 500 used

        # Without planned tokens: 500 < 1000 → pass
        result = policy.check_provider("openai", planned_tokens=0)
        assert result is None

        # With planned tokens: 500 + 600 = 1100 >= 1000 → reject
        with pytest.raises(BudgetExceededError) as exc_info:
            policy.check_provider("openai", planned_tokens=600)
        assert "PROVIDER" in exc_info.value.code

    def test_provider_precheck_warns_with_planned_tokens(self):
        """Planned tokens should trigger warning before reaching hard cap."""
        policy = BudgetPolicy(
            provider_budgets={
                "openai": ProviderBudget(max_total_tokens=10000, warn_at_tokens=5000)
            }
        )
        policy.record_usage("openai", 2000, 1000)  # 3000 used

        # Without planned: 3000 < 5000 → no warn
        assert policy.check_provider("openai") is None

        # With planned: 3000 + 2500 = 5500 >= 5000 → warn
        assert policy.check_provider("openai", planned_tokens=2500) == "warn"


class TestProviderUsage:
    """Test provider usage tracking."""

    def test_usage_accumulation(self):
        """Usage should accumulate across calls."""
        policy = BudgetPolicy()
        policy.record_usage("openai", 100, 50)
        policy.record_usage("openai", 200, 100)

        usage = policy.get_provider_usage("openai")
        assert usage.prompt_tokens == 300
        assert usage.completion_tokens == 150
        assert usage.total_tokens == 450

    def test_usage_separate_providers(self):
        """Each provider should track independently."""
        policy = BudgetPolicy()
        policy.record_usage("openai", 100, 50)
        policy.record_usage("anthropic", 200, 100)

        openai = policy.get_provider_usage("openai")
        anthropic = policy.get_provider_usage("anthropic")

        assert openai.total_tokens == 150
        assert anthropic.total_tokens == 300

    def test_unknown_provider_returns_zero(self):
        """Getting usage for unknown provider returns zero."""
        policy = BudgetPolicy()
        usage = policy.get_provider_usage("unknown")
        assert usage.total_tokens == 0

    def test_estimated_cost(self):
        """Cost estimation should use price table."""
        usage = ProviderUsage(prompt_tokens=1_000_000, completion_tokens=500_000)
        cost = usage.estimated_cost_usd({"prompt": 2.50, "completion": 10.00})
        # 1M * $2.50/M + 0.5M * $10/M = $2.50 + $5.00 = $7.50
        assert abs(cost - 7.50) < 0.01

    def test_get_all_usage(self):
        """get_all_usage returns all tracked providers."""
        policy = BudgetPolicy()
        policy.record_usage("openai", 100, 50)
        policy.record_usage("ollama", 200, 100)

        all_usage = policy.get_all_usage()
        assert "openai" in all_usage
        assert "ollama" in all_usage
        assert len(all_usage) == 2
