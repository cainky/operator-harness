"""Budget enforcement for chat runtime."""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import BudgetExceededError, ChatError
from .session import SessionState

# Approximate cost per 1M tokens (USD). Conservative defaults.
# Users can override via config.
DEFAULT_PRICE_TABLE: dict[str, dict[str, float]] = {
    "openai": {"prompt": 2.50, "completion": 10.00},  # gpt-4o pricing
    "anthropic": {"prompt": 3.00, "completion": 15.00},  # claude-3.5-sonnet pricing
    "ollama": {"prompt": 0.0, "completion": 0.0},  # local = free
}


def _validate_count(value: object, name: str, *, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        qualifier = "positive" if minimum == 1 else "non-negative"
        raise ValueError(f"{name} must be a {qualifier} integer")


def _check_budget_config(budget: object, expected: type) -> None:
    try:
        if not isinstance(budget, expected):
            raise ValueError("unexpected budget type")
        expected._validate(budget)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ChatError("Chat budget configuration is invalid.", code="INVALID_BUDGET_CONFIG") from exc


@dataclass
class RequestBudget:
    """Per-request limits."""

    max_prompt_bytes: int = 100_000  # ~25k tokens
    max_response_tokens: int = 4096

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        _validate_count(self.max_prompt_bytes, "max_prompt_bytes")
        _validate_count(self.max_response_tokens, "max_response_tokens", minimum=1)


@dataclass
class SessionBudget:
    """Per-session limits."""

    max_total_tokens: int = 500_000
    max_turns: int = 100

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        _validate_count(self.max_total_tokens, "max_total_tokens")
        _validate_count(self.max_turns, "max_turns")


@dataclass
class ProviderBudget:
    """Per-provider cumulative token cap."""

    max_total_tokens: int = 2_000_000  # ~$5-20 depending on model
    warn_at_tokens: int = 1_500_000
    price_table: dict[str, float] = field(
        default_factory=lambda: {"prompt": 0.0, "completion": 0.0}
    )

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        _validate_count(self.max_total_tokens, "max_total_tokens")
        _validate_count(self.warn_at_tokens, "warn_at_tokens")


@dataclass
class ProviderUsage:
    """Cumulative usage counter for a provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def estimated_cost_usd(self, price_table: dict[str, float]) -> float:
        """Estimate cost in USD using price-per-1M-tokens table."""
        prompt_cost = (self.prompt_tokens / 1_000_000) * price_table.get("prompt", 0.0)
        completion_cost = (self.completion_tokens / 1_000_000) * price_table.get("completion", 0.0)
        return prompt_cost + completion_cost


class BudgetPolicy:
    """Enforces budget limits across requests, sessions, and providers."""

    def __init__(
        self,
        request_budget: RequestBudget | None = None,
        session_budget: SessionBudget | None = None,
        provider_budgets: dict[str, ProviderBudget] | None = None,
    ) -> None:
        self.request = request_budget if request_budget is not None else RequestBudget()
        self.session = session_budget if session_budget is not None else SessionBudget()
        self._provider_budgets = dict(provider_budgets) if provider_budgets is not None else {}
        _check_budget_config(self.request, RequestBudget)
        _check_budget_config(self.session, SessionBudget)
        for budget in self._provider_budgets.values():
            _check_budget_config(budget, ProviderBudget)
        self._provider_usage: dict[str, ProviderUsage] = {}
        # Tokens promised to in-flight calls. Counted by check_provider so concurrent
        # asks cannot all pass the cap check before any of them records usage.
        self._reserved_tokens: dict[str, int] = {}

    def check_request(self, prompt_bytes: int) -> None:
        """Check per-request limits. Raises BudgetExceededError if over."""
        _validate_count(prompt_bytes, "prompt_bytes")
        _check_budget_config(self.request, RequestBudget)
        if prompt_bytes > self.request.max_prompt_bytes:
            raise BudgetExceededError(
                f"Prompt size {prompt_bytes} bytes exceeds limit "
                f"of {self.request.max_prompt_bytes} bytes",
                budget_type="request",
            )

    def check_session(self, session: SessionState) -> None:
        """Check per-session limits. Raises BudgetExceededError if over."""
        _check_budget_config(self.session, SessionBudget)
        total = session.total_prompt_tokens + session.total_completion_tokens
        if total >= self.session.max_total_tokens:
            raise BudgetExceededError(
                f"Session {session.session_id} used {total} tokens, "
                f"limit is {self.session.max_total_tokens}",
                budget_type="session",
            )
        if session.turn_count >= self.session.max_turns:
            raise BudgetExceededError(
                f"Session {session.session_id} reached {session.turn_count} turns, "
                f"limit is {self.session.max_turns}",
                budget_type="session",
            )

    def session_response_limit(self, session: SessionState, prompt_tokens: int) -> int:
        """Return the remaining response allowance after the estimated prompt."""
        _validate_count(prompt_tokens, "prompt_tokens")
        self.check_session(session)
        remaining = (self.session.max_total_tokens - session.total_prompt_tokens
                     - session.total_completion_tokens - prompt_tokens)
        if remaining < 1:
            raise BudgetExceededError(
                f"Session {session.session_id} has no token budget left for a response "
                f"after an estimated {prompt_tokens} prompt tokens",
                budget_type="session",
            )
        return remaining

    def check_provider(
        self,
        provider_name: str,
        planned_tokens: int = 0,
    ) -> str | None:
        """Check per-provider limits including planned usage for this call.

        Args:
            provider_name: Provider key (e.g. "ollama", "openai").
            planned_tokens: Estimated tokens this call will consume
                (prompt estimate + max_tokens for completion). Used to
                reject calls that would overshoot the hard cap.

        Returns:
            None if OK, "warn" if approaching limit.
            Raises BudgetExceededError if over hard cap.
        """
        _validate_count(planned_tokens, "planned_tokens")
        if provider_name not in self._provider_budgets:
            return None
        budget = self._provider_budgets[provider_name]
        _check_budget_config(budget, ProviderBudget)

        usage = self._provider_usage.get(provider_name, ProviderUsage())
        projected = (
            usage.total_tokens + self._reserved_tokens.get(provider_name, 0) + planned_tokens
        )
        if projected >= budget.max_total_tokens:
            raise BudgetExceededError(
                f"Provider {provider_name} used {usage.total_tokens} tokens "
                f"(+{planned_tokens} planned), "
                f"hard cap is {budget.max_total_tokens}",
                budget_type="provider",
            )
        if projected >= budget.warn_at_tokens:
            return "warn"
        return None

    def reserve_provider(self, provider_name: str, planned_tokens: int) -> str | None:
        """check_provider() then hold planned_tokens until release_provider().

        There is no await between the check and the reservation, so on a single event
        loop concurrent callers are serialized through the cap.
        """
        warning = self.check_provider(provider_name, planned_tokens=planned_tokens)
        if planned_tokens:
            self._reserved_tokens[provider_name] = (
                self._reserved_tokens.get(provider_name, 0) + planned_tokens
            )
        return warning

    def release_provider(self, provider_name: str, planned_tokens: int) -> None:
        """Release a reservation made by reserve_provider()."""
        _validate_count(planned_tokens, "planned_tokens")
        held = self._reserved_tokens.get(provider_name, 0)
        if planned_tokens > held:
            raise ValueError("cannot release more than the held provider reservation")
        left = held - planned_tokens
        if left:
            self._reserved_tokens[provider_name] = left
        else:
            self._reserved_tokens.pop(provider_name, None)

    def record_usage(
        self,
        provider_name: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        """Record token usage for a provider."""
        _validate_count(prompt_tokens, "prompt_tokens")
        _validate_count(completion_tokens, "completion_tokens")
        if provider_name not in self._provider_usage:
            self._provider_usage[provider_name] = ProviderUsage()
        usage = self._provider_usage[provider_name]
        usage.prompt_tokens += prompt_tokens
        usage.completion_tokens += completion_tokens

    def get_provider_usage(self, provider_name: str) -> ProviderUsage:
        """Get a snapshot of current usage for a provider."""
        usage = self._provider_usage.get(provider_name, ProviderUsage())
        return ProviderUsage(usage.prompt_tokens, usage.completion_tokens)

    def get_all_usage(self) -> dict[str, ProviderUsage]:
        """Get usage snapshots for all providers."""
        return {name: self.get_provider_usage(name) for name in self._provider_usage}


__all__ = [
    "BudgetExceededError",
    "BudgetPolicy",
    "DEFAULT_PRICE_TABLE",
    "ProviderBudget",
    "ProviderUsage",
    "RequestBudget",
    "SessionBudget",
]
