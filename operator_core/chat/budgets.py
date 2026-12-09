"""Budget enforcement for chat runtime."""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import BudgetExceededError
from .session import SessionState

# Approximate cost per 1M tokens (USD). Conservative defaults.
# Users can override via config.
DEFAULT_PRICE_TABLE: dict[str, dict[str, float]] = {
    "openai": {"prompt": 2.50, "completion": 10.00},  # gpt-4o pricing
    "anthropic": {"prompt": 3.00, "completion": 15.00},  # claude-3.5-sonnet pricing
    "ollama": {"prompt": 0.0, "completion": 0.0},  # local = free
}


@dataclass
class RequestBudget:
    """Per-request limits."""

    max_prompt_bytes: int = 100_000  # ~25k tokens
    max_response_tokens: int = 4096


@dataclass
class SessionBudget:
    """Per-session limits."""

    max_total_tokens: int = 500_000
    max_turns: int = 100


@dataclass
class ProviderBudget:
    """Per-provider rolling spend cap."""

    max_total_tokens: int = 2_000_000  # ~$5-20 depending on model
    warn_at_tokens: int = 1_500_000
    price_table: dict[str, float] = field(
        default_factory=lambda: {"prompt": 0.0, "completion": 0.0}
    )


@dataclass
class ProviderUsage:
    """Rolling usage counter for a provider."""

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
        self.request = request_budget or RequestBudget()
        self.session = session_budget or SessionBudget()
        self._provider_budgets = provider_budgets or {}
        self._provider_usage: dict[str, ProviderUsage] = {}
        # Tokens promised to in-flight calls. Counted by check_provider so concurrent
        # asks cannot all pass the cap check before any of them records usage.
        self._reserved_tokens: dict[str, int] = {}

    def check_request(self, prompt_bytes: int) -> None:
        """Check per-request limits. Raises BudgetExceededError if over."""
        if prompt_bytes > self.request.max_prompt_bytes:
            raise BudgetExceededError(
                f"Prompt size {prompt_bytes} bytes exceeds limit "
                f"of {self.request.max_prompt_bytes} bytes",
                budget_type="request",
            )

    def check_session(self, session: SessionState) -> None:
        """Check per-session limits. Raises BudgetExceededError if over."""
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
        budget = self._provider_budgets.get(provider_name)
        if not budget:
            return None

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
        self._reserved_tokens[provider_name] = (
            self._reserved_tokens.get(provider_name, 0) + planned_tokens
        )
        return warning

    def release_provider(self, provider_name: str, planned_tokens: int) -> None:
        """Release a reservation made by reserve_provider()."""
        left = self._reserved_tokens.get(provider_name, 0) - planned_tokens
        self._reserved_tokens[provider_name] = max(left, 0)

    def record_usage(
        self,
        provider_name: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        """Record token usage for a provider."""
        if provider_name not in self._provider_usage:
            self._provider_usage[provider_name] = ProviderUsage()
        usage = self._provider_usage[provider_name]
        usage.prompt_tokens += prompt_tokens
        usage.completion_tokens += completion_tokens

    def get_provider_usage(self, provider_name: str) -> ProviderUsage:
        """Get current usage for a provider."""
        return self._provider_usage.get(provider_name, ProviderUsage())

    def get_all_usage(self) -> dict[str, ProviderUsage]:
        """Get usage for all providers."""
        return dict(self._provider_usage)


__all__ = [
    "BudgetExceededError",
    "BudgetPolicy",
    "DEFAULT_PRICE_TABLE",
    "ProviderBudget",
    "ProviderUsage",
    "RequestBudget",
    "SessionBudget",
]
