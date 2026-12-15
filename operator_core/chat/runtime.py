"""Chat runtime: stateless orchestrator for MCP chat completions.

Keeps MCP concerns completely separate from AgentEngine.
No tool execution, no policy engine — just chat + budgets + context.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterable

from operator_core.provider import (
    CompletionResult,
    LLMProvider,
    Message,
    normalize_provider_key,
)
from operator_core.provider.factory import create_provider

from .budgets import BudgetPolicy
from .context import estimate_messages_tokens, estimate_tokens, prune_messages
from .errors import ChatError, ProviderError
from .session import MAX_SESSION_ID_LENGTH, SessionStore

logger = logging.getLogger(__name__)

MAX_CACHED_PROVIDERS = 16


class ChatRuntime:
    """Orchestrates chat completions with context management and budgets.

    Not an agent — no tool dispatch, no step loop.  Just:
    1. Manage session history
    2. Prune context to fit limits
    3. Call provider
    4. Record usage + enforce budgets

    Concurrency: per-session asks are serialized via asyncio.Lock.
    Different sessions run fully concurrently.
    """

    def __init__(
        self,
        default_provider: str = "ollama/qwen2.5-coder:14b",
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        budget_policy: BudgetPolicy | None = None,
        max_context_messages: int = 12,
        max_context_tokens: int | None = None,
        allowed_models: Iterable[str] = (),
    ) -> None:
        self._default_provider = default_provider
        # Callers (MCP clients) may only pick the operator's model or ones the
        # operator listed: otherwise a client could choose a paid provider that
        # picks up an API key from the server's environment, or send --api-key
        # to another vendor's endpoint.
        self._allowed_specs = frozenset({default_provider, *allowed_models})
        self._base_url = base_url
        self._api_key = api_key
        self._timeout = timeout
        self._budget = budget_policy or BudgetPolicy()
        self._max_context_messages = max_context_messages
        self._max_context_tokens = max_context_tokens
        self._sessions = SessionStore()
        self._providers: dict[str, tuple[LLMProvider, str]] = {}

    def _get_provider(self, model_spec: str | None) -> tuple[LLMProvider, str, str]:
        """Get or create a provider for the given model spec.

        Returns (provider, model_name, provider_key).
        """
        spec = model_spec or self._default_provider
        if spec not in self._providers:
            if len(self._providers) >= MAX_CACHED_PROVIDERS:
                # Each spec owns an HTTP client; callers choose specs, so bound them.
                raise ChatError(
                    f"Too many distinct model specs (max {MAX_CACHED_PROVIDERS})",
                    code="TOO_MANY_PROVIDERS",
                )
            provider, model_name = create_provider(
                model=spec,
                base_url=self._base_url,
                api_key=self._api_key,
                timeout=self._timeout,
            )
            self._providers[spec] = (provider, model_name)

        provider, model_name = self._providers[spec]
        provider_key = normalize_provider_key(spec)
        return provider, model_name, provider_key

    async def ask(
        self,
        prompt: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        session_id: str | None = None,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AskResult:
        """Send a prompt and return the response.

        Handles session management, context pruning, budget enforcement.

        The entire ask lifecycle is serialized per-session via asyncio.Lock.
        Budget checks happen BEFORE session state is mutated.
        """
        if not isinstance(prompt, str) or not prompt:
            raise ChatError("prompt must be a non-empty string", code="INVALID_ARGS")
        if system is not None and not isinstance(system, str):
            raise ChatError("system must be a string", code="INVALID_ARGS")
        if provider is not None and not isinstance(provider, str):
            raise ChatError("provider must be a string", code="INVALID_ARGS")
        if model is not None and not isinstance(model, str):
            raise ChatError("model must be a string", code="INVALID_ARGS")
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
        ):
            raise ChatError("max_tokens must be a positive integer", code="INVALID_ARGS")
        if session_id is not None and (
            not isinstance(session_id, str) or len(session_id) > MAX_SESSION_ID_LENGTH
        ):
            raise ChatError(
                f"session_id must be a string of at most {MAX_SESSION_ID_LENGTH} characters",
                code="INVALID_ARGS",
            )
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 0.0 <= temperature <= 2.0
        ):
            raise ChatError("temperature must be a finite number from 0 to 2", code="INVALID_ARGS")

        model_spec = self._complete_spec(self._build_model_spec(provider, model), provider, model)
        if model_spec is not None and model_spec not in self._allowed_specs:
            raise ChatError(
                f"Model {model_spec!r} is not allowed on this server; allowed: "
                + ", ".join(sorted(self._allowed_specs)),
                code="MODEL_NOT_ALLOWED",
            )
        llm_provider, model_name, provider_key = self._get_provider(model_spec)

        # Get or create session (returns session + its lock)
        session, lock = await self._sessions.get_or_create(session_id)

        async with lock:
            # --- Phase 1: Build candidate messages WITHOUT mutating session ---
            # Build what the message list would look like after adding user msg
            candidate: list[Message] = list(session.messages)

            # Apply system message to candidate
            if system is not None:
                if candidate and candidate[0].role == "system":
                    candidate[0] = Message(role="system", content=system)
                else:
                    candidate.insert(0, Message(role="system", content=system))

            # Append user message to candidate
            candidate.append(Message(role="user", content=prompt))

            # Prune candidate to fit context limits
            pruned = prune_messages(
                candidate,
                max_messages=self._max_context_messages,
                max_tokens=self._max_context_tokens,
            )

            # --- Phase 2: Check ALL budgets on the actual request ---
            # Request budget: check full pruned message set, not just prompt
            total_request_bytes = sum(
                len((m.content or "").encode("utf-8")) for m in pruned
            )
            estimated_tokens = estimate_messages_tokens(pruned)

            self._budget.check_request(total_request_bytes)
            self._budget.check_session(session)

            # Pre-check provider cap including planned tokens for this call
            ceiling = self._budget.request.max_response_tokens
            effective_max_tokens = min(max_tokens, ceiling) if max_tokens else ceiling
            planned_tokens = estimated_tokens + effective_max_tokens
            # Reserve (not just check) so concurrent asks on other sessions are
            # counted against the provider cap while this call is in flight.
            budget_warning = self._budget.reserve_provider(provider_key, planned_tokens)

            try:
                # --- Phase 3: Budgets passed — commit user message to session ---
                session.add_user_message(prompt, system=system)

                # --- Phase 4: Call provider (still under lock for ordering) ---
                start_time = time.perf_counter()
                try:
                    result: CompletionResult = await llm_provider.chat_completion(
                        messages=pruned,
                        model=model_name,
                        temperature=temperature,
                        max_tokens=effective_max_tokens,
                    )
                except Exception as exc:
                    raise ProviderError(str(exc), provider=provider_key) from exc

                latency_ms = int((time.perf_counter() - start_time) * 1000)

                # --- Phase 5: Record usage (use estimates when provider omits) ---
                response_text = result.content or ""
                estimated_completion_tokens = estimate_tokens(response_text)
                reported_prompt_tokens = getattr(result.usage, "prompt_tokens", None)
                reported_completion_tokens = getattr(result.usage, "completion_tokens", None)
                if (
                    type(reported_prompt_tokens) is int
                    and reported_prompt_tokens >= 0
                    and type(reported_completion_tokens) is int
                    and reported_completion_tokens >= 0
                ):
                    # Provider usage is untrusted. Never let a buggy or hostile
                    # endpoint under-report actual request/response size and evade
                    # session or provider budgets.
                    prompt_tokens = max(estimated_tokens, reported_prompt_tokens)
                    completion_tokens = max(
                        estimated_completion_tokens, reported_completion_tokens
                    )
                else:
                    if result.usage is not None:
                        logger.warning(
                            "provider %s returned invalid token usage; estimating",
                            provider_key,
                        )
                    prompt_tokens = estimated_tokens
                    completion_tokens = estimated_completion_tokens

                session.record_usage(prompt_tokens, completion_tokens)
                self._budget.record_usage(provider_key, prompt_tokens, completion_tokens)
            finally:
                self._budget.release_provider(provider_key, planned_tokens)

            # Add assistant message to session
            session.add_assistant_message(response_text)

        logger.info(
            "ask completed: session=%r provider=%s model=%s tokens=%d+%d latency=%dms",
            session.session_id,
            provider_key,
            model_name,
            prompt_tokens,
            completion_tokens,
            latency_ms,
        )

        return AskResult(
            text=response_text,
            session_id=session.session_id,
            model=model_name,
            provider=provider_key,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            budget_warning=budget_warning,
        )

    async def reset_session(self, session_id: str) -> bool:
        """Delete a session. Returns True if it existed."""
        return await self._sessions.delete(session_id)

    def get_status(self) -> dict:
        """Return runtime status for the model_status tool."""
        providers = {}
        for spec, (_, model_name) in self._providers.items():
            provider_key = normalize_provider_key(spec)
            usage = self._budget.get_provider_usage(provider_key)
            providers[spec] = {
                "model": model_name,
                "provider": provider_key,
                "tokens_used": usage.total_tokens,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
            }

        return {
            "default_provider": self._default_provider,
            "allowed_models": sorted(self._allowed_specs),
            "active_sessions": self._sessions.count,
            "max_sessions": self._sessions.max_sessions,
            "session_ttl_s": self._sessions.session_ttl_s,
            "evictions_total": self._sessions.evictions_total,
            "providers": providers,
        }

    async def close(self) -> None:
        """Close all providers."""
        for provider, _ in self._providers.values():
            await provider.close()
        self._providers.clear()

    def _complete_spec(
        self, spec: str | None, provider: str | None, model: str | None
    ) -> str | None:
        """Fill a partial request from the server's default: with default
        "ollama/llama3", model="llama3" means "ollama/llama3" and provider="ollama"
        means "ollama/llama3"."""
        if spec is None or "/" not in self._default_provider:
            return spec
        default_provider, default_model = self._default_provider.split("/", 1)
        if provider is None and model is not None and "/" not in model:
            return f"{default_provider}/{model}"
        if model is None and provider is not None and "/" not in provider:
            return f"{provider}/{default_model}"
        return spec

    @staticmethod
    def _build_model_spec(provider: str | None, model: str | None) -> str | None:
        """Combine provider + model into a model spec string."""
        if provider and model:
            return f"{provider}/{model}"
        if model:
            return model
        if provider:
            return provider
        return None


class AskResult:
    """Result from ChatRuntime.ask()."""

    __slots__ = (
        "text",
        "session_id",
        "model",
        "provider",
        "prompt_tokens",
        "completion_tokens",
        "latency_ms",
        "budget_warning",
    )

    def __init__(
        self,
        text: str,
        session_id: str,
        model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: int,
        budget_warning: str | None = None,
    ) -> None:
        self.text = text
        self.session_id = session_id
        self.model = model
        self.provider = provider
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.latency_ms = latency_ms
        self.budget_warning = budget_warning

    def to_dict(self) -> dict:
        """Serialize to dict for MCP response."""
        d = {
            "text": self.text,
            "session_id": self.session_id,
            "model": self.model,
            "provider": self.provider,
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
            },
            "latency_ms": self.latency_ms,
        }
        if self.budget_warning:
            d["budget_warning"] = self.budget_warning
        return d


__all__ = [
    "AskResult",
    "ChatRuntime",
]
