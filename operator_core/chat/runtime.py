"""Chat runtime: stateless orchestrator for MCP chat completions.

Keeps MCP concerns completely separate from AgentEngine.
No tool execution, no policy engine — just chat + budgets + context.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import math
import time
from collections.abc import Iterable

from operator_core._async_cleanup import await_cleanup
from operator_core._json_values import validate_json_values
from operator_core.provider import (
    CompletionResult,
    FinishReason,
    LLMProvider,
    Message,
    _read_provider_field,
    _validate_response_text,
    normalize_provider_key,
)
from operator_core.provider._http import MAX_PROVIDER_RESPONSE_BYTES
from operator_core.provider.factory import create_provider

from .budgets import BudgetPolicy, ProviderBudget
from .context import estimate_messages_tokens, estimate_tokens, prune_messages
from .errors import ChatError, ProviderError
from .session import SessionStore, _validate_optional_session_id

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
        provider_token_limit: int = ProviderBudget.max_total_tokens,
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
        if budget_policy is None:
            if type(provider_token_limit) is not int or provider_token_limit < 0:
                raise ValueError("provider_token_limit must be a non-negative integer")
            provider_keys = {normalize_provider_key(spec) for spec in self._allowed_specs}
            self._budget = BudgetPolicy(provider_budgets={
                key: ProviderBudget(max_total_tokens=provider_token_limit,
                                    warn_at_tokens=provider_token_limit * 3 // 4)
                for key in provider_keys
            })
        else:
            self._budget = budget_policy
        self._max_context_messages = max_context_messages
        self._max_context_tokens = max_context_tokens
        self._sessions = SessionStore()
        self._providers: dict[str, tuple[LLMProvider, str]] = {}
        self._closing = False
        self._active_requests = 0
        self._requests_idle = asyncio.Event()
        self._requests_idle.set()
        self._close_lock = asyncio.Lock()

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
        """Run an accepted request before closing its provider during shutdown."""
        if self._closing:
            raise ChatError("Chat service is closed.", code="RUNTIME_CLOSED")
        self._active_requests += 1
        self._requests_idle.clear()
        try:
            return await self._ask(
                prompt, provider=provider, model=model, session_id=session_id,
                system=system, temperature=temperature, max_tokens=max_tokens,
            )
        finally:
            self._active_requests -= 1
            if self._active_requests == 0:
                self._requests_idle.set()

    async def _ask(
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
        try:
            validate_json_values([prompt, system, provider, model])
        except UnicodeEncodeError as exc:
            raise ChatError("prompt, system, provider, and model must be valid Unicode text",
                            code="INVALID_ARGS") from exc
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
        ):
            raise ChatError("max_tokens must be a positive integer", code="INVALID_ARGS")
        _validate_optional_session_id(session_id)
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

        async with self._sessions.locked_session(session_id) as session:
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
            # Reserve room for the estimated prompt within the session cap.
            session_ceiling = self._budget.session_response_limit(session, estimated_tokens)
            ceiling = min(self._budget.request.max_response_tokens, session_ceiling)
            effective_max_tokens = min(max_tokens, ceiling) if max_tokens else ceiling
            planned_tokens = estimated_tokens + effective_max_tokens
            # Reserve so concurrent asks on other sessions are
            # counted against the provider cap while this call is in flight.
            budget_warning = self._budget.reserve_provider(provider_key, planned_tokens)

            try:
                # Call the provider while holding the session lock for ordering.
                provider_messages = copy.deepcopy(pruned)
                start_time = time.perf_counter()
                try:
                    result: CompletionResult = await llm_provider.chat_completion(
                        messages=provider_messages,
                        model=model_name,
                        temperature=temperature,
                        max_tokens=effective_max_tokens,
                    )
                except (Exception, asyncio.CancelledError) as exc:
                    # The provider may have processed the request despite the lost
                    # response. Charge the reservation when usage is unavailable.
                    session.record_usage(estimated_tokens, effective_max_tokens)
                    self._budget.record_usage(provider_key, estimated_tokens, effective_max_tokens)
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    raise ProviderError(
                        f"Model provider request failed ({type(exc).__name__}).",
                        provider=provider_key,
                    ) from exc

                latency_ms = int((time.perf_counter() - start_time) * 1000)

                # Record usage (use estimates when provider omits it).
                missing = object()
                tool_calls = _read_provider_field(result, "tool_calls")
                finish_reason = _read_provider_field(result, "finish_reason")
                raw_content = _read_provider_field(result, "content", missing)
                invalid_response = (
                    not isinstance(result, CompletionResult)
                    or raw_content is missing
                    or not isinstance(tool_calls, list)
                    or bool(tool_calls)
                    or not isinstance(finish_reason, FinishReason)
                    or finish_reason not in (FinishReason.STOP, FinishReason.LENGTH)
                )
                invalid_response_text = False
                try:
                    if isinstance(raw_content, str) and len(raw_content) > MAX_PROVIDER_RESPONSE_BYTES:
                        raise ValueError("response text exceeds the size limit")
                    response_text = _validate_response_text(raw_content) or ""
                    if len(response_text.encode("utf-8")) > MAX_PROVIDER_RESPONSE_BYTES:
                        raise ValueError("response text exceeds the size limit")
                except ValueError:
                    invalid_response_text = True
                    response_text = ""
                estimated_completion_tokens = estimate_tokens(response_text)
                usage = _read_provider_field(result, "usage")
                reported_prompt_tokens = _read_provider_field(usage, "prompt_tokens")
                reported_completion_tokens = _read_provider_field(usage, "completion_tokens")
                max_reported_prompt_tokens = max(
                    estimated_tokens,
                    self._budget.request.max_prompt_bytes + 16_384,
                )
                max_reported_completion_tokens = max(
                    estimated_completion_tokens,
                    effective_max_tokens,
                )
                prompt_usage_valid = (
                    type(reported_prompt_tokens) is int
                    and 0 <= reported_prompt_tokens <= max_reported_prompt_tokens
                )
                completion_usage_valid = (
                    type(reported_completion_tokens) is int
                    and 0 <= reported_completion_tokens <= max_reported_completion_tokens
                )
                if usage is not None and not (
                    prompt_usage_valid and completion_usage_valid
                ):
                    logger.warning(
                        "provider %s returned invalid or implausible token usage; estimating invalid fields",
                        provider_key,
                    )

                # Validate fields independently: one impossible count must not
                # discard a plausible count from the other field and permit
                # under-accounting.
                prompt_tokens = (
                    max(estimated_tokens, reported_prompt_tokens)
                    if prompt_usage_valid
                    else estimated_tokens
                )
                completion_tokens = (
                    max(estimated_completion_tokens, reported_completion_tokens)
                    if completion_usage_valid
                    else (effective_max_tokens if invalid_response_text or invalid_response
                          else estimated_completion_tokens)
                )

                session.record_usage(prompt_tokens, completion_tokens)
                self._budget.record_usage(provider_key, prompt_tokens, completion_tokens)
                if invalid_response_text or invalid_response:
                    raise ProviderError("The model could not complete the request.",
                                        provider=provider_key)
                # Commit the completed turn only after the provider succeeds.
                session.add_user_message(prompt, system=system)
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
            finish_reason=finish_reason.value,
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
        """Stop accepting requests, drain active ones, and close all providers."""
        self._closing = True
        _, error, cancelled = await await_cleanup(self._close_providers())
        if cancelled:
            raise asyncio.CancelledError
        if isinstance(error, asyncio.CancelledError):
            raise RuntimeError("Chat cleanup was cancelled") from error
        if error is not None:
            raise error

    async def _close_providers(self) -> None:
        """Serialize shutdown and retain providers whose close fails for retry."""
        async with self._close_lock:
            await self._requests_idle.wait()
            await self._close_idle_providers()

    async def _close_idle_providers(self) -> None:
        first_error: BaseException | None = None
        cancelled = False
        for spec, entry in list(self._providers.items()):
            provider, _ = entry
            _, error, was_cancelled = await await_cleanup(provider.close())
            cancelled |= was_cancelled
            if error is not None and first_error is None:
                first_error = (RuntimeError("Provider cleanup was cancelled")
                               if isinstance(error, asyncio.CancelledError) else error)
            if error is None:
                if self._providers.get(spec) is entry:
                    del self._providers[spec]
        if cancelled:
            raise asyncio.CancelledError
        if first_error is not None:
            raise first_error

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
        "finish_reason",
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
        finish_reason: str = "stop",
    ) -> None:
        self.text = text
        self.session_id = session_id
        self.model = model
        self.provider = provider
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.latency_ms = latency_ms
        self.budget_warning = budget_warning
        self.finish_reason = finish_reason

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
            "finish_reason": self.finish_reason,
        }
        if self.budget_warning:
            d["budget_warning"] = self.budget_warning
        return d


__all__ = [
    "AskResult",
    "ChatRuntime",
]
