"""Provider factory for creating LLM providers based on model specification."""

from __future__ import annotations

import os

from . import _PROVIDER_ALIASES, LLMProvider
from .anthropic import AnthropicProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider

DEFAULT_MODEL = "ollama/qwen3.5:9b"

# Where a provider is reached when no base URL is given. Any other name means Ollama's address.
PROVIDER_URLS = {
    "ollama": "http://localhost:11434",
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com",
    "together": "https://api.together.xyz",
    "lambda": "https://api.lambdalabs.com",
}


def create_provider(
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 120.0,
    context_tokens: int | None = None,
) -> tuple[LLMProvider, str]:
    """Create an LLM provider based on model specification.

    Model format: [provider/]model_name
    Examples:
        - "qwen3.5:9b" -> Ollama, or OpenAI-compatible when base_url is given
        - "ollama/qwen3.5:9b" -> Ollama
        - "anthropic/claude-3-5-sonnet" -> Anthropic
        - "claude-3-5-sonnet" -> Anthropic (auto-detected)
        - "openai/gpt-4" -> OpenAI-compatible with OpenAI URL
        - "runpod/mistral-7b" -> OpenAI-compatible (needs base_url)

    Args:
        model: Model specification (provider/model or just model)
        base_url: Override base URL (optional)
        api_key: API key (optional, falls back to env vars)
        timeout: Request timeout in seconds
        context_tokens: Context size to request; only Ollama needs to be told

    Returns:
        Tuple of (provider, model_name) where model_name is stripped of provider prefix
    """
    # Parse provider prefix
    provider_name = None
    model_name = model

    if "/" in model:
        parts = model.split("/", 1)
        provider_name = parts[0].strip().lower()
        provider_name = _PROVIDER_ALIASES.get(provider_name, provider_name)
        model_name = parts[1]

    if provider_name is None and model_name.startswith("claude"):
        provider_name = "anthropic"
    if provider_name is None and base_url is None:
        provider_name = "ollama"
    base_url = base_url or PROVIDER_URLS.get(provider_name or "", PROVIDER_URLS["ollama"])

    provider: LLMProvider
    if provider_name == "anthropic":
        provider = AnthropicProvider(api_key=api_key, base_url=base_url, timeout=timeout)
    elif provider_name == "ollama":
        provider = OllamaProvider(base_url=base_url, api_key=api_key, timeout=timeout,
                                  context_tokens=context_tokens)
    else:
        if provider_name == "openai":
            # An explicit openai/ model opts the env key in, custom base URL included.
            api_key = api_key or os.environ.get("OPENAI_API_KEY")
        provider = OpenAICompatProvider(base_url=base_url, api_key=api_key, timeout=timeout)
    provider.name = provider_name or "openai_compat"
    return provider, model_name
