"""Provider factory for creating LLM providers based on model specification."""

from __future__ import annotations

import os

from . import _PROVIDER_ALIASES, LLMProvider
from .anthropic import AnthropicProvider
from .openai_compat import OpenAICompatProvider


def create_provider(
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 120.0,
) -> tuple[LLMProvider, str]:
    """Create an LLM provider based on model specification.

    Model format: [provider/]model_name
    Examples:
        - "qwen2.5-coder:14b" -> OpenAI-compatible (Ollama default)
        - "ollama/qwen2.5-coder:14b" -> OpenAI-compatible with Ollama URL
        - "anthropic/claude-3-5-sonnet" -> Anthropic
        - "claude-3-5-sonnet" -> Anthropic (auto-detected)
        - "openai/gpt-4" -> OpenAI-compatible with OpenAI URL
        - "runpod/mistral-7b" -> OpenAI-compatible (needs base_url)

    Args:
        model: Model specification (provider/model or just model)
        base_url: Override base URL (optional)
        api_key: API key (optional, falls back to env vars)
        timeout: Request timeout in seconds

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

    # Auto-detect Anthropic from model name
    if provider_name is None and model_name.startswith("claude"):
        provider_name = "anthropic"

    # Route to appropriate provider
    if provider_name == "anthropic":
        provider = AnthropicProvider(
            api_key=api_key,
            base_url=base_url or "https://api.anthropic.com",
            timeout=timeout,
        )
        provider.name = provider_name or "openai_compat"
        return provider, model_name

    elif provider_name == "openai":
        provider = OpenAICompatProvider(
            base_url=base_url or "https://api.openai.com",
            # An explicit openai/ model opts the env key in, custom base URL included.
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            timeout=timeout,
        )
        provider.name = provider_name or "openai_compat"
        return provider, model_name

    elif provider_name == "ollama":
        provider = OpenAICompatProvider(
            base_url=base_url or "http://localhost:11434",
            api_key=api_key,
            timeout=timeout,
        )
        provider.name = provider_name or "openai_compat"
        return provider, model_name

    else:
        # Default: OpenAI-compatible with custom or Ollama URL
        # This handles: runpod/, vllm/, lmstudio/, or no prefix
        provider = OpenAICompatProvider(
            base_url=base_url or "http://localhost:11434",
            api_key=api_key,
            timeout=timeout,
        )
        provider.name = provider_name or "openai_compat"
        return provider, model_name


# Common provider presets
PROVIDER_PRESETS = {
    "ollama": {
        "base_url": "http://localhost:11434",
        "description": "Local Ollama instance",
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com",
        "description": "Anthropic Claude API",
    },
    "openai": {
        "base_url": "https://api.openai.com",
        "description": "OpenAI API",
    },
    "together": {
        "base_url": "https://api.together.xyz",
        "description": "Together.ai API",
    },
    "runpod": {
        "base_url": None,  # User must provide
        "description": "RunPod serverless endpoint",
    },
    "lambda": {
        "base_url": "https://api.lambdalabs.com",
        "description": "Lambda Labs API",
    },
}


__all__ = [
    "create_provider",
    "PROVIDER_PRESETS",
]
