"""Tests for provider key normalization."""

import logging

from operator_core.provider import _warned_keys, normalize_provider_key


class TestNormalizeProviderKey:
    """Test canonical provider key extraction and alias resolution."""

    def setup_method(self):
        """Clear warned keys between tests."""
        _warned_keys.clear()

    # --- Specs with / produce expected keys ---

    def test_ollama_prefix(self):
        assert normalize_provider_key("ollama/qwen2.5-coder:14b") == "ollama"

    def test_openai_prefix(self):
        assert normalize_provider_key("openai/gpt-4o") == "openai"

    def test_anthropic_prefix(self):
        assert normalize_provider_key("anthropic/claude-3-5-sonnet") == "anthropic"

    def test_together_prefix(self):
        assert normalize_provider_key("together/llama-3-70b") == "together"

    def test_runpod_prefix(self):
        assert normalize_provider_key("runpod/mistral-7b") == "runpod"

    def test_vllm_prefix(self):
        assert normalize_provider_key("vllm/llama-70b") == "vllm"

    def test_lmstudio_prefix(self):
        assert normalize_provider_key("lmstudio/phi-3") == "lmstudio"

    def test_lambda_prefix(self):
        assert normalize_provider_key("lambda/llama-3-8b") == "lambda"

    # --- Aliases map to canonical ---

    def test_openai_compat_alias(self):
        assert normalize_provider_key("openai_compat/gpt-4") == "openai"

    def test_openai_compatible_alias(self):
        assert normalize_provider_key("openai-compatible/gpt-4") == "openai"

    def test_claude_alias(self):
        assert normalize_provider_key("claude/sonnet-4") == "anthropic"

    def test_together_ai_alias(self):
        assert normalize_provider_key("together_ai/llama") == "together"
        assert normalize_provider_key("together-ai/llama") == "together"
        assert normalize_provider_key("togetherai/llama") == "together"

    def test_lm_studio_aliases(self):
        assert normalize_provider_key("lm-studio/phi-3") == "lmstudio"
        assert normalize_provider_key("lm_studio/phi-3") == "lmstudio"

    def test_lambda_labs_aliases(self):
        assert normalize_provider_key("lambda_labs/llama") == "lambda"
        assert normalize_provider_key("lambdalabs/llama") == "lambda"

    # --- Case insensitive ---

    def test_uppercase_normalized(self):
        assert normalize_provider_key("OpenAI/gpt-4o") == "openai"

    def test_mixed_case_normalized(self):
        assert normalize_provider_key("Anthropic/claude-3") == "anthropic"

    # --- No prefix → default ---

    def test_no_prefix_returns_default(self):
        assert normalize_provider_key("qwen2.5-coder:14b") == "ollama"

    def test_no_prefix_custom_default(self):
        assert normalize_provider_key("gpt-4o", default="openai") == "openai"

    # --- Unknown key logging ---

    def test_unknown_key_logged_once(self, caplog):
        """Unknown provider key should log WARN once, then track silently."""
        with caplog.at_level(logging.WARNING, logger="operator_core.provider"):
            key1 = normalize_provider_key("myprovider/model-a")
            key2 = normalize_provider_key("myprovider/model-b")

        assert key1 == "myprovider"
        assert key2 == "myprovider"

        # Should only log once for "myprovider"
        warn_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        myprovider_warns = [m for m in warn_msgs if "myprovider" in m]
        assert len(myprovider_warns) == 1

    def test_unknown_key_tracked_consistently(self):
        """Unknown key returns same string both times (no drift)."""
        k1 = normalize_provider_key("custom/model-1")
        k2 = normalize_provider_key("custom/model-2")
        assert k1 == k2 == "custom"

    # --- Whitespace stripped ---

    def test_whitespace_stripped(self):
        assert normalize_provider_key(" openai /gpt-4") == "openai"
