"""Policy engine for command classification and execution decisions."""

from operator_core.policy.classifier import (
    ClassificationResult,
    CommandCategory,
    classify_command,
)
from operator_core.policy.engine import (
    USER_NOT_AVAILABLE,
    Mode,
    PolicyDecision,
    PolicyEngine,
    PolicyResult,
)
from operator_core.policy.prompt import (
    PromptResponse,
    prompt_for_approval,
)

__all__ = [
    # Classifier
    "CommandCategory",
    "ClassificationResult",
    "classify_command",
    # Engine
    "Mode",
    "PolicyDecision",
    "PolicyEngine",
    "PolicyResult",
    "USER_NOT_AVAILABLE",
    # Prompt
    "PromptResponse",
    "prompt_for_approval",
]
