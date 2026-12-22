"""The --ci preset: forced invariants, tight defaults and flag conflicts."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from operator_core.policy import Mode

# Keep the CLI's logger so these warnings stay under the same logger name.
log = logging.getLogger("operator_core.cli")


class CIPresetError(Exception):
    """Conflict between --ci and other flags."""


# CI budget defaults (tight but reasonable for automated jobs)
CI_MAX_STEPS = 20
CI_TIMEOUT = 300  # 5 minutes


@dataclass
class RunOptions:
    """Parsed run command options (pre-preset)."""

    ci: bool = False
    runner_type: str | None = None  # None = not given on the command line
    mode: str = "normal"
    yes: bool = False
    json_output: bool = False
    max_steps: int = 50
    timeout: int = 600


def apply_ci_preset(
    opts: RunOptions, *, max_steps_explicit: bool = False, timeout_explicit: bool = False,
) -> RunOptions:
    """Apply CI preset defaults and validate invariants.

    Hard invariants (always forced):
    - mode=safe
    - json_output=True (non-interactive)
    - runner_type=docker (unless explicitly overridden)

    Tight defaults (applied if user didn't set them):
    - max_steps=20
    - timeout=300

    Conflicts (raised as CIPresetError):
    - --ci + --yes: contradictory (CI is non-interactive, YOLO requires trust)
    - --ci + --mode yolo: contradictory

    Warnings (logged to stderr):
    - --ci + --runner native|wsl: weaker isolation than docker

    Args:
        opts: Current parsed options.

    Returns:
        Modified options with CI preset applied.

    Raises:
        CIPresetError: On conflicting flags.
    """
    if not opts.ci:
        return opts

    # Conflict detection
    if opts.yes:
        raise CIPresetError("--ci and --yes are contradictory: CI is non-interactive and safe-by-default")

    try:
        Mode(opts.mode.lower())
    except ValueError as exc:
        raise CIPresetError(f"unknown --mode {opts.mode!r} (use normal, safe or yolo)") from exc

    if opts.mode.lower() == "yolo":
        raise CIPresetError("--ci and --mode yolo are contradictory: CI requires safe mode")

    # Force invariants
    opts.mode = "safe"
    opts.json_output = True

    # Runner: docker unless the user explicitly picked another one.
    if opts.runner_type is None:
        opts.runner_type = "docker"
    elif opts.runner_type.lower() != "docker":
        # User explicitly chose non-docker runner
        log.warning(
            "CI preset recommends --runner docker for full isolation; "
            "running with --runner %s has weaker sandboxing",
            opts.runner_type,
        )

    # Tight budget defaults (only if user didn't override from CLI defaults)
    if not max_steps_explicit and opts.max_steps == 50:  # CLI default
        opts.max_steps = CI_MAX_STEPS
    if not timeout_explicit and opts.timeout == 600:  # CLI default
        opts.timeout = CI_TIMEOUT

    return opts
